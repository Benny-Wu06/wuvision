"""
Always-on listening for Sienna.

A background thread reads the microphone non-stop and cuts the sound into
"utterances" (one thing you said) with a simple loudness-based detector:
  - speech STARTS when the volume rises well above the background noise
  - speech ENDS after END_SILENCE seconds of quiet
Each utterance is transcribed by Whisper in a second thread and handed to
on_text(text). Deciding what to DO with the text (wake word, echo, stop...)
happens in sienna.py.

Because it never stops listening, you can talk while Sienna is busy and she
will hear you.
"""

import collections
import queue
import re
import threading

import numpy as np

SAMPLE_RATE = 16000         # Whisper wants 16 kHz mono
FRAME = 480                 # read the mic in 30 ms chunks
PRE_ROLL = 0.3              # keep 0.3 s from before speech started (first syllable)
END_SILENCE = 0.9           # this much quiet = you finished talking (longer pauses
                            # mid-sentence are glued back together in sienna.py)
MIN_SPEECH = 0.35           # ignore blips shorter than this (clicks, coughs)
MAX_SPEECH = 20             # cut very long speech into pieces
MIN_THRESHOLD = 0.012       # never react to anything quieter than this
LOUDNESS_FACTOR = 3.5       # speech must be this many times louder than background
WHILE_SPEAKING_FACTOR = 1.6 # while Sienna talks, you must be this much louder again
                            # (so her voice from the speakers doesn't trigger it)

# Things Whisper often "hears" in background noise that nobody said.
HALLUCINATIONS = {"", "you", "thank you", "thanks for watching", "thank you for watching",
                  "thank you so much for watching", "uh", "um", "hmm", "mm", "ah", "oh"}


class Listener:
    def __init__(self, transcribe, on_text, on_hearing=None, is_speaking=None,
                 device=None):
        """
        transcribe(audio) -> text      turns a float32 16 kHz array into words
        on_text(text)                  called with each thing you said
        on_hearing(bool)               True when you start talking, False when you stop
        is_speaking() -> bool          is Sienna talking right now? (raises the threshold)
        """
        self.transcribe = transcribe
        self.on_text = on_text
        self.on_hearing = on_hearing or (lambda on: None)
        self.is_speaking = is_speaking or (lambda: False)
        self.device = device
        self.frames = queue.Queue()
        self.utterances = queue.Queue()
        self.talking = False                     # you're talking right now
        self.transcribing = False                # Whisper is working on something you said

    def busy_hearing(self):
        """True while you're mid-sentence or your words are still being transcribed,
        i.e. more of what you're saying is on its way."""
        return self.talking or self.transcribing or not self.utterances.empty()

    def start(self):
        import sounddevice as sd
        self.stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                                     blocksize=FRAME, device=self.device,
                                     callback=self._on_audio)
        self.stream.start()
        threading.Thread(target=self._cut_into_utterances, daemon=True).start()
        threading.Thread(target=self._transcribe_loop, daemon=True).start()

    def stop(self):
        self.stream.stop()
        self.stream.close()

    def _on_audio(self, indata, frames, time_info, status):
        # Runs in the audio driver's thread: keep it tiny, just hand the chunk over.
        self.frames.put(indata[:, 0].copy())

    def _cut_into_utterances(self):
        noise = 0.005                                    # running estimate of background noise
        before = collections.deque(maxlen=int(PRE_ROLL * SAMPLE_RATE / FRAME))
        speech, talking, quiet_for = [], False, 0.0
        chunk_s = FRAME / SAMPLE_RATE

        while True:
            chunk = self.frames.get()
            level = float(np.sqrt(np.mean(chunk ** 2)))  # loudness (RMS)
            threshold = max(MIN_THRESHOLD, noise * LOUDNESS_FACTOR)
            if self.is_speaking():
                threshold *= WHILE_SPEAKING_FACTOR

            if not talking:
                before.append(chunk)
                if level > threshold:                    # you started talking
                    talking, speech, quiet_for = True, list(before), 0.0
                    self.talking = True
                    self.on_hearing(True)
                else:                                    # learn what "quiet" sounds like
                    noise = 0.97 * noise + 0.03 * min(level, 0.05)
                continue

            speech.append(chunk)
            quiet_for = quiet_for + chunk_s if level < threshold * 0.6 else 0.0
            length = len(speech) * chunk_s
            if quiet_for >= END_SILENCE or length >= MAX_SPEECH:   # you stopped talking
                talking = False
                if length - quiet_for >= MIN_SPEECH:
                    self.utterances.put(np.concatenate(speech))
                self.talking = False
                self.on_hearing(False)
                before.clear()

    def _transcribe_loop(self):
        while True:
            audio = self.utterances.get()
            self.transcribing = True
            try:
                text = self.transcribe(audio).strip()
                plain = re.sub(r"[^a-z' ]", "", text.lower()).strip()
                if plain not in HALLUCINATIONS:
                    self.on_text(text)
            except Exception as e:
                print(f"  [listen] transcription failed: {e}")
            finally:
                self.transcribing = False
