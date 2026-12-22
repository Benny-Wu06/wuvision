"""
Sienna - a small, fully offline voice assistant that can see your screen.

Flow for each question:
  1. You press Enter, talk, press Enter again (or just type a question).
  2. faster-whisper turns your speech into text (GPU if possible, else CPU).
  3. We screenshot your main monitor and shrink it to ~1280 px wide.
  4. The question + screenshot go to a local vision model in Ollama.
  5. The answer is spoken out loud (pyttsx3 for now; Piper later).

Run the full assistant:   python sienna.py
Test one part at a time:  python sienna.py --test mic|stt|screen|vision|tts
"""

import argparse
import io
import os
import re
import sys
import time
import glob
from collections import deque

# ---------------------------------------------------------------------------
# Settings - change these to taste
# ---------------------------------------------------------------------------
WHISPER_MODEL = "small.en"      # speech-to-text model (downloaded once, then cached)
OLLAMA_MODEL = "qwen3-vl:8b"    # use "qwen3-vl:4b" if your GPU has < 8 GB VRAM
# "Abliterated" = community version with its refusals removed (less filtered).
# Used when you start Sienna with:  python sienna.py --abliterated
ABLITERATED_MODEL = "huihui_ai/qwen3-vl-abliterated:8b-instruct"
SCREENSHOT_WIDTH = 1280         # screenshots are resized to this width
SAMPLE_RATE = 16000             # Whisper expects 16 kHz mono audio
HISTORY_TURNS = 4               # how many past question/answer pairs to remember
TTS_ENGINE = "kokoro"          # "kokoro" (natural neural voice) or "pyttsx3" (Windows voice)
KOKORO_VOICE = "af_heart"       # American female; see KokoroSpeaker below for others
MIC_DEVICE = None              # None = Windows default mic; or a number/name from
                                # "python sienna.py --test mic"

SYSTEM_PROMPT = (
    "You are Sienna, a helpful voice assistant running on the user's PC. "
    "You can see a screenshot of the user's screen with their newest question. "
    "Your answer will be read aloud, so reply in 1 to 3 short, plain sentences. "
    "No markdown, no bullet points, no lists, no code blocks, no emojis."
)


# ---------------------------------------------------------------------------
# GPU helper: let Windows find the CUDA DLLs that pip installed
# ---------------------------------------------------------------------------
def add_cuda_dlls_to_path():
    """The nvidia-cublas / nvidia-cudnn pip packages put their DLLs in
    .venv/Lib/site-packages/nvidia/*/bin. Windows won't look there on its own,
    so we add those folders to PATH before faster-whisper loads."""
    if os.name != "nt":
        return
    import site
    for sp in site.getsitepackages():
        for bin_dir in glob.glob(os.path.join(sp, "nvidia", "*", "bin")):
            os.environ["PATH"] = bin_dir + os.pathsep + os.environ["PATH"]
            os.add_dll_directory(bin_dir)


# ---------------------------------------------------------------------------
# 1. Microphone recording (push-to-talk)
# ---------------------------------------------------------------------------
def record_until_enter():
    """Record from the default microphone until the user presses Enter.
    Returns a 1-D float32 numpy array at 16 kHz."""
    import numpy as np
    import sounddevice as sd

    chunks = []

    def on_audio(indata, frames, time_info, status):
        # Called by sounddevice in a background thread for every audio block.
        chunks.append(indata.copy())

    try:
        stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                                device=MIC_DEVICE, callback=on_audio)
    except Exception as e:
        print(f"  [mic] Can't open microphone: {e}")
        print("  Check Settings > System > Sound > Input, or type your question instead.")
        return np.zeros(0, dtype="float32")

    with stream:
        input("  Recording... press Enter to stop. ")

    if not chunks:
        return np.zeros(0, dtype="float32")
    return np.concatenate(chunks)[:, 0]


# ---------------------------------------------------------------------------
# 2. Speech-to-text with faster-whisper
# ---------------------------------------------------------------------------
def load_whisper():
    """Try the GPU (CUDA, float16) first. If anything goes wrong
    (missing DLLs, unsupported GPU...), fall back to the CPU with int8."""
    import numpy as np
    add_cuda_dlls_to_path()
    from faster_whisper import WhisperModel

    try:
        model = WhisperModel(WHISPER_MODEL, device="cuda", compute_type="float16")
        # CUDA errors often only show up on the first real run, so do a tiny test.
        list(model.transcribe(np.zeros(SAMPLE_RATE, dtype="float32"))[0])
        print(f"[stt] Whisper '{WHISPER_MODEL}' loaded on GPU (cuda, float16)")
        return model
    except Exception as e:
        print(f"[stt] GPU failed ({e.__class__.__name__}: {e}); using CPU int8")
        model = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
        print(f"[stt] Whisper '{WHISPER_MODEL}' loaded on CPU (int8)")
        return model


def transcribe(model, audio):
    """Turn a float32 16 kHz audio array into text."""
    if len(audio) < SAMPLE_RATE * 0.3:   # under 0.3 s: nothing useful said
        return ""
    segments, _info = model.transcribe(audio, beam_size=1, vad_filter=True)
    return " ".join(seg.text.strip() for seg in segments).strip()


# ---------------------------------------------------------------------------
# 3. Screenshot of the main monitor
# ---------------------------------------------------------------------------
def take_screenshot(save_path=None):
    """Grab the primary monitor, resize to SCREENSHOT_WIDTH, return JPEG bytes."""
    import mss
    from PIL import Image

    grabber = getattr(mss, "MSS", None) or mss.mss   # newer mss renamed mss.mss -> mss.MSS
    with grabber() as sct:
        shot = sct.grab(sct.monitors[1])          # monitors[1] = primary monitor
        img = Image.frombytes("RGB", shot.size, shot.rgb)

    if img.width > SCREENSHOT_WIDTH:
        new_height = round(img.height * SCREENSHOT_WIDTH / img.width)
        img = img.resize((SCREENSHOT_WIDTH, new_height), Image.LANCZOS)

    if save_path:
        img.save(save_path)

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)      # JPEG is much smaller than PNG
    return buf.getvalue()


# ---------------------------------------------------------------------------
# 4. Ask the local vision model (Ollama)
# ---------------------------------------------------------------------------
def ask_ollama(question, image_bytes, history):
    """Send the system prompt, the remembered text history, and the newest
    question WITH the newest screenshot. Old screenshots are never re-sent,
    which keeps each request fast."""
    import ollama

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages += list(history)
    messages.append({"role": "user", "content": question, "images": [image_bytes]})

    response = ollama.chat(model=OLLAMA_MODEL, messages=messages,
                           keep_alive="30m")    # keep the model loaded in VRAM
    return clean_for_speech(response["message"]["content"])


def clean_for_speech(text):
    """Remove leftovers that sound bad when read aloud (markdown, think tags)."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"[*_#`>]+", "", text)               # markdown symbols
    text = re.sub(r"^\s*[-•]\s+", "", text, flags=re.MULTILINE)  # bullets
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# ---------------------------------------------------------------------------
# 5. Text-to-speech
# ---------------------------------------------------------------------------
class Pyttsx3Speaker:
    """Uses the built-in Windows voices (SAPI5). Fully offline.

    To switch to Piper later, write a PiperSpeaker class with the same
    speak(text) method and change make_speaker() below. Nothing else changes."""

    def __init__(self, rate=185):
        self.rate = rate

    def speak(self, text):
        import pyttsx3
        # A fresh engine each time avoids a known pyttsx3 bug where
        # runAndWait() stops working after the first call on Windows.
        engine = pyttsx3.init()
        engine.setProperty("rate", self.rate)
        engine.say(text)
        engine.runAndWait()
        engine.stop()


class KokoroSpeaker:
    """Kokoro: a small neural TTS model that sounds much more human than the
    Windows voices. Fully offline once the two model files are in models/.

    Voices to try (KOKORO_VOICE at the top of this file):
      bm_george, bm_lewis   - British male
      am_michael, am_adam   - American male
      af_heart, af_bella    - American female (af_heart is the best quality)
      bf_emma               - British female"""

    def __init__(self, voice, speed=1.0):
        from kokoro_onnx import Kokoro
        self.kokoro = Kokoro("models/kokoro-v1.0.onnx", "models/voices-v1.0.bin")
        self.voice = voice
        self.speed = speed
        # British voices sound best with British pronunciation.
        self.lang = "en-gb" if voice.startswith("b") else "en-us"

    def speak(self, text):
        import sounddevice as sd
        samples, sample_rate = self.kokoro.create(
            text, voice=self.voice, speed=self.speed, lang=self.lang)
        sd.play(samples, sample_rate)
        sd.wait()                                 # block until it's done talking


def make_speaker():
    """Use Kokoro if its model files are present, otherwise the Windows voices."""
    if TTS_ENGINE == "kokoro":
        try:
            speaker = KokoroSpeaker(KOKORO_VOICE)
            print(f"[tts] Kokoro voice '{KOKORO_VOICE}'")
            return speaker
        except Exception as e:
            print(f"[tts] Kokoro unavailable ({e}); using Windows voice")
    return Pyttsx3Speaker()


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
def main():
    print("Loading Sienna...")
    whisper = load_whisper()
    speaker = make_speaker()
    history = deque(maxlen=HISTORY_TURNS * 2)    # user + assistant messages

    print(f"[llm] Using Ollama model '{OLLAMA_MODEL}'")
    print("\nReady. Press Enter to talk, or type a question. Type q to quit.\n")

    while True:
        try:
            typed = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if typed.lower() == "q":
            break

        start = time.perf_counter()
        stt_time = 0.0

        if typed:                                 # typed question
            question = typed
        else:                                     # empty Enter = talk
            audio = record_until_enter()
            t = time.perf_counter()
            question = transcribe(whisper, audio)
            stt_time = time.perf_counter() - t
            if not question:
                print("  (didn't catch that)\n")
                continue
            print(f"  You said: {question}")
            start = t                             # don't count your talking time

        t = time.perf_counter()
        image = take_screenshot()
        shot_time = time.perf_counter() - t

        t = time.perf_counter()
        try:
            answer = ask_ollama(question, image, history)
        except Exception as e:
            print(f"  [llm] Error talking to Ollama: {e}")
            print("  Is Ollama running? Try: ollama ps\n")
            continue
        llm_time = time.perf_counter() - t
        total = time.perf_counter() - start

        print(f"Sienna> {answer}")
        print(f"  ({total:.1f}s total: speech-to-text {stt_time:.1f}s, "
              f"screenshot {shot_time:.2f}s, model {llm_time:.1f}s)\n")

        # Remember the text only (no images) for follow-up questions.
        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": answer})

        speaker.speak(answer)

    print("Bye!")


# ---------------------------------------------------------------------------
# Part-by-part tests:  python sienna.py --test <part>
# ---------------------------------------------------------------------------
def run_test(part):
    if part == "mic":
        import sounddevice as sd
        print("Microphones found (number: name):")
        for i, dev in enumerate(sd.query_devices()):
            if dev["max_input_channels"] > 0:
                print(f"  {i}: {dev['name']}")
        try:
            print("Default input device:", sd.query_devices(kind="input")["name"])
        except Exception:
            print("No default input device! Enable a mic in Windows Sound settings,")
            print("or set MIC_DEVICE at the top of sienna.py to a number above.")
        input("Press Enter, say something, then press Enter again. ")
        audio = record_until_enter()
        peak = float(abs(audio).max()) if len(audio) else 0.0
        print(f"Recorded {len(audio) / SAMPLE_RATE:.1f}s, peak level {peak:.3f}")
        print("OK" if peak > 0.01 else "Very quiet - check your mic in Windows Sound settings")

    elif part == "stt":
        model = load_whisper()
        input("Press Enter, say a sentence, then press Enter again. ")
        audio = record_until_enter()
        t = time.perf_counter()
        print("Heard:", repr(transcribe(model, audio)))
        print(f"Transcribed in {time.perf_counter() - t:.2f}s")

    elif part == "screen":
        t = time.perf_counter()
        data = take_screenshot(save_path="last_screenshot.png")
        print(f"Screenshot: {len(data) // 1024} KB JPEG in {time.perf_counter() - t:.2f}s "
              "(saved a copy to last_screenshot.png)")

    elif part == "vision":
        t = time.perf_counter()
        answer = ask_ollama("Briefly, what is on my screen?", take_screenshot(), [])
        print("Answer:", answer)
        print(f"Took {time.perf_counter() - t:.1f}s (first run includes loading the model)")

    elif part == "tts":
        make_speaker().speak("Hello, I am Sienna. Text to speech is working.")
        print("Did you hear it? If so, TTS works.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sienna offline voice assistant")
    parser.add_argument("--test", choices=["mic", "stt", "screen", "vision", "tts"],
                        help="test a single part instead of running the assistant")
    parser.add_argument("--abliterated", action="store_true",
                        help=f"use the uncensored model ({ABLITERATED_MODEL})")
    args = parser.parse_args()
    if args.abliterated:
        OLLAMA_MODEL = ABLITERATED_MODEL          # module-level, so ask_ollama sees it
    if args.test:
        run_test(args.test)
    else:
        main()
