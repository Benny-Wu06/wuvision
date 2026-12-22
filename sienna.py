"""
Sienna - a small, fully offline voice assistant that can see your screen
and control your computer.

Flow:
  1. The mic is always on (listener.py). Say "Sienna, ..." - or type a request.
  2. faster-whisper turns your speech into text.
  3. We screenshot your main monitor and shrink it to ~1280 px wide.
  4. The request + screenshot go to a local vision model in Ollama, which
     replies with something to SAY and a list of ACTIONS (see actions.py).
  5. Sienna speaks, performs the actions, and if the task isn't done yet,
     takes a new screenshot and keeps going (up to MAX_STEPS times).
  6. She keeps listening the whole time: say "stop" to cancel, or say
     something else ("no, the second one") and she adjusts.

Run the assistant:        python sienna.py
Test one part at a time:  python sienna.py --test mic|stt|listen|screen|vision|click|tts

SAFETY: say "stop", press Ctrl+C, or slam the mouse into a screen corner.
"""

import argparse
import difflib
import glob
import io
import json
import os
import queue
import re
import threading
import time
from collections import deque

# ---------------------------------------------------------------------------
# Settings - change these to taste
# ---------------------------------------------------------------------------
WHISPER_MODEL = "small.en"      # speech-to-text model (downloaded once, then cached)
# Where Whisper runs: "cuda" (GPU), "cpu", or "auto". "auto" = GPU for small vision
# models, CPU for the 30B one, which needs the whole GPU for itself (the two together
# don't fit in 16 GB and Ollama crashes). On CPU, Whisper takes ~1 s instead of ~0.3 s.
WHISPER_DEVICE = "auto"
# "instruct" models answer directly. (Plain "qwen3-vl:8b" is a "thinking" model: slower,
# and it sometimes thinks so long it never answers.)
# Default: the 30B model - much smarter. It's a "mixture of experts" that only uses ~3B
# of its weights per word, so it stays quick even though ~30% of it runs on the CPU.
OLLAMA_MODEL = "qwen3-vl:30b-a3b-instruct"
# Smaller and faster, but less smart. Used with:  python sienna.py --fast
# (Under 8 GB VRAM, use qwen3-vl:4b-instruct here.)
FAST_MODEL = "qwen3-vl:8b-instruct"
# "Abliterated" = community version with its refusals removed (less filtered).
# Used when you start Sienna with:  python sienna.py --abliterated
ABLITERATED_MODEL = "huihui_ai/qwen3-vl-abliterated:8b-instruct"
SCREENSHOT_WIDTH = 1280         # screenshot width for understanding the screen
LOCATE_WIDTH = 1920             # sharper screenshot used only to aim clicks
ZOOM_BOX = (640, 400)           # real-screen area (w, h) we zoom into to refine a click
CONTEXT = 8192                  # how much text+image the model can take in at once.
                                # Must be the SAME on every call, or Ollama reloads the model.
SAMPLE_RATE = 16000             # Whisper expects 16 kHz mono audio
HISTORY_TURNS = 4               # how many past request/answer pairs to remember
TTS_ENGINE = "kokoro"           # "kokoro" (natural neural voice) or "pyttsx3" (Windows voice)
KOKORO_VOICE = "af_heart"       # American female; see KokoroSpeaker below for others
MIC_DEVICE = None               # None = Windows default mic; or a number/name from
                                # "python sienna.py --test mic"
ALLOW_ACTIONS = True            # False = Sienna only answers, never touches mouse/keyboard
MAX_STEPS = 6                   # max look-act rounds for one request
MAX_ACTIONS_PER_STEP = 8        # ignore anything beyond this (guards against loops)
LEARN_FROM_CORRECTIONS = True   # save a lesson to memory.json when you correct her mid-task
SHOW_OVERLAY = True             # on-screen status panel (or run with --no-overlay)

# Always-on listening. By default she reacts to EVERYTHING she hears - no need to say
# her name. Say "stop listening" / "go to sleep" to pause her (e.g. when you're on a
# call), and "Sienna" or "wake up" to bring her back.
# REQUIRE_WAKE_WORD = True (or --wake-word) makes her only react to "Sienna, ..."
# (except while she's working or right after she spoke).
REQUIRE_WAKE_WORD = False
SLEEP_PHRASES = {"stop listening", "go to sleep", "sleep", "sienna sleep",
                 "sienna go to sleep", "sienna stop listening", "stop listening sienna"}

# Mute = she keeps listening and working, but doesn't speak out loud (her replies
# still show on the overlay and in the terminal). Toggle with the button next to the
# overlay panel, the hotkey, or by saying one of these.
START_MUTED = True              # starts silent until you say "unmute" (or click / Ctrl+Alt+M)
MUTE_KEY = "M"                  # Ctrl+Alt+M toggles mute from any app
# Ignore her own voice coming back through the mic. Turned off automatically when
# your sound output is a headset/headphones (no echo possible).
ECHO_FILTER = True
MUTE_PHRASES = {"mute", "mute yourself", "be quiet", "quiet", "shush", "shh", "shut up",
                "stop talking", "no talking", "sienna mute", "sienna be quiet", "go quiet"}
UNMUTE_PHRASES = {"unmute", "unmute yourself", "you can talk", "you can talk again",
                  "talk again", "sound on", "speak again", "sienna unmute"}
WAKE_PHRASES = {"wake up", "start listening", "sienna wake up", "im back", "i'm back"}
WAKE_WORDS = ["sienna", "siena", "sianna", "cienna", "sienne"]  # ways Whisper spells it
FOLLOW_UP_SECONDS = 8           # no wake word needed for this long after she speaks
INCOMPLETE_GRACE = 1.8          # extra seconds to wait when you stop mid-sentence
STOP_PHRASES = {"stop", "stop it", "stop that", "cancel", "cancel that", "never mind",
                "nevermind", "wait", "hold on", "abort", "stop stop", "okay stop", "ok stop"}

# "Watch what I'm doing": she records you doing a task, then remembers how (teach.py).
TEACH_PATTERN = (r"\b(watch (what i'?m doing|what i do|me|this|how i)|let me show you|"
                 r"i'?ll show you|i will show you)\b")
DONE_PHRASES = {"done", "im done", "i'm done", "all done", "thats it", "that's it", "finished",
                "i'm finished", "im finished", "there you go", "okay done", "ok done", "got it"}
# "Do X in a loop / until I say stop / every 5 minutes": repeat the request.
LOOP_PATTERN = (r"\b(in a loop|on a loop|loop it|keep (doing|going|on)|until i (say|tell you)|"
                r"over and over|repeatedly|forever|non ?stop|every \d+ ?(s|sec|secs|seconds?|"
                r"min|mins|minutes?))\b")
LOOP_PAUSE = 1.0                # seconds between rounds (unless you say "every N minutes")

# Our own modules (actions.py = mouse/keyboard control, overlay.py = on-screen panel).
import actions  # noqa: E402
import listener  # noqa: E402
import memory  # noqa: E402
import overlay  # noqa: E402
import teach  # noqa: E402
import uia  # noqa: E402

SYSTEM_PROMPT = f"""You are Sienna, a helpful voice assistant on the user's Windows PC.
With every message you get a screenshot of the user's main screen.
You can answer questions about the screen AND control the computer.

Always reply with JSON: {{"say": "...", "actions": [...], "done": true or false}}

say: what you say out loud. One or two short, plain, friendly sentences.
No markdown, no lists, no emojis.

actions: the steps to do right now, in order. Use an empty list if the user only
asked a question or is just chatting. Available actions:
{actions.ACTION_HELP}

done: true if the request is finished after these actions. false if you need to see
the screen again after these actions to continue, for example after opening an app
or website and before clicking something on it.

Rules:
- On your first reply to a request, always say something short (what you're doing,
  or the answer).
- Each message lists the "Open windows". If the app or website you need is already
  open there, use switch_to (a word from its title) instead of opening it again.
  Only use open_app / open_url for things that are NOT open yet.
- If a website is open in a browser window but on a different page, switch_to the
  browser, then use keys ctrl+l, type the address, and keys enter.
- At the start, the keyboard focus is on the terminal window the user talks to you in.
  So before you type anything, ALWAYS click the text box you want to type into first
  (in the same list of actions, right before the type action).
- Only click things you can actually see in the current screenshot.
- If something has to load first, do what you can now, set done to false, and you
  will get a fresh screenshot.
- To open a website that isn't open yet, use open_url rather than clicking around.
- Never delete files, send messages, post, buy things, or close unsaved work unless
  the user clearly asked for exactly that.
- Be honest about your limits. Never say you did (or will do) something you didn't
  actually do with an action. If asked for something you can't do, say so plainly in
  one sentence and offer what you can do instead.
- Repeating: if the user asks for something "in a loop", "until I say stop" or
  "every few minutes", the system repeats the request for you. Just do ONE round of it
  each time you're asked. Things you can't do: open-ended watching of the screen,
  reacting to the user's key presses, or anything between requests.
- While you work, the user may comment ("it was working", "why did you stop", "the
  reason it failed is..."). Treat that as feedback: if they say it was working, carry
  on from where you were - don't start over. Use their explanation to fix the problem.
- Music: to play a song or artist on Spotify, use open_url with
  "spotify:search:<song and artist>" (this opens Spotify straight on the search
  results), then double_click the matching song in the results. Don't click away
  from Spotify while doing this.
- If the user doesn't want to hear you ("mute yourself", "I don't want to hear you"),
  use the mute_voice action. "Mute Spotify" etc. means the app, not you.
- If the request is unclear or vague (like "do the thing", "that one", "the Claude
  thing") and the conversation doesn't make it obvious, do NOT guess: reply with no
  actions and ask one short question.
"""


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
    """Record from the microphone until the user presses Enter.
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
        print("  Check Settings > System > Sound > Input, or type your request instead.")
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

    use_gpu = WHISPER_DEVICE == "cuda" or (
        WHISPER_DEVICE == "auto" and (":8b" in OLLAMA_MODEL or ":4b" in OLLAMA_MODEL
                                      or ":2b" in OLLAMA_MODEL))
    if not use_gpu:
        model = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
        print(f"[stt] Whisper '{WHISPER_MODEL}' loaded on CPU (int8), leaving the GPU "
              "to the vision model")
        return model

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
    """Grab the primary monitor. Returns a dict with:
      small   - JPEG at SCREENSHOT_WIDTH, for understanding the screen
      big     - JPEG at LOCATE_WIDTH, for aiming clicks precisely
      monitor - the real screen position/size, to turn spots into mouse positions"""
    import mss
    from PIL import Image

    grabber = getattr(mss, "MSS", None) or mss.mss   # newer mss renamed mss.mss -> mss.MSS
    with grabber() as sct:
        monitor = dict(sct.monitors[1])              # monitors[1] = primary monitor
        shot = sct.grab(monitor)
        full = Image.frombytes("RGB", shot.size, shot.rgb)

    def to_jpeg(width, path=None):
        img = full
        if img.width > width:
            img = img.resize((width, round(img.height * width / img.width)), Image.LANCZOS)
        if path:
            img.save(path)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)  # JPEG is much smaller than PNG
        return buf.getvalue()

    return {"small": to_jpeg(SCREENSHOT_WIDTH, save_path),
            "big": to_jpeg(LOCATE_WIDTH),
            "full": full,                         # exact pixels, for zooming in
            "monitor": monitor}


# ---------------------------------------------------------------------------
# 4. Ask the local vision model (Ollama)
# ---------------------------------------------------------------------------
# Set the moment you say something while Sienna is busy. Model calls and pauses
# check it constantly, so she reacts to you right away instead of finishing first.
interrupt = threading.Event()


class Interrupted(Exception):
    """You spoke while the model was thinking: drop that answer and re-plan."""


def call_model(**kwargs):
    """ollama.chat that can be interrupted. The reply streams in piece by piece in a
    helper thread; if you speak (interrupt is set) we give up on it immediately, and
    closing the connection tells Ollama to stop generating it too."""
    import ollama
    box = {"text": "", "cancel": False}

    def run():
        stream = ollama.chat(stream=True, **kwargs)
        try:
            for chunk in stream:
                if box["cancel"]:
                    break
                box["text"] += chunk["message"]["content"]
        except Exception as e:
            box["error"] = e
        finally:
            stream.close()                        # hang up -> Ollama stops this request

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    while worker.is_alive():
        if interrupt.wait(0.05):                  # you said something
            box["cancel"] = True
            raise Interrupted()
    if "error" in box:
        raise box["error"]
    return box["text"]


def ask_model(request, image_bytes, history, steps_done=(), controls=()):
    """Send the system prompt, the remembered text history, and the request
    WITH the newest screenshot. Old screenshots are never re-sent, which keeps
    each call fast. Returns a dict: {"say": str, "actions": list, "done": bool}.

    steps_done lists actions already taken for this request, so on later
    rounds the model knows where it is in the task."""
    content = request
    try:
        content += f"\n\n(Open windows: {actions.window_list_text()})"
    except Exception:
        pass                                      # not essential; carry on without it
    if controls:
        content += ("\n\n(Clickable controls in the active window, from Windows - exact "
                    f"names and positions: {uia.as_prompt(controls)})")
    if steps_done:
        content += ("\n\n(Actions you already did for this request: "
                    + "; ".join(steps_done)
                    + ". This is the screen NOW, after those actions. Look carefully: did "
                    "they actually work? If the request is complete, reply with no actions "
                    "and a short confirmation. If something went wrong (for example text "
                    "went into the wrong window), say so and fix it. Otherwise continue.)")

    # The instructions + anything you've taught her (memory.json).
    messages = [{"role": "system", "content": SYSTEM_PROMPT + memory.prompt_text()}]
    messages += list(history)
    messages.append({"role": "user", "content": content, "images": [image_bytes]})

    raw = call_model(model=OLLAMA_MODEL, messages=messages,
                     format=actions.REPLY_SCHEMA,         # force the JSON shape
                     options={"temperature": 0.2,         # steadier clicks
                              "num_predict": 500,         # stop runaway, repeating replies
                              "repeat_penalty": 1.15,
                              "num_ctx": CONTEXT},
                     keep_alive="30m")                    # keep the model loaded in VRAM
    try:
        reply = json.loads(raw)
    except json.JSONDecodeError:
        # Usually means the model rambled and got cut off. Don't read garbage aloud.
        print(f"  [llm] Unreadable reply, ignoring it: {raw[:120]!r}...")
        reply = {"say": "Sorry, I got mixed up. Can you say that again?",
                 "actions": [], "done": True}
    reply["say"] = clean_for_speech(reply.get("say", ""))
    reply.setdefault("actions", [])
    reply.setdefault("done", True)
    return reply


def locate(description, image_bytes):
    """Ask the model WHERE something is. This uses Qwen's built-in pointing
    format, which aims far better than asking for coordinates inside our JSON.
    Returns (x, y) on a 0-1000 scale, or None if it isn't on screen."""
    prompt = (f"Locate {description} in this image. Output its point coordinates "
              'in JSON format like [{"point_2d": [x, y], "label": "name"}].')
    text = call_model(model=OLLAMA_MODEL, keep_alive="30m",
                      options={"temperature": 0, "num_ctx": CONTEXT},
                      messages=[{"role": "user", "content": prompt, "images": [image_bytes]}])
    match = re.search(r"\[\s*(\d+)\s*,\s*(\d+)\s*\]", text)
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


def locate_zoomed(description, shot):
    """Vision aim in two passes: a first guess on the whole screen, then we crop
    the area around that guess, enlarge it, and ask again. Small targets become
    big, so the second guess is much more precise. Returns a screen pixel or None."""
    from PIL import Image

    first = locate(description, shot["big"])
    if first is None:
        return None
    x, y = actions.to_screen(first, shot["monitor"])

    full, mon = shot["full"], shot["monitor"]
    w, h = ZOOM_BOX
    left = min(max(x - mon["left"] - w // 2, 0), full.width - w)
    top = min(max(y - mon["top"] - h // 2, 0), full.height - h)
    crop = full.crop((left, top, left + w, top + h)).resize((w * 2, h * 2), Image.LANCZOS)
    buf = io.BytesIO()
    crop.save(buf, format="JPEG", quality=90)

    second = locate(description, buf.getvalue())
    if second is None:                           # not visible in the close-up: keep guess 1
        return x, y
    zx = mon["left"] + left + round(second[0] / 1000 * w)
    zy = mon["top"] + top + round(second[1] / 1000 * h)
    log(f"      vision: first guess ({x},{y}) -> zoomed ({zx},{zy})")
    return zx, zy


def resolve_click(description, control_id, shot, controls):
    """Decide where to click by COMPARING Windows' exact control list with the
    zoomed vision guess. Returns (x, y, how) or None if nothing fits."""
    picked = uia.by_id(controls, control_id) if control_id else None
    described = bool(description.strip())
    if picked and not described:
        # Only a number, no description: numbers alone are often made up, so this
        # control is only accepted if VISION independently finds the same one.
        seen = locate_zoomed(f"the '{picked['name']}' {picked['type'].lower()}", shot)
        if seen and uia.containing(controls, *seen) is picked:
            return (*picked["center"], f"control #{picked['id']} '{picked['name']}' "
                                       "(number only, confirmed by vision)")
        log(f"      rejected bare #{control_id} '{picked['name']}' (vision didn't confirm)")
        return None
    named, score, runner_up = uia.best_by_name(description, controls)

    # 1. The model's chosen control and the best name match agree: exact and sure.
    if picked and named is picked and score >= 0.5:
        return (*picked["center"], f"control #{picked['id']} '{picked['name']}' (id + name agree)")

    # 2. Otherwise ask vision (with zoom) and see which control it lands on.
    seen = locate_zoomed(description, shot)
    if seen:
        hit = uia.containing(controls, *seen)
        for cand in (picked, named):
            if cand and hit is cand:
                return (*cand["center"], f"control #{cand['id']} '{cand['name']}' "
                                         "(vision agrees)")
        if picked and uia.name_score(description, picked["name"]) >= 0.5:
            return (*picked["center"], f"control #{picked['id']} '{picked['name']}' "
                                       f"(vision disagreed, landed at {seen})")
        if named and score >= 0.75 and score - runner_up >= 0.2:
            return (*named["center"], f"control #{named['id']} '{named['name']}' "
                                      f"(clear name match; vision disagreed)")
        if hit:                                   # snap the guess onto the real control
            return (*hit["center"], f"vision, snapped to control '{hit['name']}'")
        return (*seen, "vision only (no matching control)")

    # 3. Vision can't find it either: trust a solid control match if there is one.
    if picked:
        return (*picked["center"], f"control #{picked['id']} '{picked['name']}' (vision unsure)")
    if named and score >= 0.75:
        return (*named["center"], f"control #{named['id']} '{named['name']}' (name match)")
    return None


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
    """Uses the built-in Windows voices (SAPI5). Fully offline."""

    def __init__(self, rate=185):
        self.rate = rate

    def speak(self, text):
        import pythoncom
        import pyttsx3
        pythoncom.CoInitialize()          # needed because we speak from a background thread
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
      af_heart, af_bella, af_nicole - American female (af_heart is the best quality)
      bf_emma, bf_isabella          - British female
      am_michael, bm_george         - male voices"""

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
    """Use Kokoro if its model files are present, otherwise the Windows voices.
    To add another engine (e.g. Piper), write a class with a speak(text) method
    and return it here."""
    if TTS_ENGINE == "kokoro":
        try:
            speaker = KokoroSpeaker(KOKORO_VOICE)
            print(f"[tts] Kokoro voice '{KOKORO_VOICE}'")
            return speaker
        except Exception as e:
            print(f"[tts] Kokoro unavailable ({e}); using Windows voice")
    return Pyttsx3Speaker()


class Voice:
    """Speaks from a queue in a background thread. say() returns IMMEDIATELY, so
    Sienna never waits for herself to finish talking before working or listening."""

    def __init__(self, speaker):
        self.speaker = speaker
        self.lines = queue.Queue()                # sentences waiting to be spoken
        self.pending = 0                          # queued + currently speaking
        self.speaking = False
        self.muted = START_MUTED                  # True = replies are shown, not spoken
        self.last_spoke_end = 0.0                 # when she last finished talking
        self.recent = deque(maxlen=5)             # her last few sentences (for echo check)
        threading.Thread(target=self._worker, daemon=True).start()

    def say(self, text):
        if not text:
            return
        self.recent.append(text)
        if self.muted:                            # muted: skip the audio, but still count
            self.last_spoke_end = time.time()     # it as "just replied" for follow-ups
            return
        self.pending += 1
        self.lines.put(text)

    def _worker(self):
        while True:
            text = self.lines.get()
            self.speaking = True
            ui.set_speaking(True)                 # bouncing bars on the overlay
            try:
                self.speaker.speak(text)
            except Exception as e:
                print(f"  [tts] {e}")
            finally:
                self.pending = max(0, self.pending - 1)
                self.speaking = False
                self.last_spoke_end = time.time()
                ui.set_speaking(False)

    def is_echo(self, heard):
        """Did the mic just pick up Sienna's OWN voice from the speakers?
        True if what was heard closely matches something she said moments ago."""
        if not self.speaking and time.time() - self.last_spoke_end > 4:
            return False
        if not ECHO_FILTER or self.muted:         # headphones / muted: no echo possible
            return False
        h = normalize(heard)
        if len(h.split()) < 4:
            # Too short to tell apart from you (her "...tell me when to stop" vs your
            # "stop"), so never throw short things away as echo.
            return False
        for said in self.recent:
            s = normalize(said)
            if h in s or difflib.SequenceMatcher(None, h, s).ratio() > 0.75:
                return True
        return False

    def wait(self, timeout=30):
        """Wait until she has said everything queued (only used where that matters,
        e.g. before recording you). Gives up after `timeout` seconds."""
        end = time.time() + timeout
        while self.pending and time.time() < end:
            time.sleep(0.05)
        if self.pending:
            print("  [tts] speech got stuck - skipping it")
            self.stop()

    def stop(self):
        """Cut off whatever she's saying right now, and drop anything queued."""
        import sounddevice as sd
        while True:
            try:
                self.lines.get_nowait()
                self.pending = max(0, self.pending - 1)
            except queue.Empty:
                break
        sd.stop()

    def set_muted(self, on):
        self.muted = on
        if on:
            self.stop()                           # go quiet immediately
        print(f"  [voice] {'Muted - replies are shown but not spoken' if on else 'Unmuted'}")
        ui.set_muted(on)

    def toggle_mute(self):
        self.set_muted(not self.muted)


# The on-screen status panel (overlay.py). Replaced with the real one in main();
# until then (and in --test runs) this stand-in quietly ignores every update.
ui = overlay.NoOverlay()


# ---------------------------------------------------------------------------
# 6. One request: look -> think -> speak/act -> look again if needed
# ---------------------------------------------------------------------------
class Cancelled(Exception):
    """You said "stop" (or quit) while Sienna was working."""


class TeachRequested(Exception):
    """You said "watch what I'm doing" while Sienna was working."""


def check_inbox():
    """Anything new you said (or typed) while Sienna was busy? Returns a list of
    additions; raises Cancelled if one of them was "stop"."""
    interrupt.clear()                             # we're handling whatever set it
    added = []
    waited = False
    while True:
        try:
            text = inbox.get_nowait()
        except queue.Empty:
            if added and not waited:
                waited = True
                wait_for_rest_of_sentence(added[-1])   # you may still be talking
                interrupt.clear()
                continue
            # Pieces of one sentence ("search for" + "Homesick by...") become one.
            return [" ".join(added)] if added else []
        if text is QUIT:
            inbox.put(QUIT)                       # let the main loop see it too
            raise Cancelled()
        if is_stop(text):
            raise Cancelled()
        if is_teach(text):
            raise TeachRequested()
        added.append(text)


def handle_request(request, history, voice, max_steps=None):
    """Runs up to MAX_STEPS look-act rounds. Returns (everything Sienna said,
    the final request including anything you added while she worked)."""
    max_steps = max_steps or MAX_STEPS
    steps_done = []
    said = []
    corrections = []                              # what you told her mid-task (for lessons)
    original = request
    shot_time = model_time = 0.0

    def take_in(additions):
        """You said something mid-task: fold it into the request so she adjusts."""
        nonlocal request
        corrections.extend(additions)
        for extra in additions:
            print(f"  You (while she worked): {extra}")
            ui.you(extra)
            request += (f"\n(While you were working on this, the user just said: \"{extra}\". "
                        "If that's a NEW, different request, drop the earlier task and do "
                        "this instead. If it's a correction or extra detail, adjust.)")

    step = 0
    while True:
        if step >= max_steps:
            print(f"  (stopped after {max_steps} steps)")
            break
        take_in(check_inbox())
        t = time.perf_counter()
        shot = take_screenshot()
        try:
            controls = uia.foreground_controls(shot["monitor"])   # exact click targets
        except Exception as e:
            log(f"  (couldn't read the window's controls: {e})")
            controls = []
        shot_time += time.perf_counter() - t

        ui.status("thinking", "Thinking..." if not steps_done else "Checking the result...")
        t = time.perf_counter()
        try:
            reply = ask_model(request, shot["small"], history, steps_done, controls)
        except Interrupted:                       # you spoke mid-thought: re-plan right away
            continue
        model_time += time.perf_counter() - t
        step += 1

        additions = check_inbox()
        if additions:                             # you changed your mind while she thought
            take_in(additions)
            continue                              # plan again with the new info

        log(f"  plan (step {step}): say={reply['say']!r} actions={json.dumps(reply['actions'])}")
        if reply["say"]:
            print(f"Sienna> {reply['say']}")
            said.append(reply["say"])
            ui.sienna(reply["say"])
            voice.say(reply["say"])

        todo = reply["actions"][:MAX_ACTIONS_PER_STEP] if ALLOW_ACTIONS else []
        if not todo:
            break

        def find(action):
            """Where to click: Windows' control list and zoomed vision, compared."""
            description = action.get("text", "")
            found = resolve_click(description, action.get("id"), shot, controls)
            if found is None:
                return None
            x, y, how = found
            hit = uia.containing(controls, x, y)
            if hit and uia.is_risky(hit["name"]) and not uia.is_risky(description):
                # e.g. it was about to press "Close" when you never asked to close anything
                log(f"      BLOCKED risky click on '{hit['name']}' (asked for {description!r})")
                print(f"    (blocked: won't click '{hit['name']}' - you didn't ask for that)")
                return None
            print(f"    aim: {how}")
            log(f"      aim: {how}")
            return x, y

        try:
            for action in todo:
                additions = check_inbox()
                if additions:                     # you said something: stop and re-plan
                    take_in(additions)
                    break
                print(f"  [do] {actions.describe(action)}")
                if action.get("type") in ("mute_voice", "unmute_voice"):    # her own voice
                    voice.set_muted(action["type"] == "mute_voice")
                    steps_done.append(action["type"])
                    continue
                ui.status("acting", actions.friendly(action))

                def show_and_log(x, y):
                    log(f"    {actions.describe(action)} -> clicked screen pixel ({x}, {y})")
                    ui.target(x, y)
                log(f"    do {actions.describe(action)}")
                pause = actions.run_action(action, shot["monitor"], find, on_target=show_and_log)
                steps_done.append(actions.describe(action))
                interrupt.wait(pause)             # let the screen settle - unless you speak
                if action.get("type") in ("switch_to", "open_app", "open_url"):
                    # A different window is in front now: the screenshot and control
                    # list are out of date, so look again before doing anything else.
                    break
        except Interrupted:                       # you spoke while she was aiming a click
            continue
        except actions.NotFound as e:
            # Tell the model on the next round, so it can try something else.
            print(f"    (couldn't find '{e}' on screen)")
            log(f"    couldn't find {e}")
            ui.status("error", f"Couldn't find {e}")
            steps_done.append(f"tried to click '{e}' but could not find it")
            continue
        except actions.pyautogui.FailSafeException:
            print("  [stop] Mouse moved to a corner - stopping.")
            ui.status("error", "Stopped (mouse in corner)")
            voice.say("Okay, stopping.")
            break

        # We don't trust "done" right after acting: the loop goes round once more so
        # she can LOOK at the result and confirm (or fix) it. It ends when she
        # replies with no actions, or after max_steps rounds.

    print(f"  (screenshots {shot_time:.2f}s, model {model_time:.1f}s, {step} step(s))")
    real = [c for c in corrections if looks_like_correction(c)]
    if real and LEARN_FROM_CORRECTIONS:
        learn_from_corrections(original, real, steps_done, " ".join(said))
    return " ".join(said), request


CORRECTION_CUES = ("no", "not", "wrong", "instead", "should", "dont", "don't", "isnt", "isn't",
                   "the other", "actually", "you clicked", "you opened", "it's in", "its in",
                   "reason", "mistake", "that's not", "thats not")


def looks_like_correction(text):
    """Only real corrections become lessons - not background noise that Whisper
    turned into words ("findings for a former task force") or casual chat."""
    words = normalize(text).split()
    if len(words) < 3:
        return False
    plain = " " + " ".join(words) + " "
    return any(f" {cue} " in plain for cue in CORRECTION_CUES)


def learn_from_corrections(original, corrections, steps_done, said):
    """You corrected her mid-task. Ask the model what the general lesson is, and
    save it to memory.json so every future request includes it."""
    prompt = (
        f"You are Sienna, a voice assistant controlling a Windows PC. While doing the request "
        f"\"{original}\", the user corrected you: "
        + "; ".join(f'"{c}"' for c in corrections)
        + f".\nWhat you did: {'; '.join(steps_done) or 'nothing yet'}.\nWhat you said: {said}\n\n"
        "Write ONE short, general lesson for next time (max 25 words), for example: "
        "\"The Claude permission prompt is a 'Yes' button in the Claude panel inside VS Code, "
        "not in PowerShell.\" The lesson must be a SPECIFIC fact: where something is on "
        "screen, which app or button to use, or what the user means by a word. Never write "
        "general behaviour rules (like 'always confirm' or 'ask first').\n"
        "If the user simply changed their mind or asked for something different (\"actually, "
        "open Discord instead\"), or was chatting, that is NOT a mistake: set useful to false.\n"
        'Reply with JSON: {"useful": true or false, "lesson": "..."}')
    schema = {"type": "object", "required": ["useful", "lesson"],
              "properties": {"useful": {"type": "boolean"}, "lesson": {"type": "string"}}}
    try:
        raw = call_model(model=OLLAMA_MODEL, format=schema, keep_alive="30m",
                         options={"temperature": 0.2, "num_predict": 120, "num_ctx": CONTEXT},
                         messages=[{"role": "user", "content": prompt}])
        result = json.loads(raw)
    except (Interrupted, Exception) as e:
        log(f"  (couldn't work out a lesson: {e.__class__.__name__})")
        return
    if result.get("useful") and result.get("lesson", "").strip():
        memory.add_lesson(result["lesson"])
        print(f"  [memory] Learned: {result['lesson']}")
        log(f"  learned lesson: {result['lesson']}")


# ---------------------------------------------------------------------------
# 7. Always-on listening: what to do with each thing the mic hears
# ---------------------------------------------------------------------------
inbox = queue.Queue()     # requests waiting for Sienna (spoken or typed)
QUIT = object()           # special inbox item: shut down
busy = False              # is Sienna working on a request right now?
ear = None                # the always-on listener (set in main)


def wait_for_rest_of_sentence(last_text="", timeout=5.0):
    """If you're still mid-sentence (or Whisper is still writing it down), wait, so
    she acts on your WHOLE sentence instead of the first half of it.
    If what we have so far doesn't end like a finished sentence ("Now I want you to
    search" - no full stop), give you a little extra time to carry on."""
    if ear is None:
        return
    end = time.time() + timeout
    if last_text and not re.search(r"[.!?]\s*$", last_text.strip()):
        grace = time.time() + INCOMPLETE_GRACE
        while time.time() < grace and not ear.busy_hearing():
            time.sleep(0.05)
    while ear.busy_hearing() and time.time() < end:
        time.sleep(0.05)


LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sienna.log")
sleeping = False          # paused with "stop listening" / "go to sleep"?


def normalize(text):
    """Lowercase, letters and spaces only - for comparing what was said."""
    return re.sub(r"[^a-z' ]", "", text.lower()).strip()


STOP_WORDS = {"stop", "cancel", "enough", "halt", "abort", "quit", "end", "pause", "freeze"}
NEGATORS = {"why", "whyd", "dont", "didnt", "not", "never", "cant", "wont", "shouldnt"}
FILLER = {"okay", "ok", "no", "please", "hey", "just", "oh", "um", "uh", "and", "sienna",
          "siena", "cienna", "right", "alright", "now", "wait"}


def is_stop(text, busy_now=None):
    """Does this mean "stop what you're doing"?
    Always: exact phrases like "stop", "cancel that", "never mind".
    While she's busy (or looping) we're much more generous: anything short whose
    first real word is stop/cancel/enough/... counts ("stop the loop", "okay stop
    it", "please stop scrolling", "that's enough"). When she's idle, "stop the
    music" is left alone so it can be a normal request."""
    words = normalize(text).split()
    if words and difflib.get_close_matches(words[0], WAKE_WORDS, n=1, cutoff=0.75):
        words = words[1:]                         # "Sienna, stop" -> "stop"
    if " ".join(words) in STOP_PHRASES:
        return True
    if not (busy if busy_now is None else busy_now):
        return False
    plain = [w.replace("'", "") for w in words]
    # A plain "No." / "no no no" while she's working means stop.
    if plain and all(w in ("no", "nope", "nah") for w in plain):
        return True
    # "stop" / "cancel" / "abort" ANYWHERE ("you're wrong, just stop", "I want you to
    # stop") - except complaints that mean the opposite ("why'd you stop?", "don't stop").
    for i, w in enumerate(plain):
        if w in ("stop", "cancel", "abort", "halt"):
            if not any(b in NEGATORS for b in plain[max(0, i - 2):i]):
                return True
    core = [w for w in plain if w not in FILLER]
    phrase = " ".join(core)
    return bool(core) and (core[0] in STOP_WORDS or phrase.startswith(
        ("thats enough", "end the loop", "stop the loop")))


def strip_wake_word(text):
    """'Hey Sienna, open Spotify' -> (True, 'open Spotify').
    Her name only counts at the START ("Sienna, ..." or "Hey Sienna, ..."), so
    "I told Sienna to stop" doesn't wake her. Near-misses like 'Siena' or
    'Cienna' count too, because Whisper doesn't always spell her name the same."""
    words = text.split()
    start = 1 if words and normalize(words[0]) in ("hey", "hi", "ok", "okay", "yo", "oi") else 0
    if len(words) > start and difflib.get_close_matches(
            normalize(words[start]), WAKE_WORDS, n=1, cutoff=0.75):
        return True, " ".join(words[start + 1:]).lstrip(" ,.!?")
    return False, text


def is_teach(text):
    return re.search(TEACH_PATTERN, text.lower()) is not None


def is_done(text):
    return normalize(text) in DONE_PHRASES


def is_loop(text):
    return re.search(LOOP_PATTERN, text.lower()) is not None


def loop_interval(text):
    """'every 5 minutes' -> 300 seconds. Otherwise the short default pause."""
    m = re.search(r"every (\d+) ?(s|sec|secs|seconds?|min|mins|minutes?)\b", text.lower())
    if not m:
        return LOOP_PAUSE
    return int(m.group(1)) * (60 if m.group(2).startswith("m") else 1)


MUTE_INSIDE = ("mute yourself", "be quiet", "stop talking", "shut up", "dont want to hear you",
               "don't want to hear you", "stop speaking", "go quiet", "no more talking",
               "mute your voice", "mute sienna")
UNMUTE_INSIDE = ("unmute yourself", "start talking", "talk again", "speak again",
                 "you can talk", "unmute your voice", "unmute sienna", "talk to me")


def mute_intent(text):
    """'Okay wait, mute' / 'I don't want to hear you' -> "mute"; 'unmute' -> "unmute";
    anything else -> None. Filler words ("okay", "wait", "no"...) are ignored, so a
    plain "mute" means HER voice. "Mute Spotify" is left alone (a normal request)."""
    plain = normalize(text)
    core = " ".join(w for w in plain.split() if w not in FILLER)
    if core in UNMUTE_PHRASES or any(p in plain for p in UNMUTE_INSIDE):
        return "unmute"
    if core in MUTE_PHRASES or any(p in plain for p in MUTE_INSIDE):
        return "mute"
    return None


def handle_mute_command(text, voice):
    """Mute/unmute her voice if that's what you said. Returns True if it was."""
    intent = mute_intent(text)
    if intent == "mute":
        if not voice.muted:
            voice.set_muted(True)
    elif intent == "unmute":
        voice.set_muted(False)
        voice.say("Okay, I'll talk again.")
    else:
        return False
    log(f"  -> {intent.upper()}")
    return True


def start_mute_hotkey(voice):
    """Ctrl+Alt+M (MUTE_KEY) toggles mute from any app, using Windows' own
    RegisterHotKey (more reliable than listening to every key press)."""
    def run():
        import ctypes
        from ctypes import wintypes
        user32 = ctypes.windll.user32
        MOD_ALT, MOD_CONTROL, MOD_NOREPEAT, WM_HOTKEY = 0x1, 0x2, 0x4000, 0x0312
        if not user32.RegisterHotKey(None, 1, MOD_CONTROL | MOD_ALT | MOD_NOREPEAT,
                                     ord(MUTE_KEY)):
            print(f"  [voice] Couldn't register Ctrl+Alt+{MUTE_KEY} (another app uses it?)")
            return
        msg = wintypes.MSG()
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:   # wait for key presses
            if msg.message == WM_HOTKEY:
                voice.toggle_mute()
    threading.Thread(target=run, daemon=True).start()


def handle_memory_command(text, voice):
    """'Remember that ...' and 'forget that'. Returns True if it was one."""
    if re.match(r"^(please )?forget (that|it|the last thing|what i (showed|taught|told) you)\b",
                normalize(text)):
        gone = memory.forget_last()
        reply = f"Okay, I forgot {memory.describe(gone)}." if gone else "There was nothing to forget."
    else:
        m = re.match(r"^\W*(please\s+)?remember\s+(that\s+)?(.+)", text, re.IGNORECASE)
        if not m:
            return False
        memory.add_fact(m.group(3).strip())
        reply = "Okay, I'll remember that."
    print(f"Sienna> {reply}")
    ui.sienna(reply)
    voice.say(reply)
    return True


def run_teaching(voice, goal=None):
    """'Watch what I'm doing': record you doing a task, then learn how (teach.py).
    `goal` is what you'd asked for just before, if any, so she knows what it's for."""
    print("  [teach] Watching you. Do the task, then say \"done\".")
    ui.status("listening", "Watching you - say \"done\" when you're finished")
    voice.say("Okay, show me. Say done when you're finished.")
    voice.wait()
    recorder = teach.Recorder()
    recorder.start()
    narration = []
    try:
        while True:
            try:
                text = inbox.get(timeout=0.5)
            except queue.Empty:
                continue
            if text is QUIT:
                inbox.put(QUIT)
                return
            if is_stop(text):
                voice.say("Okay, I won't learn that.")
                return
            if is_done(text):
                break
            narration.append(text)                # "this is my gaming playlist" etc.
            print(f"  [teach] you said: {text}")
            ui.you(text)
    finally:
        events = recorder.stop()

    if not events:
        voice.say("I didn't see you do anything, so I didn't learn anything.")
        return
    print(f"  [teach] Recorded {len(events)} steps. Working out what you did...")
    ui.status("thinking", "Learning what you showed me...")
    learned = teach.summarize(events, goal, " ".join(narration), OLLAMA_MODEL)
    memory.add_skill(learned["task"], learned["how"])
    print(f"  [teach] Learned how to {learned['task']}:\n          {learned['how']}")
    reply = f"Got it. Next time I'll {learned['task']} the way you showed me."
    ui.sienna(reply)
    voice.say(reply)


def run_loop(request, history, voice):
    """Repeat a request round after round until you say "stop" (which raises
    Cancelled). Things you say in between are kept for the following rounds."""
    pause = loop_interval(request)
    print(f"  [loop] Repeating until you say stop (pause {pause:.0f}s between rounds)")
    rnd = 0
    while True:
        rnd += 1
        ui.status("thinking", f"Round {rnd} - say \"stop\" to end the loop")
        note = (f"\n(This request repeats in a loop until the user says stop. This is round "
                f"{rnd}: do one round now, then stop and reply with no more actions.)")
        # Max 3 look-act steps per round, so one round can't turn into many.
        _, final = handle_request(request + note, history, voice, max_steps=3)
        request = final.replace(note, "")         # keep anything you added mid-round
        ui.status("idle", f"Loop: next round in {pause:.0f}s - say \"stop\" to end")
        wait_until = time.time() + pause
        while time.time() < wait_until:
            for extra in check_inbox():           # raises Cancelled when you say "stop"
                print(f"  You (during the loop): {extra}")
                request += f'\n(The user added: "{extra}". Take this into account from now on.)'
            time.sleep(0.2)


def log(line):
    """Everything she hears and decides goes to sienna.log, so problems can be traced."""
    try:
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(time.strftime("%H:%M:%S ") + line + "\n")
    except OSError:
        pass


def on_heard(text, voice):
    """Called (from the listener thread) with each thing you said."""
    global sleeping
    log(f"heard {text!r} (busy={busy}, speaking={voice.speaking}, sleeping={sleeping})")

    # "Stop" comes FIRST: it must never be lost to the echo filter or anything else.
    # ("stop listening" = sleep and "stop talking" = mute are handled further down.)
    special = normalize(text) in SLEEP_PHRASES or mute_intent(text) is not None
    if not sleeping and not special and is_stop(text):
        print(f"  [stop] heard {text!r}")
        log("  -> STOP")
        voice.stop()
        if busy:
            inbox.put("stop")
            interrupt.set()
        return

    if voice.is_echo(text):
        print(f"  (ignored my own voice: {text!r})")
        log("  -> ignored as echo")
        return

    woke, command = strip_wake_word(text)
    plain = normalize(text)

    if handle_mute_command(command if woke else text, voice):   # works even while asleep
        return

    if plain in SLEEP_PHRASES:
        sleeping = True
        print("  [listen] Sleeping. Say \"Sienna\" or \"wake up\" to wake me.")
        if busy:
            inbox.put("stop")                     # also cancel anything in progress
            interrupt.set()
        voice.say("Okay, I'll stop listening. Say Sienna when you need me.")
        return
    if sleeping:                                  # paused: only her name / "wake up" count
        if not (woke or plain in WAKE_PHRASES):
            return
        sleeping = False
        print("  [listen] Awake again.")
        if not command or plain in WAKE_PHRASES:  # just "Sienna" / "wake up"
            voice.say("I'm listening.")
            return
        # "Sienna, open Spotify" while asleep: wake up AND do it (falls through).

    in_conversation = busy or voice.speaking or (
        time.time() - voice.last_spoke_end < FOLLOW_UP_SECONDS)
    if REQUIRE_WAKE_WORD and not woke and not in_conversation:
        print(f"  (heard, but you didn't say 'Sienna': {text!r})")
        return

    voice.stop()                                  # you're talking: she stops talking
    if not command:                               # just "Sienna?"
        voice.say("Yes?")
        return
    inbox.put(command)
    log(f"  -> request {command!r}")
    if busy:
        interrupt.set()                           # make her react NOW, not after this step


def read_keyboard():
    """Typed requests still work: anything you type + Enter goes in the inbox."""
    while True:
        try:
            line = input().strip()
        except (EOFError, KeyboardInterrupt):
            inbox.put(QUIT)
            return
        if not line:
            continue
        if line.lower() == "q":
            inbox.put(QUIT)
            return
        if line in actions.RECENTLY_TYPED:        # she typed into her own terminal
            continue
        inbox.put(line)
        if busy:
            interrupt.set()


def using_headphones():
    """Is the sound output a headset/headphones? Then her voice can't leak into the
    mic, and the echo filter would only risk throwing away things you said."""
    try:
        import sounddevice as sd
        name = sd.query_devices(kind="output")["name"].lower()
        return any(k in name for k in ("headset", "headphone", "earphone", "earbud",
                                       "buds", "airpods", "freedsp"))
    except Exception:
        return False


def warm_up_model():
    """Load the vision model into memory now, so the first request isn't slow."""
    import ollama
    ollama.generate(model=OLLAMA_MODEL, prompt="", keep_alive="30m",
                    options={"num_ctx": CONTEXT})


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
def main():
    global ui, busy, ear, ECHO_FILTER
    print("Loading Sienna...")
    voice_box = {}                                # filled in below; lets the button find it
    ui = overlay.start(enabled=SHOW_OVERLAY,
                       on_mute_click=lambda: voice_box["voice"].toggle_mute())
    ui.status("thinking", "Loading speech models...")
    whisper = load_whisper()
    voice = voice_box["voice"] = Voice(make_speaker())
    ui.set_muted(voice.muted)
    start_mute_hotkey(voice)
    history = deque(maxlen=HISTORY_TURNS * 2)    # user + assistant messages

    print(f"[llm] Loading '{OLLAMA_MODEL}' (the first time can take ~45 s)...")
    ui.status("thinking", "Loading the vision model...")
    try:
        warm_up_model()
    except Exception as e:
        print(f"  [llm] Couldn't preload the model: {e}")
    print(f"[act] Computer control is {'ON' if ALLOW_ACTIONS else 'OFF'}"
          + (" (move the mouse into a screen corner to stop)" if ALLOW_ACTIONS else ""))

    if using_headphones():
        ECHO_FILTER = False
        print("[listen] Headphones detected - echo filter off")
    ear = listener.Listener(
        transcribe=lambda audio: transcribe(whisper, audio),
        on_text=lambda text: on_heard(text, voice),
        on_hearing=ui.set_hearing,
        is_speaking=lambda: voice.speaking,
        device=MIC_DEVICE)
    try:
        ear.start()
    except Exception as e:
        print(f"  [mic] Can't open the microphone ({e}). You can still type requests.")
    threading.Thread(target=read_keyboard, daemon=True).start()

    wake = "say \"Sienna, ...\"" if REQUIRE_WAKE_WORD else "just talk"
    idle_text = f"Listening - {wake}"
    print(f"\nReady and listening. To ask something, {wake} (or type it + Enter).")
    print("Say \"stop\" any time to cancel. Say \"stop listening\" to pause her, and")
    print("\"Sienna\" or \"wake up\" to bring her back. Type q + Enter (or Ctrl+C) to quit.")
    print("Mute her voice: the Mute button by the status panel, Ctrl+Alt+M, or say \"be quiet\".\n")
    last_request, last_request_time = None, 0.0   # for "no no, watch what I'm doing"
    n = len(memory.load())
    if n:
        print(f"[memory] {n} thing(s) you taught me are loaded from memory.json\n")

    while True:
        ui.status("idle", "Sleeping - say \"Sienna\" or \"wake up\"" if sleeping else idle_text)
        try:
            text = inbox.get(timeout=0.5)
        except queue.Empty:
            continue
        except KeyboardInterrupt:
            break
        if text is QUIT:
            break
        # You may have paused mid-sentence: wait for the rest and glue it together.
        while True:
            wait_for_rest_of_sentence(text)
            if inbox.empty():
                break
            more = inbox.get_nowait()
            if more is QUIT:
                inbox.put(QUIT)
                break
            text += " " + more
        if is_stop(text):                         # "stop" with nothing running
            voice.stop()
            continue
        if handle_mute_command(text, voice):      # typed "mute" / "unmute"
            continue

        print(f"You> {text}")
        ui.you(text)
        start = time.perf_counter()
        busy = True                               # no wake word needed while busy
        try:
            if is_teach(text):                    # "watch what I'm doing"
                recent = time.time() - last_request_time < 120
                run_teaching(voice, goal=last_request if recent else None)
                continue
            if handle_memory_command(text, voice):  # "remember that..." / "forget that"
                continue
            if is_loop(text):                     # "...in a loop" / "until I say stop"
                run_loop(text, history, voice)
                continue
            answer, request = handle_request(text, history, voice)
            last_request, last_request_time = request, time.time()
        except TeachRequested:                    # "no no, watch what I'm doing" mid-task
            voice.stop()
            try:
                run_teaching(voice, goal=text)
            except (Cancelled, KeyboardInterrupt):
                pass
            continue
        except (Cancelled, KeyboardInterrupt):    # you said "stop" (or pressed Ctrl+C)
            voice.stop()
            print("  (stopped)\n")
            ui.sienna("Okay, stopped.")
            continue
        except Exception as e:
            print(f"  [error] {e.__class__.__name__}: {e}")
            print("  Is Ollama running? Try: ollama ps")
            print("  If it mentions a CUDA error, the GPU is out of memory: close other")
            print("  GPU-heavy apps (games, other models) or run with --fast.\n")
            ui.status("error", f"Error: {e.__class__.__name__} (see terminal)")
            time.sleep(2)
            continue
        finally:
            busy = False

        print(f"  ({time.perf_counter() - start:.1f}s total)\n")
        # Remember the text only (no images) for follow-up requests.
        history.append({"role": "user", "content": request})
        history.append({"role": "assistant", "content": answer or "(done)"})

    voice.stop()
    ui.close()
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

    elif part == "listen":
        # Shows what the always-on mic hears, and whether it would wake Sienna.
        model = load_whisper()
        ear = listener.Listener(
            transcribe=lambda audio: transcribe(model, audio),
            on_text=lambda text: print(f"  heard: {text!r}  ->  "
                                       + ("WAKES SIENNA: " + repr(strip_wake_word(text)[1])
                                          if strip_wake_word(text)[0] else "ignored (no 'Sienna')")),
            on_hearing=lambda on: print("  [talking...]" if on else "  [stopped]"),
            device=MIC_DEVICE)
        ear.start()
        print("Listening for 60 s. Talk normally, and try \"Sienna, open Spotify\".")
        try:
            time.sleep(60)
        except KeyboardInterrupt:
            pass
        ear.stop()

    elif part == "screen":
        t = time.perf_counter()
        shot = take_screenshot(save_path="last_screenshot.png")
        m = shot["monitor"]
        print(f"Screenshot: {len(shot['small']) // 1024} KB JPEG in {time.perf_counter() - t:.2f}s "
              f"(screen {m['width']}x{m['height']}, saved last_screenshot.png)")

    elif part == "vision":
        t = time.perf_counter()
        shot = take_screenshot()
        reply = ask_model("Briefly, what is on my screen? Don't do any actions.", shot["small"], [])
        print("Answer:", reply["say"])
        print(f"Took {time.perf_counter() - t:.1f}s (first run includes loading the model)")

    elif part == "click":
        # Shows where Sienna WOULD click, without clicking. Great for checking aim.
        from PIL import Image, ImageDraw
        target = input("What should she click on? (e.g. 'the File menu') ").strip()
        shot = take_screenshot(save_path="last_click.png")
        controls = uia.foreground_controls(shot["monitor"])
        print(f"Windows lists {len(controls)} clickable controls in the active window.")
        t = time.perf_counter()
        found = resolve_click(target, None, shot, controls)
        print(f"Located in {time.perf_counter() - t:.1f}s")
        if found is None:
            print(f"She couldn't find '{target}' on screen.")
            return
        x, y, how = found
        img = Image.open("last_click.png")
        m = shot["monitor"]
        px = (x - m["left"]) / m["width"] * img.width
        py = (y - m["top"]) / m["height"] * img.height
        ImageDraw.Draw(img).ellipse((px - 12, py - 12, px + 12, py + 12), outline="red", width=4)
        img.save("last_click.png")
        print(f"Would click screen pixel ({x}, {y}) - {how}")
        print("Saved last_click.png with a red circle where she'd click.")

    elif part == "tts":
        make_speaker().speak("Hello, I am Sienna. Text to speech is working.")
        print("Did you hear it? If so, TTS works.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sienna offline voice assistant")
    parser.add_argument("--test", choices=["mic", "stt", "listen", "screen", "vision", "click",
                                           "tts"],
                        help="test a single part instead of running the assistant")
    parser.add_argument("--fast", action="store_true",
                        help=f"use the smaller, faster model ({FAST_MODEL})")
    parser.add_argument("--abliterated", action="store_true",
                        help=f"use the uncensored model ({ABLITERATED_MODEL})")
    parser.add_argument("--no-actions", action="store_true",
                        help="answer only; never control the mouse or keyboard")
    parser.add_argument("--no-overlay", action="store_true",
                        help="don't show the on-screen status panel")
    parser.add_argument("--wake-word", action="store_true",
                        help="only react when you start with \"Sienna, ...\"")
    parser.add_argument("--muted", action="store_true",
                        help="start with her voice muted (replies shown, not spoken)")
    args = parser.parse_args()
    if args.fast:
        OLLAMA_MODEL = FAST_MODEL                 # module-level, so ask_model sees it
    if args.abliterated:
        OLLAMA_MODEL = ABLITERATED_MODEL
    if args.no_actions:
        ALLOW_ACTIONS = False
    if args.no_overlay:
        SHOW_OVERLAY = False
    if args.wake_word:
        REQUIRE_WAKE_WORD = True
    if args.muted:
        START_MUTED = True
    if args.test:
        run_test(args.test)
    else:
        main()
