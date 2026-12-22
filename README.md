# Sienna

A basic, **fully offline** voice assistant for Windows that can see your screen.

You press Enter and talk, or type a question. Sienna transcribes your speech with
[faster-whisper](https://github.com/SYSTRAN/faster-whisper), takes a screenshot of your
main monitor, asks a local vision model in [Ollama](https://ollama.com) (`qwen3-vl`), and
reads the answer out loud. After the one-time model downloads, nothing leaves your PC.

## Requirements

- Windows 10/11
- Python 3.11 (`winget install -e --id Python.Python.3.11`)
- Ollama (`winget install -e --id Ollama.Ollama`)
- An NVIDIA GPU is recommended. Everything also works on the CPU, just slower.
- A microphone (optional: you can type instead)

## Setup

```powershell
# 1. Get the vision models (check your GPU memory with: nvidia-smi)
#    Default, smart: ~19 GB, needs ~16 GB VRAM + 32 GB RAM (part of it runs on the CPU)
ollama pull qwen3-vl:30b-a3b-instruct
#    Fast mode (--fast): ~6 GB. Under 8 GB VRAM use qwen3-vl:4b-instruct instead,
#    and set FAST_MODEL / OLLAMA_MODEL in sienna.py to match.
ollama pull qwen3-vl:8b-instruct

# 2. Create the virtual environment and install the Python packages
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 3. Download the Kokoro voice model (~350 MB) into models/
mkdir models
$b = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
curl.exe -L -o models/kokoro-v1.0.onnx "$b/kokoro-v1.0.onnx"
curl.exe -L -o models/voices-v1.0.bin  "$b/voices-v1.0.bin"
```

If the Kokoro files are missing, Sienna falls back to the built-in Windows voice.
You can change the voice with `KOKORO_VOICE` in `sienna.py`. The default is `af_heart` (American female); others
include `af_bella`, `af_nicole`, `bf_emma` and `am_michael`.

The first run downloads the Whisper `small.en` model (~500 MB) to your Hugging Face cache.

## Usage

```powershell
.\.venv\Scripts\Activate.ps1
python sienna.py
```

Sienna is **always listening**. There's no button to press.

- **Just talk**, for example "open Spotify" or "what's on my screen?". You don't need to say her
  name.
- **"Stop listening"** or **"go to sleep"** pauses her (for example when you're on a call). Say
  **"Sienna"** or **"wake up"** to bring her back. "Sienna, open Spotify" wakes her and does it.
- **Mute her voice** with the **Mute** button next to the status panel, **Ctrl+Alt+M** from any
  app, or by saying "be quiet" / "stop talking". She keeps listening and working, and her replies
  still appear on the overlay and in the terminal. Unmute the same way, or say "unmute" / "you can
  talk again". Start muted with `python sienna.py --muted`.
- To require her name every time ("Sienna, …"), run `python sienna.py --wake-word` or set
  `REQUIRE_WAKE_WORD = True`.
- **Talk while she works:**
  - **"stop"**, **"cancel"** or **"wait"** ends the current task immediately.
  - Anything else ("no, the second video") is added to the task, and she adjusts.
  - If she's talking when you speak, she stops talking.
- **"No no, watch what I'm doing"** (or "watch me", "let me show you"): she watches you do the task
  (clicks, typing, shortcuts, window switches). When you say **"done"**, she writes down how to do it
  and saves it to `memory.json`. Next time she does it your way. Don't type passwords while she's
  watching.
- **"Remember that …"** saves a fact, for example "remember that my main browser is Firefox".
  **"Forget that"** removes the last thing she learned.
- **Loops:** "… in a loop", "… until I say stop" or "… every 5 minutes" repeats the request round
  after round until you say **"stop"**.
- **Typing** a request in the terminal + Enter also works. **q + Enter** or **Ctrl+C** quits.
- To see what the mic hears and whether it would wake her, run `python sienna.py --test listen`.
- With speakers, she ignores her own voice (echo filter). Headphones work best.

### Computer control

Sienna can also **do** things you ask for, such as "open Spotify", "open YouTube and search for
lofi music", "click the like button", "scroll down" or "turn the volume up".

- She knows which windows are open. If you ask for something that's already running, she
  switches to it instead of opening another copy.
- After each action she takes a fresh screenshot and keeps going until the task is done
  (at most `MAX_STEPS` rounds).
- Every action is printed in the terminal (`[do] click 'the like button'`).
- **Emergency stop:** move your mouse hard into any corner of the screen.
- **Answer only, no control:** `python sienna.py --no-actions`, or set `ALLOW_ACTIONS = False`.
- **How she aims clicks.** She uses two methods and compares them:
  1. **Windows' control list.** Windows reports the active window's buttons, list items and links,
     with their exact names and positions (`uia.py`). She picks one by number, so there's no
     guessing.
  2. **Zoomed vision.** She guesses from the screenshot, then zooms into that area and guesses
     again, which is much more precise.

  When both point at the same control, the click is exact. When they disagree, the best name
  match wins. In apps that hide their controls (games, some Electron apps), she uses the zoomed
  vision guess. To check her aim without clicking, run `python sienna.py --test click`; the
  terminal and `sienna.log` show which method won.
- **She learns from corrections.** If you correct her mid-task ("no, the Yes button is in the
  Claude panel, not PowerShell"), she saves a one-line lesson to `memory.json` when she's done,
  and uses it from then on. Changing your mind ("actually, open Discord instead") isn't treated as
  a mistake. "Forget that" removes the last lesson.

### On-screen overlay

While Sienna runs, a small panel at the top of your screen shows what's happening: what she
heard, what she's doing (Listening, Transcribing, Thinking, Clicking: …), what she said, and
bouncing bars while she speaks. A green ring flashes where she's about to click.

The overlay is click-through, so your clicks go to the app underneath. It's also hidden from
screenshots, so Sienna never sees it. To turn it off, run `python sienna.py --no-overlay` or set
`SHOW_OVERLAY = False`.

**Fast mode:** `python sienna.py --fast` uses the smaller `qwen3-vl:8b-instruct`. It answers
in about 1 s instead of 2–4 s, and Whisper runs on the GPU, but it's noticeably less smart.
With the default 30B model, Whisper runs on the CPU (about 1 s), because the two don't fit on
a 16 GB GPU together.

**Abliterated mode** (optional): `python sienna.py --abliterated` uses
`huihui_ai/qwen3-vl-abliterated:8b-instruct`, a community version of qwen3-vl with its
refusals removed. Pull it first with `ollama pull huihui_ai/qwen3-vl-abliterated:8b-instruct`.
It's less filtered than the official model and may be slightly less accurate.

Every answer prints how long it took (speech-to-text, screenshot, model).
Sienna remembers your last 4 exchanges as text. Only the newest screenshot is sent.

### Testing the parts one at a time

```powershell
python sienna.py --test mic      # lists microphones and records a short clip
python sienna.py --test stt      # record + transcribe
python sienna.py --test listen   # always-on mic: shows what she hears for 60 s
python sienna.py --test screen   # saves last_screenshot.png
python sienna.py --test vision   # asks Ollama what's on your screen
python sienna.py --test click    # shows where she'd click (doesn't click)
python sienna.py --test tts      # speaks a test sentence
```

### Settings

Settings are at the top of `sienna.py`: `WHISPER_MODEL`, `OLLAMA_MODEL`, `SCREENSHOT_WIDTH`,
`HISTORY_TURNS`, `MIC_DEVICE`, and the `SYSTEM_PROMPT`.

### Swapping the voice engine

Speech output goes through small classes (`KokoroSpeaker`, `Pyttsx3Speaker`) that each have a
single `speak(text)` method. To add another engine such as [Piper](https://github.com/rhasspy/piper),
write a class with the same method and return it from `make_speaker()`.

## Troubleshooting

| Problem | Fix |
|---|---|
| `[stt] GPU failed ... using CPU int8` | Make sure you ran `pip install -r requirements.txt` (it installs the CUDA DLLs) and that your NVIDIA driver is up to date. CPU mode still works. |
| `Can't open microphone` / `Error querying device -1` | Windows has no default mic. Enable one in **Settings > System > Sound > Input**, or run `python sienna.py --test mic` and put the device number in `MIC_DEVICE`. |
| `Error talking to Ollama` | Start Ollama (Start menu, or `ollama serve`) and check that `ollama list` shows `qwen3-vl:30b-a3b-instruct`. |
| `CUDA error: shared object initialization failed` | The GPU is out of memory. Close games and other AI apps, run `ollama stop <model>` for models you're not using (see `ollama ps`), or use `--fast`. |
| Answers are very slow | Run `ollama ps` while it answers. For the 30B model, about `30%/70% CPU/GPU` is normal. If the CPU share is much higher, close other GPU-heavy apps or use `--fast`. The first answer after starting takes about 45 s while the model loads. |
| She gets stuck or does the wrong thing | Press **Ctrl+C** to stop the current request. Sienna keeps running. |
| No sound | Check the Windows output device. Run `python sienna.py --test tts`. |
| Transcription is wrong | Speak closer to the mic, or try `WHISPER_MODEL = "medium.en"` (slower, more accurate). |
| `Activate.ps1 cannot be loaded` | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or run `.\.venv\Scripts\python.exe sienna.py` directly. |
