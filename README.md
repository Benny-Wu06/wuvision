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
# 1. Get the vision model. Use qwen3-vl:4b if your GPU has less than 8 GB VRAM
#    (check with: nvidia-smi)
ollama pull qwen3-vl:8b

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

- **Enter** (with nothing typed): start recording. Talk, then press **Enter** again to stop.
- **Type a question + Enter**: ask without speaking.
- **q + Enter**: quit.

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
python sienna.py --test screen   # saves last_screenshot.png
python sienna.py --test vision   # asks Ollama what's on your screen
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
| `Error talking to Ollama` | Start Ollama (Start menu, or `ollama serve`) and check that `ollama list` shows `qwen3-vl:8b`. |
| Answers are very slow | Run `ollama ps` while it answers. `PROCESSOR` should say `100% GPU`. If it shows CPU, use `qwen3-vl:4b` or close other GPU-heavy apps. The first answer is always slower because the model has to load. |
| No sound | Check the Windows output device. Run `python sienna.py --test tts`. |
| Transcription is wrong | Speak closer to the mic, or try `WHISPER_MODEL = "medium.en"` (slower, more accurate). |
| `Activate.ps1 cannot be loaded` | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or run `.\.venv\Scripts\python.exe sienna.py` directly. |
