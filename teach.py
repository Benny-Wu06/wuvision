"""
"Watch what I'm doing": Sienna learns a task by watching you do it.

While recording we note every click (plus a small screenshot around it, with a
red cross where you clicked), what you type, shortcuts, special keys and
scrolling. When you say "done", the vision model turns that recording into a
short recipe in plain words ("switch to Spotify, click 'Your Library', ...")
which memory.py saves for next time.

PRIVACY: keys are only recorded between "watch me" and "done", and only the
model's written summary is saved, not the raw recording. Still, don't type
passwords while she's watching.
"""

import io
import json
import threading
import time

import mss
from PIL import Image, ImageDraw
from pynput import keyboard, mouse

CROP_W, CROP_H = 520, 320       # size of the close-up saved for each click
MAX_IMAGES = 8                  # close-ups sent to the model (keeps it quick)

MODIFIERS = {keyboard.Key.ctrl, keyboard.Key.ctrl_l, keyboard.Key.ctrl_r,
             keyboard.Key.alt, keyboard.Key.alt_l, keyboard.Key.alt_r, keyboard.Key.alt_gr,
             keyboard.Key.cmd, keyboard.Key.cmd_l, keyboard.Key.cmd_r}
MOD_NAMES = {"ctrl": "ctrl", "alt": "alt", "cmd": "win"}


class Recorder:
    def start(self):
        self.events = []
        self.window = None
        self.typing = []                         # letters typed since the last other event
        self.held = set()                        # modifier keys currently held down
        self.window = None                       # window the last step happened in
        self.lock = threading.Lock()
        self.mouse = mouse.Listener(on_click=self._on_click, on_scroll=self._on_scroll)
        self.keys = keyboard.Listener(on_press=self._on_press, on_release=self._on_release)
        self.mouse.start()
        self.keys.start()

    def stop(self):
        self.mouse.stop()
        self.keys.stop()
        with self.lock:
            self._flush_typing()
            return self.events

    # ---- mouse ----------------------------------------------------------
    def _note_window(self):
        """If you moved to a different window (Alt+Tab, taskbar...), record that."""
        window = active_window_title()
        if window and window != self.window:
            if self.window is not None:
                self._flush_typing()
                self.events.append({"kind": "window", "window": window})
            self.window = window
        return window

    def _on_click(self, x, y, button, pressed):
        if not pressed:
            return
        image = close_up(x, y)
        with self.lock:
            window = self._note_window()
            self._flush_typing()
            self.events.append({"kind": "click", "button": button.name, "window": window,
                                "image": image})

    def _on_scroll(self, x, y, dx, dy):
        with self.lock:
            self._flush_typing()
            if self.events and self.events[-1]["kind"] == "scroll":
                self.events[-1]["amount"] += dy  # merge a burst of scrolling
            else:
                self.events.append({"kind": "scroll", "amount": dy})

    # ---- keyboard -------------------------------------------------------
    def _on_press(self, key):
        with self.lock:
            self._note_window()
            if key in MODIFIERS:
                self.held.add(key)
                return
            mods = sorted({MOD_NAMES[m.name.split("_")[0]] for m in self.held
                           if m.name.split("_")[0] in MOD_NAMES})
            char = getattr(key, "char", None)
            name = char.lower() if char else getattr(key, "name", str(key))
            if mods:                             # a shortcut like ctrl+t
                self._flush_typing()
                self.events.append({"kind": "keys", "keys": "+".join(mods + [name])})
            elif char:
                self.typing.append(char)
            elif key == keyboard.Key.space:
                self.typing.append(" ")
            elif key == keyboard.Key.backspace:
                if self.typing:
                    self.typing.pop()
            else:                                # enter, tab, esc, arrows...
                self._flush_typing()
                self.events.append({"kind": "keys", "keys": name})

    def _on_release(self, key):
        with self.lock:
            self.held.discard(key)

    def _flush_typing(self):
        if self.typing:
            self.events.append({"kind": "type", "text": "".join(self.typing)})
            self.typing = []


def active_window_title():
    try:
        import pygetwindow
        return pygetwindow.getActiveWindowTitle() or ""
    except Exception:
        return ""


def close_up(x, y):
    """JPEG of the screen around (x, y) with a red cross on the exact spot."""
    with (getattr(mss, "MSS", None) or mss.mss)() as sct:
        mon = sct.monitors[0]                    # all monitors together
        left = max(mon["left"], min(x - CROP_W // 2, mon["left"] + mon["width"] - CROP_W))
        top = max(mon["top"], min(y - CROP_H // 2, mon["top"] + mon["height"] - CROP_H))
        shot = sct.grab({"left": left, "top": top, "width": CROP_W, "height": CROP_H})
    img = Image.frombytes("RGB", shot.size, shot.rgb)
    cx, cy = x - left, y - top
    d = ImageDraw.Draw(img)
    d.line((cx - 18, cy, cx + 18, cy), fill="red", width=3)
    d.line((cx, cy - 18, cx, cy + 18), fill="red", width=3)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def summarize(events, goal, narration, model, num_ctx=8192):
    """Ask the vision model to turn the recording into a reusable recipe.
    Returns {"task": ..., "how": ...}."""
    import ollama

    lines, images = [], []
    for n, e in enumerate(events, 1):
        if e["kind"] == "click":
            if len(images) < MAX_IMAGES:
                images.append(e["image"])
                lines.append(f"{n}. {e['button']}-click in the window '{e['window']}' "
                             f"(close-up image #{len(images)}, red cross = where they clicked)")
            else:
                lines.append(f"{n}. {e['button']}-click in the window '{e['window']}'")
        elif e["kind"] == "type":
            lines.append(f"{n}. typed: {e['text']!r}")
        elif e["kind"] == "keys":
            lines.append(f"{n}. pressed {e['keys']}")
        elif e["kind"] == "scroll":
            lines.append(f"{n}. scrolled {'down' if e['amount'] < 0 else 'up'}")
        elif e["kind"] == "window":
            lines.append(f"{n}. switched to the window '{e['window']}'")

    prompt = (
        "The user just SHOWED you how to do a task on their Windows PC, so that you can do "
        "it yourself next time.\n"
        f"What they wanted done: {goal or '(not said - work it out from the steps)'}\n"
        f"What they said while showing you: {narration or '(nothing)'}\n"
        "What they did, in order:\n" + "\n".join(lines) + "\n\n"
        "The images are close-ups around each click, in order.\n"
        'Reply with JSON: {"task": "...", "how": "..."}\n'
        "task: a short name for the task, starting with a verb, e.g. \"play my gaming "
        "playlist on Spotify\".\n"
        "how: the steps as short instructions you can follow next time, in one paragraph. "
        "Name the app/window, describe each thing to click by what it says or looks like "
        "(never by position or coordinates), and include anything typed. Skip accidental "
        "or pointless steps."
    )
    schema = {"type": "object", "required": ["task", "how"],
              "properties": {"task": {"type": "string"}, "how": {"type": "string"}}}
    response = ollama.chat(model=model, format=schema, keep_alive="30m",
                           options={"temperature": 0.2, "num_predict": 600, "num_ctx": num_ctx},
                           messages=[{"role": "user", "content": prompt, "images": images}])
    return json.loads(response["message"]["content"])
