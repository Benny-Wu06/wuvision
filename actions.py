"""
Computer control for Sienna: the actions the vision model is allowed to take.

The model replies with JSON like:
    {"say": "Opening Firefox.",
     "actions": [{"type": "open_app", "text": "firefox"}],
     "done": false}

Each action is printed, then carried out with pyautogui.

Clicks work in two steps: the model DESCRIBES what to click ("the like button
under the video"), then a separate, focused "where is it?" call (locate() in
sienna.py) finds the exact spot on a sharper screenshot. Vision models aim much
better when pointing is their only job.

SAFETY: pyautogui's failsafe is on. Slam your mouse into any corner of the
screen and the current task stops immediately.
"""

import collections
import re
import time
import webbrowser

import pyautogui

pyautogui.FAILSAFE = True      # mouse in a screen corner = emergency stop
pyautogui.PAUSE = 0.15         # short pause after every pyautogui call

# Text Sienna typed recently. If she typed into her own terminal by mistake,
# sienna.py uses this to recognise it and not treat it as your request.
RECENTLY_TYPED = collections.deque(maxlen=10)

# The action types the model may use, and the rules it gets told about them.
ACTION_HELP = """\
  {"type": "switch_to", "text": "Spotify"}           bring an ALREADY OPEN window to the front; text = part
                                                     of its title from the "Open windows" list
  {"type": "open_app", "text": "firefox"}            start an app that is NOT open yet (via the Start menu)
  {"type": "open_url", "text": "https://youtube.com"} open a website in a NEW browser tab
  {"type": "click", "id": 7, "text": "the 'Search' box"} left-click something you can see. If it's in the
                                                     controls list, give its number as "id". ALWAYS
                                                     also describe it in text, quoting its name
  {"type": "double_click", "id": 7, "text": "..."}   double-click something you can see
  {"type": "right_click", "id": 7, "text": "..."}    right-click something you can see
  {"type": "type", "text": "hello world"}            type text into whatever is focused
  {"type": "keys", "text": "ctrl+t"}                 press a key or shortcut: enter, esc, tab, space,
                                                     ctrl+l, alt+tab, win, f11, playpause, volumeup...
  {"type": "scroll", "amount": -5}                   scroll the mouse wheel; negative = down, positive = up
  {"type": "mute_voice"}                             stop speaking out loud (the user doesn't want to
                                                     hear YOU). Not for muting apps or the PC.
  {"type": "unmute_voice"}                           speak out loud again"""

# JSON schema that Ollama forces the model's reply to follow ("structured output").
REPLY_SCHEMA = {
    "type": "object",
    "properties": {
        "say": {"type": "string"},
        "actions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "type": {"type": "string", "enum": [
                        "switch_to", "open_app", "open_url", "click", "double_click",
                        "right_click", "type", "keys", "scroll", "mute_voice",
                        "unmute_voice"]},
                    "text": {"type": "string"},
                    "id": {"type": "integer"},
                    "amount": {"type": "integer"},
                },
                # "text" is required so a click always SAYS what it's clicking
                # (a bare number is too easy to get wrong).
                "required": ["type", "text"],
            },
        },
        "done": {"type": "boolean"},
    },
    "required": ["say", "actions", "done"],
}


class NotFound(Exception):
    """The locate step couldn't find the thing the model wanted to click."""


def to_screen(point, monitor):
    """Convert a 0-1000 point (Qwen's coordinate scale, where (0,0) is the
    top-left and (1000,1000) the bottom-right) into real screen pixels."""
    x = monitor["left"] + round(point[0] / 1000 * monitor["width"])
    y = monitor["top"] + round(point[1] / 1000 * monitor["height"])
    return x, y


def describe(action):
    """A short human-readable line for the terminal, e.g. "click #7 'the like button'"."""
    kind = action.get("type", "?")
    if kind == "scroll":
        return f"scroll {action.get('amount', 0)}"
    number = f"#{action['id']} " if action.get("id") and "click" in kind else ""
    return f"{kind} {number}'{action.get('text', '')}'"


# ---------------------------------------------------------------------------
# Open windows: so Sienna can switch to apps instead of opening them again
# ---------------------------------------------------------------------------
# Background/system windows that aren't real apps (the overlay's window is "tk").
IGNORED_WINDOWS = {"tk", "program manager", "windows input experience", "overwolf",
                   "overwolf quick launcher", "rzmonitorforegroundwindow",
                   "microsoft text input application", "nvidia geforce overlay"}


def program_name(window):
    """'Spotify', 'firefox', 'Code'... from the window's process. Titles change (Spotify's
    title is the song that's playing), but the program name doesn't."""
    import ctypes
    import os
    try:
        pid = ctypes.c_ulong()
        ctypes.windll.user32.GetWindowThreadProcessId(window._hWnd, ctypes.byref(pid))
        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid.value)  # query-only
        if not handle:
            return ""
        buf, size = ctypes.create_unicode_buffer(260), ctypes.c_ulong(260)
        ok = ctypes.windll.kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size))
        ctypes.windll.kernel32.CloseHandle(handle)
        return os.path.splitext(os.path.basename(buf.value))[0] if ok else ""
    except Exception:
        return ""


def open_windows():
    """All real, visible app windows (including minimized ones)."""
    import pygetwindow
    seen, result = set(), []
    for w in pygetwindow.getAllWindows():
        title = w.title.strip()
        if not title or title.lower() in IGNORED_WINDOWS or title in seen:
            continue
        seen.add(title)
        result.append(w)
    return result


def window_list_text():
    """'Open windows' summary that's added to every request for the model,
    e.g. "Spotify: wave to earth - dried flower; Firefox: YouTube (minimized)"."""
    names = []
    for w in open_windows():
        program = program_name(w)
        label = f"{program}: {w.title.strip()}" if program else w.title.strip()
        names.append(label + (" (minimized)" if w.isMinimized else ""))
    return "; ".join(names[:15]) or "none"


def find_window(name):
    """First open window whose program name or title contains `name` (any case).
    Copes with the model copying labels from the window list, like
    "Spotify: wave to earth - dried flower" or "Friends - Discord (minimized)"."""
    name = re.sub(r"\s*\(minimized\)\s*$", "", name.lower().strip())
    if not name:
        return None
    windows = open_windows()
    for w in windows:                            # program name first: "spotify", "discord"
        program = program_name(w).lower()
        if program and (program == name or program in name.split(":")[0]):
            return w
    for w in windows:                            # then the title
        if name.split(": ", 1)[-1] in w.title.lower() or name in w.title.lower():
            return w
    return None


def focus_window(w):
    """Bring a window to the front (restoring it if minimized)."""
    if w.isMinimized:
        w.restore()
    # Windows only lets the app you're using hand focus to another window.
    # A quick Alt press counts as "you", so the switch is allowed.
    pyautogui.press("alt")
    try:
        w.activate()
    except Exception:
        pass                                     # pygetwindow sometimes reports a harmless error


VERBS = {"switch_to": "Switching to", "open_app": "Opening", "open_url": "Opening",
         "click": "Clicking",
         "double_click": "Double-clicking", "right_click": "Right-clicking",
         "type": "Typing", "keys": "Pressing"}


def friendly(action):
    """Short status for the overlay, e.g. 'Clicking: the like button'."""
    kind = action.get("type", "?")
    if kind == "scroll":
        return "Scrolling " + ("down" if int(action.get("amount", -5)) < 0 else "up")
    return f"{VERBS.get(kind, kind)}: {action.get('text', '')}"


def run_action(action, monitor, locate, on_target=None):
    """Carry out one action. For clicks, `locate(action)` returns the exact screen
    pixel (x, y) to click, or None (see resolve_click in sienna.py). `on_target(x, y)`
    (optional) is told where a click is about to land, so the overlay can show it.
    Returns how long to wait afterwards so the screen can change before the next
    screenshot."""
    kind = action.get("type")
    text = action.get("text", "")

    if kind == "switch_to":
        w = find_window(text)
        if w is None:
            raise NotFound(f"an open window called '{text}'")
        focus_window(w)
        return 1.0

    if kind == "open_app":
        # Already open? Switch to it instead of starting a second copy.
        w = find_window(text)
        if w is not None:
            print(f"    ('{text}' is already open - switching to it)")
            focus_window(w)
            return 1.0
        # Same as you doing it by hand: Windows key, type the name, Enter.
        pyautogui.press("win")
        time.sleep(0.6)
        pyautogui.write(text, interval=0.02)
        time.sleep(0.8)
        pyautogui.press("enter")
        return 2.5                                   # apps take a moment to open

    if kind == "open_url":
        # App links like spotify:search:... are passed straight to Windows.
        if not re.match(r"^[a-z][a-z0-9+.-]*:", text, re.IGNORECASE):
            text = "https://" + text
        elif not text.lower().startswith(("http://", "https://")):
            text = text.replace(" ", "%20")       # spotify:search:wave%20to%20earth
        webbrowser.open(text)
        return 2.5

    if kind in ("click", "double_click", "right_click"):
        point = locate(action)
        if point is None:
            raise NotFound(text)
        x, y = point
        print(f"    -> screen pixel ({x}, {y})")
        if on_target:
            on_target(x, y)
        pyautogui.moveTo(x, y, duration=0.25)        # visible movement, so you can follow along
        if kind == "click":
            pyautogui.click()
        elif kind == "double_click":
            pyautogui.doubleClick()
        else:
            pyautogui.rightClick()
        return 1.0

    if kind == "type":
        RECENTLY_TYPED.append(text.strip())
        pyautogui.write(text, interval=0.01)
        return 0.5

    if kind == "keys":
        keys = [k.strip().lower() for k in text.split("+") if k.strip()]
        keys = ["win" if k in ("windows", "super", "cmd") else k for k in keys]
        pyautogui.hotkey(*keys)
        return 1.0

    if kind == "scroll":
        # One "click" of the wheel is small, so scale it up a bit.
        pyautogui.scroll(int(action.get("amount", -5)) * 120)
        return 0.7

    print(f"    (unknown action '{kind}', skipped)")
    return 0.0
