"""
Exact click targets from Windows UI Automation (the accessibility system that
screen readers use).

Instead of guessing pixel positions from a picture, we ask Windows for the
active window's buttons, list items, links, text boxes... each with its exact
name and position. Sienna sees them as a numbered list ("#7 ListItem 'Homesick'")
and can click one by number. The idea comes from Microsoft UFO and freefall.

Some apps hide their controls: games, and Electron/Chromium apps (VS Code,
Discord, Spotify) until they notice an accessibility tool asking. We ask twice
for those, and when there's still nothing useful, Sienna falls back to vision.
"""

import ctypes
import difflib
import re
import time

import uiautomation as auto

CLICKABLE = {"ButtonControl", "ListItemControl", "HyperlinkControl", "EditControl",
             "MenuItemControl", "TabItemControl", "CheckBoxControl", "RadioButtonControl",
             "ComboBoxControl", "DataItemControl", "TreeItemControl", "SplitButtonControl",
             "DocumentControl"}
MAX_CONTROLS = 50           # how many go into the model's prompt (more = more confusion)
TIME_BUDGET = 1.2           # seconds we're willing to spend reading the tree
CHROMIUM_CLASS = "Chrome_WidgetWin_1"   # Electron / Chromium windows


def foreground_controls(monitor):
    """Named, visible, clickable controls of the window you're using.
    Returns a list of dicts: id, type, name, rect (l, t, r, b), center (x, y)."""
    hwnd = ctypes.windll.user32.GetForegroundWindow()
    if not hwnd:
        return []
    window = auto.ControlFromHandle(hwnd)
    if window is None:
        return []
    found = _walk(window, monitor)
    if len(found) < 8 and window.ClassName == CHROMIUM_CLASS:
        time.sleep(0.3)                        # Chromium turns its tree on when first asked
        found = _walk(window, monitor)
    # Top-to-bottom, left-to-right, so the list reads like the screen. ALL controls
    # are kept for matching names; only the first MAX_CONTROLS are shown to the model.
    found.sort(key=lambda c: (c["rect"][1] // 20, c["rect"][0]))
    for i, c in enumerate(found, 1):
        c["id"] = i
    return found


def _walk(window, monitor):
    left, top = monitor["left"], monitor["top"]
    right, bottom = left + monitor["width"], top + monitor["height"]
    start = time.perf_counter()
    found, seen = [], set()
    for control, _depth in auto.WalkControl(window, maxDepth=40):
        if time.perf_counter() - start > TIME_BUDGET:
            break
        try:
            kind = control.ControlTypeName
            if kind not in CLICKABLE:
                continue
            name = (control.Name or "").strip()
            if kind == "DocumentControl" or not name:
                continue
            r = control.BoundingRectangle
            if r.width() < 4 or r.height() < 4:
                continue
            if r.right <= left or r.left >= right or r.bottom <= top or r.top >= bottom:
                continue                       # off this screen
            key = (name, r.left, r.top)
            if key in seen:
                continue
            seen.add(key)
            found.append({"type": kind[:-7], "name": name[:80],
                          "rect": (r.left, r.top, r.right, r.bottom),
                          "center": (r.xcenter(), r.ycenter())})
        except Exception:
            continue                            # controls can vanish while we look
    return found


def as_prompt(controls):
    """The list as the model sees it (the first MAX_CONTROLS; the rest are still
    used when matching a description by name)."""
    shown = controls[:MAX_CONTROLS]
    more = f"; ...and {len(controls) - len(shown)} more" if len(controls) > len(shown) else ""
    return "; ".join(f"#{c['id']} {c['type']} '{c['name']}'" for c in shown) + more


def by_id(controls, control_id):
    for c in controls:
        if c["id"] == control_id:
            return c
    return None


def name_score(description, name):
    """How well does a control's name match what the model described? 0..1.
    Text in quotes ("the 'Homesick' song") counts most."""
    d, n = description.lower(), name.lower()
    quoted = re.findall(r"['\"‘’“”]([^'\"‘’“”]{2,})['\"‘’“”]", description)
    if quoted:
        best = max(difflib.SequenceMatcher(None, q.lower(), n).ratio() for q in quoted)
        if any(q.lower() in n for q in quoted):
            best = max(best, 0.9)
        return best
    words = [w for w in re.findall(r"[a-z0-9']+", d)
             if w not in {"the", "a", "an", "button", "on", "in", "of", "to", "icon", "link",
                          "click", "at", "top", "bottom", "left", "right", "that", "this"}]
    if not words:
        return 0.0
    return sum(1 for w in words if w in n) / len(words)


def best_by_name(description, controls):
    """(best control, its score, runner-up score)."""
    scored = sorted(((name_score(description, c["name"]), c) for c in controls),
                    key=lambda s: -s[0])
    if not scored:
        return None, 0.0, 0.0
    runner_up = scored[1][0] if len(scored) > 1 else 0.0
    return scored[0][1], scored[0][0], runner_up


RISKY_WORDS = ("close", "delete", "remove", "uninstall", "sign out", "log out", "logout",
               "end task", "discard", "don't save", "dont save", "quit", "exit", "shut down",
               "restart", "format", "erase", "unsubscribe", "leave")


def is_risky(text):
    """Does this name/description involve closing, deleting, signing out...?"""
    t = (text or "").lower()
    return any(w in t for w in RISKY_WORDS)


def containing(controls, x, y):
    """The smallest control whose box contains the point (x, y), if any."""
    inside = [c for c in controls
              if c["rect"][0] <= x <= c["rect"][2] and c["rect"][1] <= y <= c["rect"][3]]
    if not inside:
        return None
    return min(inside, key=lambda c: (c["rect"][2] - c["rect"][0]) * (c["rect"][3] - c["rect"][1]))
