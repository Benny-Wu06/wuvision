"""
On-screen overlay for Sienna.

Shows a small status panel at the top of your screen (what she heard, what
she's doing, what she said) and flashes a ring where she's about to click.

The overlay is:
  - always on top, but CLICK-THROUGH: your mouse clicks go to the app below
  - HIDDEN FROM SCREENSHOTS: Sienna never sees it, so it can't confuse her

It uses tkinter (built into Python) running in its own background thread.
Other code talks to it through thread-safe methods like ui.status(...).
"""

import ctypes
import math
import queue
import threading
import time
import tkinter as tk

KEY = "#010203"        # this exact color is drawn as fully transparent
PANEL_W = 600          # panel width in pixels
PANEL_BG = "#16181d"
TEXT = "#e8eaed"
DIM = "#9aa0a6"
STATE_COLORS = {
    "idle": "#7d838c",
    "listening": "#ff5a5f",
    "transcribing": "#f5a623",
    "thinking": "#5b8cff",
    "acting": "#2ecc71",
    "error": "#ff5a5f",
}
SPEAK_COLOR = "#b388ff"
RING_COLOR = "#2ecc71"
FONT = "Segoe UI"


class Overlay:
    def __init__(self, hide_from_capture=True, on_mute_click=None):
        self.hide_from_capture = hide_from_capture
        self.on_mute_click = on_mute_click   # called when you click the mute button
        self.muted = False
        self.q = queue.Queue()
        self.state, self.text = "idle", "Starting..."
        self.you_text = ""
        self.sienna_text = ""
        self.speaking = False
        self.hearing = False
        self.rings = []                      # [(x, y, start_time)]
        self.ok = False
        started = threading.Event()
        self.thread = threading.Thread(target=self._run, args=(started,), daemon=True)
        self.thread.start()
        started.wait(5)

    # ---- thread-safe API (call these from anywhere) ----------------------
    def status(self, state, text):
        self.q.put(("status", state, text))

    def you(self, text):
        self.q.put(("you", text))

    def sienna(self, text):
        self.q.put(("sienna", text))

    def set_speaking(self, on):
        self.q.put(("speaking", on))

    def set_hearing(self, on):
        """Red mic indicator: you're talking right now."""
        self.q.put(("hearing", on))

    def set_muted(self, on):
        """Update the mute button's label."""
        self.q.put(("muted", on))

    def target(self, x, y):
        """Flash a ring at screen pixel (x, y)."""
        self.q.put(("target", x, y))

    def close(self):
        self.q.put(("close",))
        self.thread.join(2)                  # let Tk shut down in its own thread

    # ---- everything below runs in the overlay's own thread ---------------
    def _run(self, started):
        user32 = ctypes.windll.user32
        try:
            # Use real pixels (same as the screenshots and pyautogui).
            try:
                ctypes.windll.shcore.SetProcessDpiAwareness(2)
            except Exception:
                pass
            previous_window = user32.GetForegroundWindow()

            import mss
            grabber = getattr(mss, "MSS", None) or mss.mss
            with grabber() as sct:
                self.monitor = dict(sct.monitors[1])      # primary monitor
            m = self.monitor

            self.root = tk.Tk()
            self.root.overrideredirect(True)              # no title bar / border
            self.root.geometry(f"{m['width']}x{m['height']}+{m['left']}+{m['top']}")
            self.root.configure(bg=KEY)
            self.root.attributes("-transparentcolor", KEY)
            self.root.attributes("-topmost", True)
            self.canvas = tk.Canvas(self.root, bg=KEY, highlightthickness=0,
                                    width=m["width"], height=m["height"])
            self.canvas.pack(fill="both", expand=True)
            self.root.update()
            self._make_click_through()
            self._make_mute_button()

            # Creating a window can steal keyboard focus; give it back.
            if previous_window:
                user32.SetForegroundWindow(previous_window)
            self.ok = True
        except Exception as e:
            print(f"[ui] Overlay unavailable ({e.__class__.__name__}: {e})")
            started.set()
            return

        started.set()
        self._last_topmost = 0.0
        self._tick()
        self.root.mainloop()
        # Tk objects must be cleaned up in the thread that made them.
        self.canvas = self.root = None
        import gc
        gc.collect()

    def _make_click_through(self):
        user32 = ctypes.windll.user32
        GWL_EXSTYLE = -20
        WS_EX_LAYERED = 0x00080000
        WS_EX_TRANSPARENT = 0x00000020      # mouse clicks pass through
        WS_EX_TOOLWINDOW = 0x00000080       # no taskbar button / alt-tab entry
        WS_EX_NOACTIVATE = 0x08000000       # never takes keyboard focus
        inner = self.root.winfo_id()
        self.hwnd = user32.GetParent(inner) or inner
        style = user32.GetWindowLongW(self.hwnd, GWL_EXSTYLE)
        user32.SetWindowLongW(self.hwnd, GWL_EXSTYLE, style | WS_EX_LAYERED |
                              WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE)
        if self.hide_from_capture:
            WDA_EXCLUDEFROMCAPTURE = 0x11   # Windows 10 (2004) and newer
            user32.SetWindowDisplayAffinity(self.hwnd, WDA_EXCLUDEFROMCAPTURE)

    def _make_mute_button(self):
        """A small clickable button to the right of the panel. Unlike the rest of the
        overlay it DOES take clicks, but it never steals keyboard focus."""
        m = self.monitor
        x = m["left"] + (m["width"] + PANEL_W) // 2 + 10
        self.button_win = tk.Toplevel(self.root)
        self.button_win.overrideredirect(True)
        self.button_win.attributes("-topmost", True)
        self.button_win.geometry(f"+{x}+{m['top'] + 16}")
        self.button = tk.Label(self.button_win, text="", bg=PANEL_BG, fg=TEXT, cursor="hand2",
                               font=(FONT, 10, "bold"), padx=12, pady=8)
        self.button.pack()
        self.button.bind("<Button-1>", lambda e: self.on_mute_click and self.on_mute_click())
        self._update_button()
        self.button_win.update()

        user32 = ctypes.windll.user32
        inner = self.button_win.winfo_id()
        hwnd = user32.GetParent(inner) or inner
        style = user32.GetWindowLongW(hwnd, -20)                 # GWL_EXSTYLE
        user32.SetWindowLongW(hwnd, -20, style | 0x00000080 | 0x08000000)  # TOOLWINDOW | NOACTIVATE
        if self.hide_from_capture:
            user32.SetWindowDisplayAffinity(hwnd, 0x11)          # hidden from screenshots
        self.button_hwnd = hwnd

    def _update_button(self):
        if self.muted:
            self.button.config(text="\U0001F507  Unmute", fg="#ff8a8a")
        else:
            self.button.config(text="\U0001F50A  Mute", fg=TEXT)

    def _keep_on_top(self):
        HWND_TOPMOST = -1
        SWP_NOSIZE, SWP_NOMOVE, SWP_NOACTIVATE = 0x1, 0x2, 0x10
        for hwnd in (self.hwnd, getattr(self, "button_hwnd", None)):
            if hwnd:
                ctypes.windll.user32.SetWindowPos(hwnd, HWND_TOPMOST, 0, 0, 0, 0,
                                                  SWP_NOSIZE | SWP_NOMOVE | SWP_NOACTIVATE)

    def _tick(self):
        """Runs ~20 times a second: apply queued updates, then redraw."""
        while True:
            try:
                msg = self.q.get_nowait()
            except queue.Empty:
                break
            kind = msg[0]
            if kind == "status":
                self.state, self.text = msg[1], msg[2]
            elif kind == "you":
                self.you_text, self.sienna_text = msg[1], ""
            elif kind == "sienna":
                self.sienna_text = msg[1]
            elif kind == "speaking":
                self.speaking = msg[1]
            elif kind == "hearing":
                self.hearing = msg[1]
            elif kind == "muted":
                self.muted = msg[1]
                self._update_button()
            elif kind == "target":
                self.rings.append((msg[1] - self.monitor["left"],
                                   msg[2] - self.monitor["top"], time.time()))
            elif kind == "close":
                self.root.destroy()
                return

        now = time.time()
        if now - self._last_topmost > 2:          # other windows can push us down
            self._keep_on_top()
            self._last_topmost = now
        self._draw(now)
        self.root.after(50, self._tick)

    def _draw(self, now):
        c = self.canvas
        c.delete("all")
        pad = 18
        x0 = (self.monitor["width"] - PANEL_W) // 2
        y0 = 16
        inner_w = PANEL_W - 2 * pad
        color = STATE_COLORS.get(self.state, STATE_COLORS["idle"])

        # Status line: pulsing dot + what she's doing.
        busy = self.state in ("listening", "transcribing", "thinking", "acting")
        r = 6 + (2 * math.sin(now * 7) if busy else 0)
        cy = y0 + pad + 10
        c.create_oval(x0 + pad + 8 - r, cy - r, x0 + pad + 8 + r, cy + r,
                      fill=color, outline="")
        c.create_text(x0 + pad + 26, cy, text=self.text, anchor="w", fill=TEXT,
                      font=(FONT, 13, "bold"), width=inner_w - 150)

        # Hearing indicator: pulsing red dot + label, shown even while she's busy.
        if self.hearing:
            hx = x0 + PANEL_W - pad - 110
            hr = 5 + 2 * abs(math.sin(now * 8))
            c.create_oval(hx - hr, cy - hr, hx + hr, cy + hr, fill=STATE_COLORS["listening"],
                          outline="")
            c.create_text(hx + 10, cy, text="hearing", anchor="w", fill=DIM, font=(FONT, 10))

        # Speaking indicator: little bouncing bars on the right.
        if self.speaking:
            bx = x0 + PANEL_W - pad - 40
            for i in range(4):
                h = 5 + 9 * abs(math.sin(now * 9 + i * 1.3))
                c.create_rectangle(bx + i * 9, cy - h, bx + i * 9 + 5, cy + h,
                                   fill=SPEAK_COLOR, outline="")

        # Conversation lines.
        y = cy + 22
        for label, value, col in (("You", self.you_text, DIM), ("Sienna", self.sienna_text, TEXT)):
            if not value:
                continue
            item = c.create_text(x0 + pad, y, anchor="nw", fill=col, font=(FONT, 11),
                                 width=inner_w, text=f"{label}:  {value}")
            y = c.bbox(item)[3] + 6

        # Panel background, drawn last and pushed behind the text.
        bg = self._rounded_rect(x0, y0, x0 + PANEL_W, y + pad - 6, 16, fill=PANEL_BG)
        c.tag_lower(bg)
        c.create_line(x0 + 16, y0 + 1, x0 + PANEL_W - 16, y0 + 1, fill=color, width=2)

        # Click target rings: shrink onto the spot, then fade out.
        alive = []
        for (x, y_, t0) in self.rings:
            age = now - t0
            if age > 1.6:
                continue
            alive.append((x, y_, t0))
            rad = max(14, 46 - age * 60)
            c.create_oval(x - rad, y_ - rad, x + rad, y_ + rad, outline=RING_COLOR, width=4)
            c.create_oval(x - 4, y_ - 4, x + 4, y_ + 4, fill=RING_COLOR, outline="")
        self.rings = alive

    def _rounded_rect(self, x1, y1, x2, y2, r, **kw):
        pts = [x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r, x2, y2 - r, x2, y2,
               x2 - r, y2, x1 + r, y2, x1, y2, x1, y2 - r, x1, y1 + r, x1, y1]
        return self.canvas.create_polygon(pts, smooth=True, **kw)


class NoOverlay:
    """Stand-in with the same methods that does nothing (overlay turned off)."""
    ok = False
    def status(self, *a): pass
    def you(self, *a): pass
    def sienna(self, *a): pass
    def set_speaking(self, *a): pass
    def set_hearing(self, *a): pass
    def set_muted(self, *a): pass
    def target(self, *a): pass
    def close(self): pass


def start(enabled=True, hide_from_capture=True, on_mute_click=None):
    if not enabled:
        return NoOverlay()
    ui = Overlay(hide_from_capture, on_mute_click)
    return ui if ui.ok else NoOverlay()
