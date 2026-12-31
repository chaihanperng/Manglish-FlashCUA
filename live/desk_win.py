"""A Windows screen for the live server: pictures of the desktop (mss), and its keyboard and mouse (Win32
SendInput, through ctypes). The Windows twin of desk.py — the same Desk/Hands API, so panel.py and cli.py
import either one. No X, no xdotool: only the Win32 API and mss.

DPI: the process is made per-monitor DPI aware at import, so mss pictures, GetCursorPos and SendInput all
speak the same physical pixels (without this, Windows scales them and the pointer lands off target).

Scope: the primary monitor. A second monitor to the left/above the primary, or the cursor living on it,
is not tracked here — point() and the absolute mouse map to the primary monitor's rectangle."""
import ctypes as C
import os
import queue
import threading
import time

import numpy as np
from PIL import Image

from ril import MODIFIERS, character

# ---- Win32, loaded once. None off Windows, so the module still imports for inspection; it only runs on Windows.
try:
    user32 = C.windll.user32
    shcore = C.windll.shcore
except AttributeError:
    user32 = shcore = None


def _dpi_aware():
    """Make this process per-monitor DPI aware, so pixels are physical everywhere. Best effort."""
    try:
        C.windll.user32.SetProcessDpiAwarenessContext(C.c_void_p(-4))          # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2
    except Exception:
        try:
            shcore.SetProcessDpiAwareness(2)                                    # PROCESS_PER_MONITOR_DPI_AWARE
        except Exception:
            try:
                user32.SetProcessDPIAware()
            except Exception:
                pass


DPI_AWARE = False


def _ensure_dpi():
    global DPI_AWARE
    if not DPI_AWARE:
        _dpi_aware()
        DPI_AWARE = True


# ---- SendInput structures (x64). Exact Win32 widths (LLP64): WORD=2, DWORD/LONG=4, ULONG_PTR=8. Explicit
# so the layout never depends on the host's C long size — identical on every platform (verifiable on Linux).
WORD, DWORD, LONG, ULONG_PTR = C.c_ushort, C.c_uint32, C.c_int32, C.c_uint64


class KEYBDINPUT(C.Structure):
    _fields_ = [("wVk", WORD), ("wScan", WORD), ("dwFlags", DWORD), ("time", DWORD), ("dwExtraInfo", ULONG_PTR)]


class MOUSEINPUT(C.Structure):
    _fields_ = [("dx", LONG), ("dy", LONG), ("mouseData", DWORD), ("dwFlags", DWORD), ("time", DWORD), ("dwExtraInfo", ULONG_PTR)]


class _INPUTUNION(C.Union):
    _fields_ = [("ki", KEYBDINPUT), ("mi", MOUSEINPUT)]


class INPUT(C.Structure):
    _anonymous_ = ("u",)
    _fields_ = [("type", DWORD), ("u", _INPUTUNION)]


INPUT_SIZE = C.sizeof(INPUT)
if user32 is not None:
    SendInput = user32.SendInput
    SendInput.restype = C.c_uint
    SendInput.argtypes = [C.c_uint, C.POINTER(INPUT), C.c_int]
else:
    SendInput = None

# mouse / keyboard event flags
MOVE, LEFTDOWN, LEFTUP, RIGHTDOWN, RIGHTUP = 0x0001, 0x0002, 0x0004, 0x0008, 0x0010
MIDDLEDOWN, MIDDLEUP, WHEEL, ABSOLUTE, VIRTUALDESK = 0x0020, 0x0040, 0x0800, 0x8000, 0x4000
KEYEVENTF_EXTENDEDKEY, KEYEVENTF_KEYUP, KEYEVENTF_UNICODE = 0x0001, 0x0002, 0x0004

# virtual-key codes
VK = {"backspace": 0x08, "tab": 0x09, "return": 0x0D, "shift": 0x10, "control": 0x11, "menu": 0x12, "pause": 0x13,
      "capital": 0x14, "escape": 0x1B, "space": 0x20, "prior": 0x21, "next": 0x22, "end": 0x23, "home": 0x24,
      "left": 0x25, "up": 0x26, "right": 0x27, "down": 0x28, "select": 0x29, "print": 0x2A, "execute": 0x2B,
      "printscreen": 0x2C, "insert": 0x2D, "delete": 0x2E, "help": 0x2F, "lwin": 0x5B, "rwin": 0x5C,
      "numlock": 0x90, "scroll": 0x91, "multiply": 0x6A, "add": 0x6B, "separator": 0x6C, "subtract": 0x6D,
      "decimal": 0x6E, "divide": 0x6F}
for _i in range(1, 25):
    VK[f"f{_i}"] = 0x6F + _i                                                    # F1..F24 = 0x70..0x87
for _i in range(10):
    VK[f"numpad{_i}"] = 0x60 + _i
VK.update({"num_lock": 0x90, "caps_lock": 0x14, "volume_mute": 0xAD, "volume_down": 0xAE, "volume_up": 0xAF,
           "media_next_track": 0xB0, "media_prev_track": 0xB1, "media_stop": 0xB2, "media_play_pause": 0xB3})
EXTENDED = {0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x2D, 0x2E, 0x2C, 0x2A, 0x5B, 0x5C, 0x20,
            0x6A, 0x6B, 0x6D, 0x6E, 0x6F, 0x90, 0x2F, 0xB0, 0xB1, 0xB2, 0xB3, 0xAD, 0xAE, 0xAF}   # need KEYEVENTF_EXTENDEDKEY

# RIL key name -> VK (the desk.py SYMS table, in Windows terms)
NAMED = {"return": 0x0D, "enter": 0x0D, "kp_enter": 0x0D, "tab": 0x09, "space": 0x20, "backspace": 0x08,
         "delete": 0x2E, "forwarddelete": 0x2E, "escape": 0x1B, "esc": 0x1B, "left": 0x25, "right": 0x27,
         "up": 0x26, "down": 0x28, "home": 0x24, "end": 0x23, "page_up": 0x21, "pageup": 0x21,
         "page_down": 0x22, "pagedown": 0x22, "insert": 0x2D, "print": 0x2A, "menu": 0x5D, "apps": 0x5D}
for _i in range(1, 20):
    NAMED[f"f{_i}"] = 0x6F + _i

# US-layout character -> (VK, needs shift). Used for shortcut keys (ctrl+c, alt+f4) where a unicode event
# would not carry the modifier; plain text goes through KEYEVENTF_UNICODE instead and needs no table.
CHAR_VK = {}
for _c in "abcdefghijklmnopqrstuvwxyz":
    CHAR_VK[_c] = (0x41 + ord(_c) - ord("a"), False)
    CHAR_VK[_c.upper()] = (0x41 + ord(_c) - ord("a"), True)
for _d in "0123456789":
    CHAR_VK[_d] = (0x30 + int(_d), False)
CHAR_VK.update({
    "-": (0xBD, False), "_": (0xBD, True), "=": (0xBB, False), "+": (0xBB, True),
    "[": (0xDB, False), "{": (0xDB, True), "]": (0xDD, False), "}": (0xDD, True), "\\": (0xDC, False),
    "|": (0xDC, True), ";": (0xBA, False), ":": (0xBA, True), "'": (0xDE, False), '"': (0xDE, True),
    ",": (0xBC, False), "<": (0xBC, True), ".": (0xBE, False), ">": (0xBE, True), "/": (0xBF, False),
    "?": (0xBF, True), "`": (0xC0, False), "~": (0xC0, True),
    "!": (0x31, True), "@": (0x32, True), "#": (0x33, True), "$": (0x34, True), "%": (0x35, True),
    "^": (0x36, True), "&": (0x37, True), "*": (0x38, True), "(": (0x39, True), ")": (0x30, True),
})


def _send(inputs):
    """One or more INPUT events, in order. Returns how many the system accepted."""
    if SendInput is None:
        raise RuntimeError("desk_win needs Windows (Win32 SendInput)")
    n = len(inputs)
    arr = (INPUT * n)()
    for i, inp in enumerate(inputs):
        arr[i] = inp
    return SendInput(n, arr, INPUT_SIZE)


def _mouse(flags, dx=0, dy=0, data=0):
    i = INPUT()
    i.type = 0                                                                      # INPUT_MOUSE
    i.mi = MOUSEINPUT(dx, dy, data, flags, 0, 0)
    return i


def _key(vk, up=False, unicode_char=None):
    i = INPUT()
    i.type = 1                                                                      # INPUT_KEYBOARD
    if unicode_char is not None:
        i.ki = KEYBDINPUT(0, ord(unicode_char), KEYEVENTF_UNICODE | (KEYEVENTF_KEYUP if up else 0), 0, 0)
    else:
        f = KEYEVENTF_KEYUP if up else 0
        if vk in EXTENDED:
            f |= KEYEVENTF_EXTENDEDKEY
        i.ki = KEYBDINPUT(vk, 0, f, 0, 0)
    return i


class Desk:
    """The primary monitor, squeezed to the size of the pictures sent (multiples of 32)."""

    def __init__(self, display=None, size=(1280, 736)):
        _ensure_dpi()
        import mss
        self.name = display or "windows"
        self.local = threading.local()
        s = self._monitor()
        self.origin = (s["left"], s["top"])
        self.W, self.H = s["width"], s["height"]
        self.size = tuple(size)
        assert self.size[0] % 32 == 0 and self.size[1] % 32 == 0, "the picture's sides must be multiples of 32"

    def _monitor(self):
        """The primary monitor's rectangle in physical pixels: the one holding (0, 0), else the first."""
        with mss.mss() as sct:
            mons = sct.monitors
            for m in mons[1:]:
                if m["left"] <= 0 < m["left"] + m["width"] and m["top"] <= 0 < m["top"] + m["height"]:
                    return {"left": m["left"], "top": m["top"], "width": m["width"], "height": m["height"]}
            m = mons[1] if len(mons) > 1 else mons[0]
            return {"left": m["left"], "top": m["top"], "width": m["width"], "height": m["height"]}

    def grab(self):
        """The screen at its own size, as a PIL image."""
        import mss
        g = getattr(self.local, "mss", None)
        if g is None:
            g = self.local.mss = mss.mss()                                          # (an mss object belongs to the thread that made it)
        left, top = self.origin
        s = g.grab({"left": left, "top": top, "width": self.W, "height": self.H})
        return Image.frombuffer("RGB", s.size, s.bgra, "raw", "BGRX", 0, 1)

    def look(self):
        """-> (the picture to send: (h, w, 3) uint8, when it was taken (time.perf_counter() s))"""
        t = time.perf_counter()
        im = self.grab()
        if im.size != self.size:
            im = im.resize(self.size, Image.BILINEAR)
        return np.asarray(im), t

    def pointer(self):
        """Where the pointer is, in pixels of the primary monitor (desk-local, 0..W-1)."""
        _ensure_dpi()

        class POINT(C.Structure):
            _fields_ = [("x", C.c_int32), ("y", C.c_int32)]

        p = POINT()
        user32.GetCursorPos(C.byref(p))
        ox, oy = self.origin
        return p.x - ox, p.y - oy


class Hands:
    """Carries out RIL steps in order, on a thread of their own, with SendInput. `units`: the largest X
    and Y of the model's coordinates (the server says which). cmd: what the Mac's command key is here
    (ctrl: cmd+c copies, as on a Mac; win: the Windows key)."""

    def __init__(self, desk, cmd="ctrl", typing_ms=10.0):
        _ensure_dpi()
        self.desk = desk
        self.units, self.cmd, self.typing = (999.0, 999.0), cmd, typing_ms / 1e3
        self.q, self.epoch, self.lock = queue.Queue(), 0, threading.Lock()
        self.hold = threading.Event()                                              # set: carried-out steps pause between each other
        self.held_keys, self.held_mods, self.mouse_held = [], [], False
        self.at = desk.pointer()
        threading.Thread(target=self._loop, daemon=True, name="hands").start()

    # ---- the queue (identical to desk.py)
    def run(self, step, done):
        with self.lock:
            e = self.epoch
        self.q.put((e, step, done))

    def drop(self):
        with self.lock:
            self.epoch += 1
        self.q.put((None, None, None))

    def _loop(self):
        while True:
            e, step, done = self.q.get()
            if step is None:
                self._let_go()
                continue
            with self.lock:
                ok = e == self.epoch
            if not ok:
                continue
            while self.hold.is_set():
                time.sleep(0.02)
            try:
                self.perform(step)
            except Exception as ex:
                print(f"hands: {step!r}: {ex!r}", flush=True)
            done(time.perf_counter())

    # ---- Win32 primitives
    def _sync(self):
        pass

    def _gap(self, ms):
        time.sleep(ms / 1e3)

    def _move(self, p):
        # Round to the nearest pixel; normalize the primary-monitor rectangle to 0..65535 for ABSOLUTE.
        x, y = int(round(p[0])), int(round(p[1]))
        self.at = (x, y)
        W, H = max(self.desk.W - 1, 1), max(self.desk.H - 1, 1)
        dx = int(x * 65535 // W)
        dy = int(y * 65535 // H)
        _send([_mouse(MOVE | ABSOLUTE, dx, dy)])

    def _button(self, b, down):
        flags = {1: (LEFTDOWN, LEFTUP), 2: (MIDDLEDOWN, MIDDLEUP), 3: (RIGHTDOWN, RIGHTUP)}.get(b)
        if flags:
            _send([_mouse(flags[0] if down else flags[1])])
        elif b == 4:                                                               # wheel up (X11 button 4)
            if down:
                _send([_mouse(WHEEL, data=120)])
        elif b == 5:                                                               # wheel down (X11 button 5)
            if down:
                _send([_mouse(WHEEL, data=(-120) & 0xFFFFFFFF)])

    def _vk_key(self, vk, down):
        _send([_key(vk, up=not down)])

    def _unicode(self, ch, down=None):
        """One character as UTF-16 code unit(s), layout-independent (any language). down=None: press+release."""
        units = ch.encode("utf-16-le")
        ups = [units[i] | (units[i + 1] << 8) for i in range(0, len(units), 2)]
        if down is None:
            for u in ups:
                _send([_key(0, False, chr(u))])
                _send([_key(0, True, chr(u))])
        else:
            for u in ups:
                _send([_key(0, up=not down, unicode_char=chr(u))])

    def _mod_vk(self, m):
        return {"ctrl": VK["control"], "shift": VK["shift"], "alt": VK["menu"],
                "cmd": VK["control"] if self.cmd == "ctrl" else VK["lwin"]}.get(m)

    def _key_vk(self, k):
        """-> (vk, needs_shift) for a RIL key name or single character; (None, False) if unknown."""
        k2 = k.lower()
        if k2 in NAMED:
            return NAMED[k2], False
        c = character(k)
        if c is not None:
            return CHAR_VK.get(c, (None, False))
        return None, False

    # ---- RIL (mirrors desk.py)
    def point(self, a, i):
        if len(a) < i + 2:
            return None
        try:
            x, y = float(a[i]), float(a[i + 1])
        except ValueError:
            return None
        W, H = self.desk.W, self.desk.H
        return min(max(x, 0), self.units[0]) / self.units[0] * (W - 1), min(max(y, 0), self.units[1]) / self.units[1] * (H - 1)

    def _hold(self, mods, body):
        vks = [v for v in (self._mod_vk(m) for m in mods if m not in self.held_mods) if v]
        for v in vks:
            self._vk_key(v, True)
        if vks:
            self._gap(1)
        try:
            body()
        finally:
            for v in reversed(vks):
                self._vk_key(v, False)

    def _click(self, p, b, n):
        if p:
            self._move(p)
            self._gap(1)
        for k in range(n):
            self._button(b, True)
            self._gap(4)
            self._button(b, False)
            if k < n - 1:
                self._gap(20)

    def _glide(self, p):
        s = self.at
        for k in range(1, 11):
            self._move((s[0] + (p[0] - s[0]) * k / 10, s[1] + (p[1] - s[1]) * k / 10))
            self._gap(4)

    def _tap(self, vk, shift, mods=()):
        def body():
            self._vk_key(vk, True)
            self._gap(4)
            self._vk_key(vk, False)
        self._hold(list(mods) + (["shift"] if shift else []), body)

    def type(self, text):
        """Type text as unicode code units — any language, no layout map needed."""
        for ch in text:
            self._unicode(ch)
            if self.typing:
                self._gap(self.typing * 1e3)

    def _press(self, keys, held):
        mods = [MODIFIERS[k.lower()] for k in keys + held if k.lower() in MODIFIERS]
        plain = [k for k in keys if k.lower() not in MODIFIERS]
        for k in plain:
            vk, shift = self._key_vk(k)
            if vk is not None:
                self._tap(vk, shift, mods)                                        # with modifiers: a real VK, so shortcuts work
            else:
                c = character(k)
                if c is not None:
                    if mods:
                        def body(c=c):
                            self._unicode(c)
                        self._hold(mods, body)
                    else:
                        self._unicode(c)
        if not plain and mods:
            self._hold(mods, lambda: None)

    def _keydown(self, keys):
        for k in keys:
            m = MODIFIERS.get(k.lower())
            if m:
                v = self._mod_vk(m)
                if m not in self.held_mods and v:
                    self._vk_key(v, True)
                    self.held_mods.append(m)
                continue
            vk, shift = self._key_vk(k)
            if vk and vk not in self.held_keys:
                if shift and "shift" not in self.held_mods:
                    self._vk_key(VK["shift"], True)
                self._vk_key(vk, True)
                self.held_keys.append(vk)

    def _keyup(self, keys):
        everything = not keys
        vks = set() if everything else {self._key_vk(k)[0] for k in keys if k.lower() not in MODIFIERS and self._key_vk(k)[0]}
        mods = set() if everything else {MODIFIERS[k.lower()] for k in keys if k.lower() in MODIFIERS}
        for v in reversed(self.held_keys):
            if everything or v in vks:
                self._vk_key(v, False)
        self.held_keys = [v for v in self.held_keys if not (everything or v in vks)]
        for m in reversed(list(self.held_mods)):
            if everything or m in mods:
                self._vk_key(self._mod_vk(m), False)
                self.held_mods.remove(m)

    def _let_go(self):
        self._keyup([])
        if self.mouse_held:
            self._button(1, False)
            self.mouse_held = False

    def perform(self, step):
        if step[0] == "text":
            self.type(step[1])
            return
        if step[0] != "event":
            return
        _, n, a, held = step
        mods = [MODIFIERS[k.lower()] for k in held if k.lower() in MODIFIERS]
        if mods and n != "key":
            self._hold(mods, lambda: self._act(n, a, held))
        else:
            self._act(n, a, held)

    def _act(self, n, a, held):
        p = self.point(a, 0)
        if n == "click":
            self._click(p, 1, 1)
        elif n == "right":
            self._click(p, 3, 1)
        elif n == "middle":
            self._click(p, 2, 1)
        elif n == "double":
            self._click(p, 1, 2)
        elif n == "triple":
            self._click(p, 1, 3)
        elif n == "move" and p:
            self._glide(p) if self.mouse_held else self._move(p)
        elif n == "mousedown":
            if p:
                self._move(p)
                self._gap(1)
            self._button(1, True)
            self.mouse_held = True
        elif n == "mouseup":
            if p:
                self._glide(p)
            self._button(1, False)
            self.mouse_held = False
        elif n == "drag":
            to = self.point(a, 2)
            if p and to:
                self._move(p)
                self._gap(2)
                self._button(1, True)
                self._gap(10)
                self._glide(to)
                self._gap(10)
                self._button(1, False)
        elif n == "scroll":
            try:
                k = int(round(float(a[0])))
            except (ValueError, IndexError):
                return
            q = self.point(a, 1)
            if q:
                self._move(q)
                self._gap(1)
            data = 120 if k > 0 else ((-120) & 0xFFFFFFFF)
            for _ in range(min(abs(k), 10)):
                _send([_mouse(WHEEL, data=data)])
                self._gap(8)
        elif n == "key":
            self._press(a, held)
        elif n == "keydown":
            self._keydown(a)
        elif n == "keyup":
            self._keyup(a)
        elif n in ("done", "fail"):
            self._let_go()
        # noop, pause, answer, and the drawings for a user (point, note, mark, arrow, clear): nothing for the hands