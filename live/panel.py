#!/usr/bin/env python3
"""Floating text-input panel for FlashCUA on Linux/X11.

A small always-on-top pill: type a task, press Return.  The agent's screenshots
do not include the pill (its area is patched with the desktop beneath it), and
clicks aimed at that area are passed through to the window below.

Run:  DISPLAY=:0 .venv/bin/python live/panel.py
"""
import json
import os
import queue
import re
import socket
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import font as tkfont
import traceback
import webbrowser
from pathlib import Path
from tkinter import ttk
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT / "ril")]

import cli  # noqa: E402
import listen  # noqa: E402
import voice  # noqa: E402
import wire  # noqa: E402
if os.name == "nt":
    from desk_win import Desk, Hands  # noqa: E402
else:
    from desk import Desk, Hands  # noqa: E402
from PIL import Image  # noqa: E402

# The answer as it is written: a run's last act streams its done!/answer!/fail! text a sentence at
# a time, and the voice speaks each completed sentence the moment it lands, instead of waiting for
# the whole act to finish (voice.py's {"more"} lane carries them; to_speech's budget decides what).
EVENT_OPEN = re.compile(r'«(?:done|answer|fail)!"')                              # where the answer's prose starts inside the act text
SPOKEN_AT = re.compile(r"(?:\\n|\s)*SPOKEN\s*[:：].*$", re.I | re.S)               # a legacy SPOKEN tag/line: never shown or spoken (voice reads only the first sentence)
ANSWER_SPLIT = re.compile(r"(?<=[。！？!?…])\s*|(?<=\.)\s+")                     # voice.sentences' splitter: the same pieces, in the same order
TAIL_PARTIAL = re.compile(r"\\u[0-9a-fA-F]{0,3}$|\\$")                           # an escape the stream has not finished yet: not prose, hold it back

def _ril_unescape(s):
    """ril.Reader._in_string's rules applied to the answer's raw text (\\n \\t \\r, \\uXXXX, \\X -> X),
    so the streamed sentences are the characters the reader decodes, not the wire escapes."""
    out, i, n = [], 0, len(s)
    while i < n:
        c = s[i]
        if c == "\\" and i + 1 < n:
            d = s[i + 1]
            if d in "ntr":
                out.append({"n": "\n", "t": "\t", "r": "\r"}[d]); i += 2; continue
            if d == "u" and i + 6 <= n:
                try:
                    out.append(chr(int(s[i + 2:i + 6], 16))); i += 6; continue
                except ValueError:
                    pass
            out.append(d); i += 2; continue                                      # \X -> X, the reader's rule for any other escape
        out.append(c); i += 1
    return "".join(out)

def answer_prose(text):
    """The answer's prose so far inside a run's act text, while it streams: everything after the
    last done!/answer!/fail! opening, minus the closers and any SPOKEN line.  None until the event
    starts.  Decoded and stable: a re-read of a longer text always extends what an earlier read
    said, which is what lets the tap track a consumed prefix."""
    start = None
    for m in EVENT_OPEN.finditer(text):
        start = m.end()
    if start is None:
        return None
    prose = text[start:].rstrip()
    prose = SPOKEN_AT.sub("", prose).rstrip()                                      # (cut before the closer check: a legacy SPOKEN tail removes the closers too)
    if prose.endswith("»"):                                                       # the event closed: both closers are structure, not prose
        prose = prose[:-1].rstrip()
        if prose.endswith('"'):
            prose = prose[:-1].rstrip()
    m = TAIL_PARTIAL.search(prose)                                                # …an unfinished \uXXXX at the tail would decode differently next tick
    if m:
        prose = prose[:m.start()]
    return _ril_unescape(prose)

def stream_pieces(pending, chunk, chars, n):
    """(sentences to say now, pending tail, spent?): the first completed sentence of pending+chunk,
    matching to_speech (only the first sentence is read aloud); the tail waits for its end mark.
    spent once that sentence is sent, so the finish knows there is nothing left to say."""
    parts = ANSWER_SPLIT.split(pending + chunk)
    out, tail = [], parts[-1]
    for s in parts[:-1]:
        if n >= 1:
            break
        s = s.strip()
        if s:
            out.append(s); n += 1; chars += len(s)
    return out, tail, n >= 1

WIDTH, HEIGHT = 580, 92
MAX_INPUT_LINES = 12
MAX_STATUS_CHARS = 1000
VOICE_SOCK = HERE / ".run" / "voice.sock"                                                     # the voice daemon (voice.py) speaks the finished answers
IMG_W, IMG_H = 1280, 736
TIMEOUT = float(os.environ.get("PANEL_TIMEOUT", "18000"))    # 5 h: long tasks (games, research) get their time; a runaway one still ends
# Spoken trigger words — the fixed-word lane: the regex IS the decision (no LLM in the command
# path, so a trigger is answered the instant the word is heard).  The moment a trigger fires —
# mid-dictation, piece by piece — the task is armed for execution: the panel speaks a short
# question and reopens the mic; the task runs on a confirm word (two-step verification).
# English matches are case-insensitive and word-bounded ("send", "sending", "send it"); Chinese
# matches anywhere in the text.  The trigger and the punctuation dangling at the cut are stripped
# before sending, so 「整理桌面，发送」 is armed as 「整理桌面」.  Edit to taste.
# FIXED-WORD LANES: no LLM in the command path — every trigger is a word match, answered instantly
# (the LLM verdicts cost 0.04–0.45 s per fragment and queue behind the CUA model's GPU bursts).
AUTO_SEND_TRIGGERS = re.compile(
    r"\bsend(?:s|ing)?(?:\s+it)?\b|\bsent\b|\bexecut(?:e|es|ing|ion)\b|\brun\s+it\b|\bstart\s+it\b|\bdo\s+it\b"
    r"|\bsubmit\b|\blaunch\b"
    r"|发送|发出|发出去|发吧|执行|开始执行|跑起来|启动|提交|交出去",
    re.IGNORECASE)
# ⚠ 发出 also lives inside actions (「发出警告声」): a mistrigger is one 「取消」 away — the confirm
# question is the safety net.  Drop it here if it misfires in practice.
# The two-step verification: what is spoken when the trigger word lane fires, what answers it, and
# for how long.  The confirm mic only opens after the question finished playing (voice.py's wait
# protocol answers {"spoken"} once aplay holds every chunk), so the question can never be
# transcribed back as a "confirm".
CONFIRM_PROMPT = "Confirm execute?"
# The answer is judged in this order — cancel first (「不确认」 must not confirm through the 「确认」
# inside it), then resume (「等一下,我还没说完」 reopens the dictation), then confirm.  ASCII words
# need word boundaries; Chinese matches anywhere.  Bare 好/是/对/行 are deliberately NOT here: they
# hide inside 好像/是不是/不好意思/我对… and would confirm a mistrigger; 好的 is safe (不好意思
# does not contain 好的).
CONFIRM_WORDS = ("confirm", "确认", "确定", "好的", "可以", "没问题", "同意", "做吧", "干吧", "发吧", "开始吧", "继续", "接着",
                 "ok", "okay", "yes", "yeah", "yep", "sure", "correct", "right", "fine", "do it", "execute", "go ahead")
CANCEL_WORDS = ("cancel", "取消", "算了", "不确", "不对", "不是", "不用", "不要", "不执行", "别做", "别执行", "先别做",
                "放弃", "拉倒", "收回", "stop", "no", "nope", "abort", "nevermind", "forget it", "don't")
CONFIRM_RESUME_WORDS = ("等一下", "等一等", "稍等", "没说完", "还没说完", "先别", "再说", "wait", "hold on", "hold")
CONFIRM_WINDOW = 15000                                                          # ms to answer, prompt playback included
TTS_GRACE = 1.0          # seconds past {"spoken"} the mics stay deaf: aplay's tail outlives the queue by a hair
# The task's stop mic, while a task runs.  End words are checked first but only act on a held task
# (the state guard), so a stray 「算了」 mid-run cannot kill a running one; 停 covers 停止/停下/停一下/
# 暂停 (substring); the echoes of 已暂停 weigh PAUSE while the run is held and are absorbed by the
# same guard.
PAUSE_WORDS = ("stop", "pause", "halt", "wait", "停", "暂停", "别动", "等一下", "等一等", "稍等", "先停", "先别", "慢点", "慢一点", "住手", "打住")
RESUME_WORDS = ("继续", "接着", "恢复", "往下", "重新开始", "开始吧", "做吧", "干吧", "continue", "resume", "go on", "keep going", "carry on", "proceed")
STOP_TASK_WORDS = ("取消", "算了", "别做了", "不要做了", "不做了", "不弄了", "放弃", "停止任务", "结束任务", "结束", "终止", "退出", "关掉", "完事", "得了", "就这样吧", "到此为止",
                   "cancel", "abort", "give up", "stop the task", "end the task", "end it", "quit", "terminate", "that's all", "that's enough")
PAUSE_SAY = "已暂停"                                                               # spoken when a task freezes: the mic may hear it back — its 暂停 weighs PAUSE, and the run is already held, so the state guard absorbs the echo; no resume word is inside
# The confirm question is still written by the LLM (one short spoken line in the task's language —
# a quality touch, not a command); CONFIRM_PROMPT is the fallback when the server is unreachable.
NINFER_URL = os.environ.get("FLASHCUA_NINFER_URL", "http://192.168.0.125:8080/v1/chat/completions")
NINFER_MODEL = os.environ.get("FLASHCUA_NINFER_MODEL", "qwen4-35b-a3b")
SUMMARY_SYSTEM = ("You write one short spoken line. The user dictated a command to a computer "
                  "assistant; summarize it in at most 12 words, in the same language as the command, "
                  "ending with a very short question asking whether to execute it. Output only that line.")


def _llm(system, user, max_tokens=64, timeout=10, temp=0.0):
    """One thinking-off completion to the local ninfer server; None when it is unreachable — every
    caller has a fallback (the keyword lanes), so a dead server degrades, never blocks."""
    headers = {"Content-Type": "application/json"}
    try:
        key = (Path.home() / ".ninfer_api_key").read_text().strip()
        if key:
            headers["Authorization"] = "Bearer " + key
    except OSError:
        pass
    body = json.dumps({"model": NINFER_MODEL,
                       "messages": [{"role": "system", "content": system},
                                    {"role": "user", "content": user}],
                       "max_tokens": max_tokens, "temperature": temp,
                       "reasoning_effort": "off"}).encode()
    try:
        import urllib.request
        req = urllib.request.Request(NINFER_URL, data=body, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.loads(r.read())
        return (d["choices"][0]["message"]["content"] or "").strip()
    except Exception:
        return None


def read_endpoint():
    run = Path(os.environ.get("LIVE_RUN", HERE / ".run"))
    ep = run / "endpoint"
    if not ep.exists():
        return None
    relay = ep.read_text().strip()
    keyf = run / "key"
    if keyf.exists() and not os.environ.get("LIVE_KEY"):
        os.environ["LIVE_KEY"] = keyf.read_text().strip()
    return relay


# History: every panel task writes site/panel/<time>-<slug>/ with run.json, events.jsonl,
# frames/, final.png and index.html (the action-by-action report).  The History window lists
# those runs; opening one shows its report in the browser.
STATUS_META = {
    "done": ("✓", "#59d38c"),
    "answer": ("✓", "#59d38c"),
    "timeout": ("!", "#ffad4d"),
    "fail": ("✗", "#ff6b6b"),
    "stuck": ("✗", "#ff6b6b"),
    "error": ("✗", "#ff6b6b"),
    "interrupted": ("■", "#8f99a8"),
    "disconnected": ("⚠", "#8f99a8"),
    "no server": ("!", "#ffad4d"),
    "no session": ("!", "#ffad4d"),
}
STATUS_UNKNOWN = ("?", "#ffad4d")


def scan_runs():
    """Finished panel runs, newest first (directory names start with YYYYMMDD-HHMMSS)."""
    base = ROOT / "site" / "panel"
    runs = []
    if not base.is_dir():
        return runs
    for d in sorted(base.iterdir(), reverse=True):
        if not d.is_dir():
            continue
        rj = d / "run.json"
        if rj.is_file():
            try:
                r = json.loads(rj.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            runs.append(dict(dir=d, task=str(r.get("task") or d.name),
                              status=str(r.get("status") or "?"),
                              started=str(r.get("started") or ""),
                              secs=r.get("seconds"), steps=r.get("steps")))
        elif (d / "error.log").is_file():
            name = d.name
            started = (f"{name[0:4]}-{name[4:6]}-{name[6:8]} {name[9:11]}:{name[11:13]}:{name[13:15]}"
                       if len(name) >= 15 else "")
            runs.append(dict(dir=d, task=name, status="error", started=started, secs=None, steps=None))
    return runs


def fmt_took(secs):
    if secs is None:
        return ""
    secs = float(secs)
    return f"{secs / 60:.0f}m{secs % 60:02.0f}s" if secs >= 60 else f"{secs:.0f}s"


def open_path(path):
    """Open a run folder's report in the browser, or the folder itself when there is none."""
    path = Path(path)
    report = path / "index.html" if path.is_dir() else path
    if report.is_file():
        try:
            if webbrowser.open(report.resolve().as_uri()):
                return True
        except Exception:
            pass
    try:
        subprocess.Popen(["xdg-open", str(report if report.is_file() else path)],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        return True
    except Exception:
        return False


class PanelDesk(Desk):
    """Desk whose screenshots have the panel's rectangle replaced by the clean desktop."""

    def __init__(self, display, size, patch=None, rect=None):
        super().__init__(display, size)
        self.patch, self.rect = patch, rect

    def grab(self):
        im = super().grab()
        if self.patch is not None and self.rect is not None:
            x, y, w, h = self.rect
            try:
                im.paste(self.patch, (int(x), int(y)))
            except Exception:
                pass
        return im


class PanelHands(Hands):
    """Hands that briefly makes the panel click-through when the model clicks on it."""

    POINTS = {
        "click": (0,), "right": (0,), "middle": (0,), "double": (0,), "triple": (0,),
        "move": (0,), "mousedown": (0,), "mouseup": (0,), "drag": (0, 2), "scroll": (1,),
    }

    def __init__(self, *a, **kw):
        self.inside_fn = kw.pop("inside_fn", None)
        self.passthrough_fn = kw.pop("passthrough_fn", None)
        super().__init__(*a, **kw)

    def perform(self, step):
        hit = False
        if step[0] == "event" and self.inside_fn and self.passthrough_fn:
            n, args = step[1], step[2]
            for i in self.POINTS.get(n, ()):
                p = self.point(args, i)
                if p and self.inside_fn(p):
                    hit = True
                    break
        if hit:
            self.passthrough_fn(True)
            try:
                super().perform(step)
            finally:
                self.passthrough_fn(False)
        else:
            super().perform(step)


class EscapeGrab:
    """Grab Escape globally while a task is running, like the macOS panel."""

    def __init__(self, on_escape):
        self.on_escape, self._stop = on_escape, threading.Event()
        self._d = self._root = self._keycode = self._thread = None
        self._masks = []

    def start(self):
        try:
            from Xlib import X, XK, display as xd
            d = xd.Display(os.environ.get("DISPLAY"))
            root = d.screen().root
            sym = XK.string_to_keysym("Escape")
            code = d.keysym_to_keycode(sym)
            if not code:
                d.close()
                return
            d.set_error_handler(lambda err, req: None)
            root.change_attributes(event_mask=X.KeyPressMask)
            masks = [0, X.LockMask, X.Mod2Mask, X.LockMask | X.Mod2Mask]
            self._masks = []
            for mask in masks:
                errs = []
                d.set_error_handler(lambda err, req, errs=errs: errs.append(err))
                root.grab_key(code, mask, False, X.GrabModeAsync, X.GrabModeAsync)
                d.sync()
                if not errs:
                    self._masks.append(mask)
            if not self._masks:
                d.close()
                return
            self._d, self._root, self._keycode = d, root, code
            self._thread = threading.Thread(target=self._loop, daemon=True, name="esc-grab")
            self._thread.start()
        except Exception:
            self.cancel()

    def _loop(self):
        from Xlib import X
        while not self._stop.is_set() and self._d is not None:
            try:
                while self._d.pending_events():
                    ev = self._d.next_event()
                    if ev.type == X.KeyPress and getattr(ev, "detail", None) == self._keycode:
                        self.on_escape()
                time.sleep(0.02)
            except Exception:
                break

    def cancel(self):
        self._stop.set()
        t, d, root, code = self._thread, self._d, self._root, self._keycode
        masks = self._masks
        self._thread = self._d = self._root = None
        self._masks = []
        if t is not None:
            t.join(timeout=0.5)
        if d is not None:
            try:
                for mask in masks:
                    root.ungrab_key(code, mask)
                d.sync()
            except Exception:
                pass
            try:
                d.close()
            except Exception:
                pass


class Panel:
    BG = "#111318"
    FIELD = "#1b1f27"
    BORDER = "#303746"
    TEXT = "#eef2f7"
    MUTED = "#8f99a8"
    BLUE = "#4c8dff"
    GREEN = "#59d38c"
    ORANGE = "#ffad4d"
    RED = "#ff6b6b"

    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Manglish FlashCUA")
        self.root.overrideredirect(True)
        self.root.configure(bg=self.BG)
        self.root.attributes("-topmost", True)
        try:
            self.root.attributes("-alpha", 0.96)
        except Exception:
            pass

        self.display = os.environ.get("DISPLAY") or ":0"
        self.uiq = queue.Queue()
        self.busy = False
        self.cancel_requested = False
        self.run_ref = None
        self.run_lock = threading.Lock()
        self.escape = None
        self.clear_after = None
        self.tick_after = None
        self.task_start = 0.0
        self._drag = None
        self.hist_win = None
        self._hist_body = None
        self._hist_runs = []
        self.resume_dir = None                                                            # a past run to continue (history's Resume); None: a fresh start
        vf = HERE / ".run" / "voice-on"
        self.voice_on = vf.read_text().strip() != "0" if vf.exists() else True             # answers are read aloud unless turned off
        self._tts_busy = False        # the panel's own voice is on the air: every mic drops what it hears until it is done
        self._tts_gen = 0             # which utterance owns the gate: a cut one must not lift it early
        self._gate_shown = False      # the one-shot "the voice is speaking" status
        self._stream = None           # the answer-as-it-writes reader ({"q", "out", "gen", "raw", "pending", "chars", "n", "spent", "dead"}) or None
        self._stream_failed = False   # the daemon would not take the stream this run: the finish speaks the answer in one go
        self._dict_gated = False       # a piece of THIS dictation session was dropped by the voice gate: the server's joined final is contaminated with the panel's own echo
        self.listening = False                                                              # a dictation is open (listen.py)
        self.dictation = None
        self._dict_seen = ""
        self._dict_rendered = None     # the dictation text the box last showed: a box that differs from it was hand-edited, and the user's text then wins over the server's transcript
        self._dict_seed = ""            # a continued dictation's seeded words: never a trigger on their own
        self._dict_resume = False       # this dictation continues after a mistrigger RESUME
        self._pending = None            # {"trigger", "task"}: a trigger waits for the voice confirmation
        self._confirm_mic = False       # the open dictation listens for confirm/cancel, not new text
        self._confirm_after = None      # after() id of the confirmation-window timeout
        self._stop_mic = None           # the mic that stays open while a task runs, hearing only stop/resume words
        self._stop_restarts = 0         # how often the task's mic had to be reopened (a stalled stream ends it)
        self._confirm_seen = ""         # the confirmation answer's pieces, accumulated for the intent call

        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        self.px, self.py = max(0, (sw - WIDTH) // 2), 34
        self.panel_w, self.panel_h = WIDTH, HEIGHT
        self.root.geometry(f"{WIDTH}x{HEIGHT}+{self.px}+{self.py}")
        self._layout_guard = False

        outer = tk.Frame(self.root, bg=self.BG, highlightthickness=1,
                         highlightbackground=self.BORDER, highlightcolor=self.BORDER)
        outer.pack(fill="both", expand=True)
        self.outer = outer

        # The thinking counter: live tokens of the model's current thought, right above the input row.
        self.think = tk.Label(outer, text="", bg=self.BG, fg=self.ORANGE, anchor="w",
                              font=("DejaVu Sans", 10))
        self.think.pack(fill="x", padx=(24, 14), pady=(6, 0))
        self._think_shown = -1

        self.top = tk.Frame(outer, bg=self.BG)
        self.top.pack(fill="x", padx=10, pady=(4, 0))

        self.grip = tk.Label(self.top, text="⠿", bg=self.BG, fg="#647083",
                             font=("DejaVu Sans", 11), cursor="fleur")
        self.grip.pack(side="left", anchor="n", padx=(2, 5), pady=(6, 0))

        self.close_btn = tk.Label(self.top, text="×", bg=self.BG, fg="#8f99a8",
                                  font=("DejaVu Sans", 16), cursor="hand2")
        self.close_btn.pack(side="right", anchor="n", padx=(4, 2), pady=(2, 0))
        self.close_btn.bind("<Button-1>", lambda e: self.quit())

        self.send_btn = tk.Button(self.top, text="Send", command=self.on_send,
                                  bg=self.FIELD, fg=self.TEXT, activebackground="#2c3444",
                                  activeforeground=self.TEXT, relief="flat", bd=0,
                                  font=("DejaVu Sans", 11, "bold"), cursor="hand2",
                                  padx=10, pady=5, highlightthickness=0)
        self.send_btn.pack(side="right", anchor="n", padx=(4, 4), pady=(2, 0))

        self.hist_btn = tk.Button(self.top, text="…", command=self.show_history,
                                  bg=self.FIELD, fg=self.TEXT, activebackground="#2c3444",
                                  activeforeground=self.TEXT, relief="flat", bd=0,
                                  font=("DejaVu Sans", 11, "bold"), cursor="hand2",
                                  padx=7, pady=2, highlightthickness=0)
        self.hist_btn.pack(side="right", anchor="n", padx=(4, 0), pady=(4, 0))

        self.voice_btn = tk.Button(self.top, text="", command=self.toggle_voice,
                                   bg=self.FIELD, fg=self.TEXT, activebackground="#2c3444",
                                   activeforeground=self.TEXT, relief="flat", bd=0,
                                   font=("DejaVu Sans", 11), cursor="hand2",
                                   padx=5, pady=2, highlightthickness=0)
        self.voice_btn.pack(side="right", anchor="n", padx=(4, 0), pady=(4, 0))
        self._voice_refresh()

        self.mic_btn = tk.Button(self.top, text="🎙", command=self.toggle_listen,
                                 bg=self.FIELD, fg=self.TEXT, activebackground="#2c3444",
                                 activeforeground=self.TEXT, relief="flat", bd=0,
                                 font=("DejaVu Sans", 11), cursor="hand2",
                                 padx=5, pady=2, highlightthickness=0)
        self.mic_btn.pack(side="right", anchor="n", padx=(4, 0), pady=(4, 0))

        # Text is a multiline field: it wraps and grows up to MAX_INPUT_LINES as you type/paste.
        # wrap="none" on purpose — Tk's own wrapping hangs this Tk/Xft stack on multi-line CJK
        # (see _wrap_lines); the lines are broken by hand and the newlines tagged "wrapnl".
        self.entry = tk.Text(self.top, height=1, width=1, wrap="none",
                             bg=self.FIELD, fg=self.TEXT, insertbackground=self.TEXT,
                             selectbackground="#31558f", selectforeground=self.TEXT,
                             relief="flat", bd=0, highlightthickness=1,
                             highlightbackground="#2b3240", highlightcolor=self.BLUE,
                             font=("DejaVu Sans", 12), padx=6, pady=4, undo=False)
        self.entry.pack(side="left", fill="both", expand=True, pady=2)
        self.entry.tag_configure("placeholder", foreground=self.MUTED)
        self._input_buf = ""                                                    # canonical text (no wrap newlines) — what Send reads
        self._rendering = False
        self._wrap_cache = None
        self._wc = {}                                                           # char-width cache for the wrapping
        self._wrap_font = tkfont.Font(family="DejaVu Sans", size=12)            # must match the entry font
        self.entry.bind("<Button-1>", self._entry_click)
        self.entry.bind("<Return>", self._entry_return)
        self.entry.bind("<Escape>", lambda e: self._escape_key())
        self.entry.bind("<FocusIn>", self._focus_in)
        self.entry.bind("<FocusOut>", self._focus_out)
        self.entry.bind("<<Modified>>", self._text_modified)

        self.status = tk.Label(outer, text="Ready — type a task and press Enter", bg=self.BG,
                               fg=self.MUTED, anchor="nw", justify="left",
                               wraplength=WIDTH - 32, font=("DejaVu Sans", 10))
        self.status.pack(fill="x", padx=16, pady=(4, 8))

        self.placeholder = False
        self._show_placeholder()

        for w in (self.root, outer, self.top, self.grip, self.status, self.think):
            w.bind("<ButtonPress-1>", self.drag_start)
            w.bind("<B1-Motion>", self.drag_move)
        for w in (self.root, outer, self.top, self.grip, self.status, self.entry, self.send_btn, self.hist_btn, self.mic_btn):
            w.bind("<Button-3>", self.menu)
        self.root.bind("<Escape>", lambda e: self._escape_key())
        self.root.protocol("WM_DELETE_WINDOW", self.quit)

        self.menu_widget = tk.Menu(self.root, tearoff=0)
        self.menu_widget.add_command(label="History…", command=self.show_history)
        self.menu_widget.add_command(label="Open last report", command=self.open_last_report)
        self.menu_widget.add_separator()
        self.menu_widget.add_command(label="Stop current task", command=self.stop_task)
        self.menu_widget.add_command(label="Quit panel", command=self.quit)

        self.root.update_idletasks()
        self.win_id = self.root.winfo_id()
        self.shape_ok = False
        self._test_shape()
        self._relayout(force=True)
        self.root.after(50, self.poll)
        self.root.after(250, self.startup_check)

    # ---- window / shape helpers
    def _xdisplay(self):
        from Xlib import display as xd
        return xd.Display(self.display)

    def _set_shape(self, empty):
        """Make the whole panel click-through (empty=True) or interactive again."""
        try:
            from Xlib.ext import shape
            w = max(1, int(self.panel_w))
            h = max(1, int(self.panel_h))
            x = self._xdisplay()
            win = x.create_resource_object("window", self.win_id)
            rects = [] if empty else [{"x": 0, "y": 0, "width": w, "height": h}]
            win.rectangles(shape.SO.Set, shape.SK.Input, 0, 0, 0, rects)
            x.sync()
            x.close()
            return True
        except Exception:
            return False

    def _test_shape(self):
        # Check the extension once; all calls are best-effort so a panel still works without XShape.
        try:
            from Xlib.ext import shape
            x = self._xdisplay()
            x.shape_query_version()
            x.close()
            self.shape_ok = True
        except Exception:
            self.shape_ok = False

    def _set_passthrough(self, on):
        if self.shape_ok:
            self._set_shape(bool(on))

    def rect(self):
        x, y = self.root.winfo_rootx(), self.root.winfo_rooty()
        return x, y, self.root.winfo_width(), self.root.winfo_height()

    # ---- focus / entry
    # Tk's own wrapping (word or char) hangs this Tk/Xft stack on multi-line CJK — it never finds
    # a break point and blocks the main loop — and its displaylines count reports 0 for CJK, so the
    # box could never grow past one line.  Lines are therefore broken here instead: the canonical
    # text lives in _input_buf, _render_input() inserts it pre-broken with wrap="none", and the
    # newlines we add are tagged "wrapnl" so _raw_text() can strip them back off.  The user's own
    # newlines (Shift+Enter) are inserted untagged and survive untouched.
    def _char_w(self, ch):
        w = self._wc.get(ch)
        if w is None:
            w = self._wc[ch] = self._wrap_font.measure(ch)
        return w

    def _w_sum(self, s):
        return sum(self._char_w(c) for c in s)

    def _wrap_avail(self):
        try:
            w = self.entry.winfo_width()
        except Exception:
            w = 2
        return max(60, (w if w > 2 else WIDTH) - 18)        # padx 6x2 + highlight 1x2 + slack

    def _wrap_lines(self, text):
        """Break canonical text into (lines, user_breaks): user_breaks[i] says whether the newline
        after lines[i] is one the user typed.  Spaces are preferred break points; CJK, which has
        none, breaks at any character.  Never empty."""
        avail = self._wrap_avail()
        out, ub = [], []
        paras = (text or "").split("\n")
        for pi, para in enumerate(paras):
            line, lw = "", 0
            for tok in re.findall(r"\S+|\s+", para):
                tw = self._w_sum(tok)
                if tok.isspace():
                    line += tok; lw += tw                     # kept even past the edge: invisible at a break
                    continue
                if tw > avail:                                # long word / CJK run: char-break it
                    if line:
                        out.append(line); ub.append(False)
                    line, lw = "", 0
                    for ch in tok:
                        cw = self._char_w(ch)
                        if lw + cw > avail and line:
                            out.append(line); ub.append(False)
                            line, lw = "", 0
                        line += ch; lw += cw
                    continue
                if lw + tw > avail:
                    out.append(line); ub.append(False)
                    line, lw = tok, tw
                else:
                    line += tok; lw += tw
            out.append(line)
            ub.append(pi < len(paras) - 1)                     # the break after this para is the user's
        return out, ub

    def _wrapped(self):
        """Cached _wrap_lines for the current buffer (the panel width never changes)."""
        key = (self._input_buf, self._wrap_avail())
        if self._wrap_cache is None or self._wrap_cache[0] != key:
            lines, ub = self._wrap_lines(self._input_buf)
            self._wrap_cache = (key, lines, ub)
        return self._wrap_cache[1], self._wrap_cache[2]

    def _tagged_offsets(self, txt):
        """Char offsets in txt covered by the "wrapnl" tag (the newlines we inserted)."""
        starts = [0]
        for ln in txt.split("\n"):
            starts.append(starts[-1] + len(ln) + 1)
        def off(idx):
            l, c = (int(x) for x in str(idx).split("."))
            return starts[l - 1] + c
        out = set()
        ranges = self.entry.tag_ranges("wrapnl")
        for i in range(0, len(ranges), 2):                       # flat [start, end, start, end, ...]
            out.update(range(off(ranges[i]), off(ranges[i + 1])))
        return out

    def _raw_text(self):
        txt = self.entry.get("1.0", "end-1c")
        tagged = self._tagged_offsets(txt)
        if not tagged:
            return txt
        return "".join(ch for i, ch in enumerate(txt) if i not in tagged)

    def _caret_offset(self):
        """The caret position counted in canonical characters (wrap newlines don't count)."""
        txt = self.entry.get("1.0", "end-1c")
        l, c = (int(x) for x in str(self.entry.index("insert")).split("."))
        starts = [0]
        for ln in txt.split("\n"):
            starts.append(starts[-1] + len(ln) + 1)
        off = starts[l - 1] + c
        return off - len([t for t in self._tagged_offsets(txt) if t < off])

    def _index_for_offset(self, off):
        """Widget index of the caret at canonical offset off (wrap newlines skipped)."""
        txt = self.entry.get("1.0", "end-1c")
        tagged = self._tagged_offsets(txt)
        starts = [0]
        for ln in txt.split("\n"):
            starts.append(starts[-1] + len(ln) + 1)
        seen = 0
        for pos in range(len(txt) + 1):
            if pos in tagged:
                continue
            if seen == off:
                l = 1
                while l < len(starts) and starts[l] <= pos:
                    l += 1
                return f"{l}.{pos - starts[l - 1]}"
            seen += 1
        return "end-1c"

    def _render_input(self, caret_off=None):
        """Redraw the entry from _input_buf.  caret_off: canonical offset to restore the caret to
        (None = end of text — what dictation pieces and task seeding want, so the tail stays in
        view and the growth of a long transcription is visible)."""
        if self._rendering:
            return
        self._rendering = True
        try:
            e = self.entry
            if e.cget("state") == "disabled":
                e.configure(state="normal")
            e.delete("1.0", "end")
            if self.placeholder:
                e.insert("1.0", "Control computer…", ("placeholder",))
            else:
                lines, ub = self._wrapped()
                for i, ln in enumerate(lines):
                    if i:
                        if ub[i - 1]:
                            e.insert("end", "\n")                       # the user's own newline
                        else:
                            e.insert("end", "\n", "wrapnl")
                    if ln:
                        e.insert("end", ln)
                if caret_off is None:
                    e.mark_set("insert", "end-1c")
                    e.see("end")
                else:
                    e.mark_set("insert", self._index_for_offset(caret_off))
                    e.see("insert")
            e.edit_modified(False)
            e.configure(fg=self.TEXT)
        finally:
            self._rendering = False
        self._relayout()

    def _set_input(self, text=""):
        self._input_buf = text or ""
        self.placeholder = False
        self._render_input()
        self._dict_rendered = self._input_buf            # every render becomes the reference: a box that later differs from it was hand-edited

    def _input_text(self):
        return "" if self.placeholder else self._raw_text()

    def _show_placeholder(self):
        if self.busy:
            return
        if self._raw_text() == "":
            self.placeholder = True
            self._input_buf = ""
            self._render_input()

    def _clear_placeholder(self):
        if self.placeholder:
            self.placeholder = False
            self._input_buf = ""
            self._render_input()

    def _input_lines(self):
        if self.placeholder:
            return 1
        return max(1, len(self._wrapped()[0]))

    def _relayout(self, force=False):
        if self._layout_guard or not hasattr(self, "outer"):
            return
        self._layout_guard = True
        try:
            lines = min(MAX_INPUT_LINES, self._input_lines())
            if int(self.entry.cget("height")) != lines:
                self.entry.configure(height=lines)
            self.root.update_idletasks()
            h = max(64, self.outer.winfo_reqheight() + 2)
            if force or h != self.panel_h:
                self.panel_h = h
                self.root.geometry(f"{WIDTH}x{self.panel_h}+{self.px}+{self.py}")
                self.root.update_idletasks()
            self.panel_w = self.root.winfo_width() or WIDTH
            self.panel_h = self.root.winfo_height() or self.panel_h
        finally:
            self._layout_guard = False

    def _text_modified(self, _=None):
        try:
            self.entry.edit_modified(False)
        except Exception:
            pass
        if self.placeholder or self._rendering:
            return
        canon = self._raw_text()
        if canon == self._input_buf:
            return                                                  # echo of our own render — nothing to do
        self._input_buf = canon
        self._render_input(caret_off=self._caret_offset())          # user edit: re-wrap, caret stays put

    def _entry_return(self, e):
        if self.busy:
            return "break"
        if getattr(e, "state", 0) & (0x0001 | 0x0004):  # Shift+Enter / Ctrl+Enter = newline
            return None
        self.on_send()
        return "break"

    def _entry_click(self, _=None):
        # override-redirect windows get no focus from a window manager
        try:
            self.entry.focus_force()
        except Exception:
            pass
        self._focus_in()

    def _focus_in(self, _=None):
        self._clear_placeholder()
        self.outer.configure(highlightbackground=self.BLUE)

    def _focus_out(self, _=None):
        self.outer.configure(highlightbackground=self.BORDER)
        if not self.busy and self._raw_text() == "":
            self._show_placeholder()

    def give_back_keys(self):
        """Return X input focus to the last normal window, so the agent's typing goes there."""
        try:
            from Xlib import X, display as xd
            x = xd.Display(self.display)
            r = x.screen().root
            atom = x.intern_atom("_NET_ACTIVE_WINDOW")
            p = r.get_full_property(atom, X.AnyPropertyType)
            win = None
            if p and len(p.value):
                win = int(p.value[0])
            if win:
                w = x.create_resource_object("window", win)
                w.set_input_focus(X.RevertToParent, X.CurrentTime)
                x.sync()
            x.close()
        except Exception:
            pass

    # ---- dragging / menu / lifecycle
    def drag_start(self, e):
        if self.busy:
            return
        self._drag = (e.x_root - self.root.winfo_rootx(), e.y_root - self.root.winfo_rooty())

    def drag_move(self, e):
        if self.busy or not self._drag:
            return
        dx, dy = self._drag
        self.px, self.py = e.x_root - dx, e.y_root - dy
        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        self.px = max(0, min(self.px, sw - WIDTH))
        self.py = max(0, min(self.py, sh - self.panel_h))
        self.root.geometry(f"{WIDTH}x{self.panel_h}+{self.px}+{self.py}")

    def menu(self, e):
        try:
            self.menu_widget.tk_popup(e.x_root, e.y_root)
        finally:
            self.menu_widget.grab_release()

    # ---- history ----
    def show_history(self):
        """Floating window listing past runs; each row has an Open button for its full report."""
        if self.hist_win is not None and self.hist_win.winfo_exists():
            self.hist_win.lift(); self.hist_win.focus_set()
            return
        w = tk.Toplevel(self.root, bg=self.BG)
        self.hist_win = w
        w.title("Manglish FlashCUA history")
        w.geometry("860x480")
        w.minsize(620, 300)
        w.attributes("-topmost", True)
        w.protocol("WM_DELETE_WINDOW", self.close_history)

        bar = tk.Frame(w, bg=self.BG)
        bar.pack(side="bottom", fill="x", padx=8, pady=6)
        tk.Button(bar, text="Open last report", command=self.open_last_report,
                  bg=self.FIELD, fg=self.TEXT, activebackground="#2c3444", relief="flat",
                  bd=0, padx=10, pady=3, font=("DejaVu Sans", 10)).pack(side="left")
        tk.Button(bar, text="Close", command=self.close_history, bg=self.FIELD, fg=self.TEXT,
                  activebackground="#2c3444", relief="flat", bd=0, padx=10, pady=3, font=("DejaVu Sans", 10)).pack(side="right")

        mid = tk.Frame(w, bg=self.BG)
        mid.pack(side="top", fill="both", expand=True)
        canvas = tk.Canvas(mid, bg=self.BG, highlightthickness=0)
        vsb = ttk.Scrollbar(mid, orient="vertical", command=canvas.yview)
        canvas.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")
        canvas.configure(yscrollcommand=vsb.set)
        body = tk.Frame(canvas, bg=self.BG)
        self._hist_body = body
        item = canvas.create_window((0, 0), window=body, anchor="nw")
        body.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(item, width=e.width))

        def wheel(e):  # Linux wheel: Button-4 up, Button-5 down
            canvas.yview_scroll(-1 if e.num == 4 else 1, "units")
        w.bind("<Button-4>", wheel)
        w.bind("<Button-5>", wheel)
        self.fill_history()

    def close_history(self):
        if self.hist_win is not None:
            try:
                self.hist_win.destroy()
            finally:
                self.hist_win = None
                self._hist_body = None

    def fill_history(self):
        """(Re)scan site/panel and rebuild the rows; every row carries an Open button."""
        body = self._hist_body
        if body is None or not body.winfo_exists():
            return
        for child in body.winfo_children():
            child.destroy()
        runs = scan_runs()
        self._hist_runs = runs
        head = tk.Frame(body, bg=self.BG)
        head.pack(fill="x", padx=8, pady=(6, 2))
        for text, side, width, anchor in (("When", "left", 16, "w"), ("Task", "left", 0, "w"),
                                          ("Took", "right", 13, "e"), ("", "right", 8, "e")):
            tk.Label(head, text=text, width=width or None, anchor=anchor, bg=self.BG,
                     fg=self.MUTED, font=("DejaVu Sans", 10, "bold")).pack(side=side)
        if not runs:
            tk.Label(body, text="No runs yet.", bg=self.BG, fg=self.MUTED, font=("DejaVu Sans", 10)).pack(pady=20)
            return
        for i, r in enumerate(runs):
            glyph, color = STATUS_META.get(r["status"], STATUS_UNKNOWN)
            bg = self.BG if i % 2 == 0 else "#1c212c"
            row = tk.Frame(body, bg=bg)
            row.pack(fill="x", padx=4, pady=1)
            task = r["task"] if len(r["task"]) <= 58 else r["task"][:57] + "…"
            took = fmt_took(r["secs"])
            if r["steps"] is not None:
                took = (took + "  · " + str(r["steps"])) if took else str(r["steps"])
            tk.Button(row, text="Resume", command=lambda d=r["dir"]: self.pick_resume(d),
                      bg=self.FIELD, fg=self.TEXT, activebackground="#2c3444", relief="flat",
                      bd=0, padx=8, pady=1, font=("DejaVu Sans", 10),
                      cursor="hand2").pack(side="right", padx=(4, 0))
            tk.Button(row, text="Open", command=lambda d=r["dir"]: open_path(d),
                      bg=self.FIELD, fg=self.TEXT, activebackground="#2c3444", relief="flat",
                      bd=0, padx=8, pady=1, font=("DejaVu Sans", 10),
                      cursor="hand2").pack(side="right", padx=(4, 4))
            tk.Label(row, text=took, width=13, anchor="e", bg=bg, fg=self.MUTED,
                     font=("DejaVu Sans", 10)).pack(side="right")
            tk.Label(row, text=glyph, width=2, bg=bg, fg=color,
                     font=("DejaVu Sans", 11, "bold")).pack(side="left")
            tk.Label(row, text=r["started"], width=16, anchor="w", bg=bg, fg=self.TEXT,
                     font=("DejaVu Sans", 10)).pack(side="left", padx=(4, 0))
            tk.Label(row, text=task, anchor="w", bg=bg, fg=self.TEXT,
                     font=("DejaVu Sans", 10)).pack(side="left", padx=(8, 4))

    def open_last_report(self):
        runs = scan_runs()
        if runs:
            open_path(runs[0]["dir"])
        else:
            self.set_status("No runs yet", self.ORANGE)

    def pick_resume(self, d):
        """Continue a past run: its folder seeds the next session's history (option "resume"), and its
        task prefills the input so you can rephrase it. Clicking the same run again cancels."""
        if self.busy:
            self.set_status("Stop the running task first", self.ORANGE)
            return
        d = str(d)
        if self.resume_dir == d:
            self.resume_dir = None
            self._set_input("")
            self._show_placeholder()
            self.set_status("Resume cancelled", self.MUTED)
            return
        task = next((r["task"] for r in self._hist_runs if str(r["dir"]) == d), "")
        self.resume_dir = d
        self.close_history()
        self._set_input(task)
        self.set_status(f"Resuming {Path(d).name} — edit the task, then Send", self.BLUE)

    # ---- voice (voice.py speaks the finished answers, in English and Mandarin)
    def _voice_refresh(self):
        self.voice_btn.configure(text="🔊" if self.voice_on else "🔇")

    def toggle_voice(self):
        self.voice_on = not self.voice_on
        try:
            (HERE / ".run" / "voice-on").write_text("1" if self.voice_on else "0")
        except OSError:
            pass
        self._voice_refresh()
        if not self.voice_on:
            self._voice_send({"stop": 1}, spawn=False)

    def _voice_send(self, payload, spawn=True):
        """One request to the voice daemon, starting it when it is not up; never blocks the UI, never complains.
        spawn=False (stop/quit) skips silently when no daemon is running."""
        def go():
            s = None
            for attempt in range(2 if spawn else 1):
                try:
                    s = socket.socket(socket.AF_INET if os.name == "nt" else socket.AF_UNIX, socket.SOCK_STREAM)
                    s.settimeout(0.5)
                    s.connect(voice.addr(VOICE_SOCK))
                    break
                except OSError:
                    if attempt or not spawn:
                        return
                    try:
                        log = open(HERE / ".run" / "voice.log", "ab")
                        subprocess.Popen([sys.executable, str(HERE / "voice.py"), str(VOICE_SOCK)],
                                         start_new_session=True, stdout=log, stderr=log)
                    except Exception:
                        return
                    for _ in range(24):
                        time.sleep(0.25)
                        try:
                            s = socket.socket(socket.AF_INET if os.name == "nt" else socket.AF_UNIX, socket.SOCK_STREAM)
                            s.settimeout(0.5)
                            s.connect(voice.addr(VOICE_SOCK))
                            break
                        except OSError:
                            continue
                    else:
                        return
            try:
                s.sendall((json.dumps(payload) + "\n").encode())
                s.recv(200)
            except OSError:
                pass
            finally:
                s.close()
        threading.Thread(target=go, daemon=True, name="voice-send").start()

    # ---- dictation (listen.py: the mic into SenseVoice on :8010; it listens until the mic button is
    #      clicked again — pauses never end it — the text accumulates in the entry, sending stays manual)
    def _listen_refresh(self):
        self.mic_btn.configure(text="⏹" if self.listening else "🎙",
                               fg=self.RED if self.listening else self.TEXT)

    def toggle_listen(self):
        if self.busy:
            self.set_status("The task is running — the mic already listens for「stop」; Stop ends the task first", self.ORANGE)
            return
        if self._pending:
            self._confirm_end("Confirmation cancelled — the task stays in the box", self.MUTED)
            return                                                                  # this click ended the window; the next one starts a dictation
        if self.listening:
            self.dictation.stop()                                                          # end it now; the final still comes
            self.set_status("Finishing…", self.BLUE)
            return
        self._voice_send({"stop": 1}, spawn=False)                                         # the mic must not hear the last answer
        self._dict_seen = ""
        self._dict_gated = False
        self._dict_seed = ""
        self._dict_resume = False
        self.dictation = listen.Dictation(self.uiq.put)
        self.listening = True
        self._listen_refresh()
        self._set_input("")
        self.set_status("Listening… speak freely — click ⏹ to stop, Esc cancels", self.GREEN)
        self.dictation.start()

    def _escape_key(self):
        if self._pending:
            self._confirm_end("Confirmation cancelled — the task stays in the box", self.MUTED)
            return
        if self.busy:
            self.stop_task()                                                                # the open mic is the stop-word listener, not a dictation: Esc ends the task
            return
        if self.listening:
            self.dictation.cancel()
            self.listening = False
            self._listen_refresh()
            self._show_placeholder()
            self.set_status("Dictation cancelled", self.MUTED)
            return
        self.stop_task()

    def _seam(self, head, tail):
        """Join the two halves of a dictation with a trigger word removed: dangling punctuation at
        the cut is dropped, English halves keep one space between them (Chinese needs none)."""
        head = re.sub(r"[\s，,、.。：:；;！!？?]+$", "", head)          # punctuation dangling before the cut
        tail = re.sub(r"^[\s，,、.。：:；;！!？?]+", "", tail)          # …and after it
        sep = ""
        if head and tail:
            cjk = lambda c: "\u4e00" <= c <= "\u9fff"
            sep = "" if cjk(head[-1]) or cjk(tail[0]) else " "        # Chinese needs no seam space
        return re.sub(r"[ \t]{2,}", " ", head + sep + tail).strip()

    def _auto_send_hit(self, text):
        """(trigger, cleaned) when transcribed text contains an AUTO_SEND_TRIGGERS word, else None.
        cleaned = the text with the trigger removed and the seam tidied, so the task reads naturally
        on its own."""
        m = AUTO_SEND_TRIGGERS.search(text)
        if not m:
            return None
        return m.group(0), self._seam(text[:m.start()], text[m.end():])

    def _hit_word(self, text, words):
        """First word of words heard in text: ASCII words need word boundaries ("no" must not match
        "know"); Chinese words match anywhere.  Words are checked in order — the caller passes the
        safer list first."""
        low = (text or "").lower()
        for w in words:
            if re.search(r"\b" + re.escape(w) + r"\b", low) if w.isascii() else w in low:
                return w
        return None

    def _arm_task(self, trig, task):
        """A trigger word was heard in the dictation: the task is armed — it waits in the box while
        the panel asks for confirmation (two-step verification).  Guards: nothing while a task runs
        or a window is already open; an empty task never arms."""
        if self.busy or self._pending or not task.strip():
            return
        self._dict_seed = ""
        self._dict_resume = False
        self._ask_confirm(trig, task)

    def _ask_confirm(self, trig, task):
        """Two-step verification: the trigger only arms the task.  The dictation closes, CONFIRM_PROMPT
        is spoken by the voice daemon, and once its playback is done ({"spoken"} on the wait protocol)
        the mic reopens to hear the answer — the question can never be echoed back as a confirm."""
        self._pending = {"trigger": trig, "task": task}
        self._confirm_seen = ""
        self._set_input(task)                                                     # the box shows the task: Send/Enter still runs it
        if self.listening and self.dictation:
            try:
                self.dictation.cancel()                                           # this session is done with; its final is stray now
            except Exception:
                pass
            self.listening = False
        self._confirm_mic = False
        self._listen_refresh()
        self._voice_send({"stop": 1}, spawn=False)                                # silence before the question
        self.set_status(f"{'Voice intent' if trig == 'voice' else f'Trigger「{trig}」'} — armed; asking for confirmation…", self.BLUE)
        self._extend_confirm_window()
        threading.Thread(target=self._speak_prompt, daemon=True).start()

    def _extend_confirm_window(self):
        """(Re)start the confirmation timeout — a piece of an answer pushes the deadline out, so a
        slow speaker or an intent call in flight is never cut off mid-sentence."""
        if self._confirm_after:
            try:
                self.root.after_cancel(self._confirm_after)
            except Exception:
                pass
        self._confirm_after = self.root.after(CONFIRM_WINDOW, self._confirm_timeout)

    def _speak(self, text, then=None, spawn=True):
        """Ask the voice daemon to speak — and gate every mic until the playback is truly done.
        The panel's own voice must never be transcribed as a command: an answer containing 「执行」
        or 「发送」, or a question ending 「确认执行吗？」, heard by an open mic would trigger (or
        confirm) the very task the voice is reading.  The gate lifts TTS_GRACE past the daemon's
        {"spoken"} — measured: the aplay tail outlives the queue drain by a couple of hundred ms.
        A newer utterance takes the gate over (a cut one must not lift it early); with no daemon
        to answer, spawn says whether the words go to the spawn lane anyway (answers do; the
        confirm question does not — an unspoken question must not leave the mic deaf-and-waiting
        for audio that never comes, and an untracked late answer would be a leak either way)."""
        self._tts_gen += 1
        gen = self._tts_gen
        self._tts_busy = True
        self._gate_shown = False

        def go():
            s = None
            try:
                s = socket.socket(socket.AF_INET if os.name == "nt" else socket.AF_UNIX, socket.SOCK_STREAM)
                s.settimeout(245)
                s.connect(voice.addr(VOICE_SOCK))
                s.sendall((json.dumps({"say": text, "wait": 1}) + "\n").encode())
                buf = b""
                while b"spoken" not in buf:
                    chunk = s.recv(4096)
                    if not chunk:
                        break
                    buf += chunk
            except Exception:
                self._voice_send({"say": text}, spawn=spawn)          # daemon unreachable: best-effort, untracked
                self._tts_busy = False
                if then:
                    self.uiq.put(then)
                return
            finally:
                if s is not None:
                    try:
                        s.close()
                    except Exception:
                        pass
            time.sleep(TTS_GRACE)
            if gen == self._tts_gen:                                # a newer utterance owns the gate now
                self._tts_busy = False
            if then:
                self.uiq.put(then)

        threading.Thread(target=go, daemon=True).start()

    # ---- the answer as it is written: the voice speaks each sentence while the run still streams it
    def _stream_worker(self, st):
        """The streaming lane's side of one connection: every sentence rides a {"more"} (queued
        behind whatever plays, never cutting), and the finish's {"more": "", "wait": 1} answers
        {"spoken"} when the whole reading has played — then the gate lifts exactly as a plain
        say's would.  Any failure is reported once on st["out"]; what was already queued stands
        (the daemon never repeats what was heard)."""
        s = None
        try:
            s = socket.socket(socket.AF_INET if os.name == "nt" else socket.AF_UNIX, socket.SOCK_STREAM)
            s.settimeout(245)
            s.connect(voice.addr(VOICE_SOCK))
            while True:
                kind, text = st["q"].get()
                if kind == "close":
                    return
                s.sendall((json.dumps({"more": text}) + "\n").encode())
                if kind == "say":
                    s.recv(200)                                                        # {"ok": true}: queued
                else:
                    s.sendall((json.dumps({"more": "", "wait": 1}) + "\n").encode())
                    buf = b""
                    while b"spoken" not in buf:
                        chunk = s.recv(4096)
                        if not chunk:
                            break
                        buf += chunk
                    time.sleep(TTS_GRACE)
                    gen = st["gen"]
                    if gen is not None and gen == self._tts_gen:                       # a newer utterance owns the gate now
                        self._tts_busy = False
                    st["out"].put(("done", gen))
                    return
        except Exception:
            st["out"].put(("dead", st["gen"]))
        finally:
            if s is not None:
                try:
                    s.close()
                except Exception:
                    pass

    def _stream_poll(self):
        """While a run generates its last act, the done!/answer!/fail! text grows a sentence at a
        time; each completed one rides the {"more"} lane the moment it lands, so the first words
        are heard while the rest is still being written — the same content to_speech would say,
        just earlier.  The gate goes up with the first sentence: the answer's own「执行/暂停」words
        must never reach an open mic.  A stream that cannot be trusted (daemon gone, act text
        moving backwards) stands down and the finish speaks the answer in one go."""
        run = self.run_ref
        if run is None or not self.voice_on or not self.busy or self._stream_failed:
            return
        st = self._stream
        if st is None:
            st = self._stream = {"q": queue.Queue(), "out": queue.Queue(), "gen": None,
                                 "raw": "", "pending": "", "chars": 0, "n": 0, "spent": False, "dead": False}
            threading.Thread(target=self._stream_worker, args=(st,), daemon=True, name="voice-stream").start()
            return
        try:
            kind, gen = st["out"].get_nowait()
        except queue.Empty:
            kind = None
        if kind == "dead":
            st["dead"] = True
            self._stream = None
            self._stream_failed = True
            if gen is not None and gen == self._tts_gen:
                self._tts_busy = False
            print("panel: answer stream lost the voice daemon — the finish speaks the answer in one go", file=sys.stderr, flush=True)
            return
        try:
            acts = list(run.acts.values())                                             # (the run thread grows the dict; a snapshot may miss a tick — the next one has it)
        except Exception:
            return
        prose = None
        for a in acts:
            p = answer_prose(a["text"])
            if p is not None:
                prose = p                                                               # one event ends the run: the act carrying it is the answer
        if prose is None:
            return                                                                      # no answer streaming yet
        if not prose.startswith(st["raw"]):
            st["q"].put(("close", ""))
            st["dead"] = True
            self._stream = None
            self._stream_failed = True
            print("panel: answer stream desync mid-run — the finish speaks the answer in one go", file=sys.stderr, flush=True)
            return
        new = prose[len(st["raw"]):]
        st["raw"] = prose
        say, st["pending"], spent = stream_pieces(st["pending"], new, st["chars"], st["n"])
        st["n"] += len(say)
        st["chars"] += sum(map(len, say))
        st["spent"] = spent
        for s in say:
            if st["gen"] is None:                                                       # the first words: the gate is up before any audio can reach a mic
                self._tts_gen += 1
                st["gen"] = self._tts_gen
                self._tts_busy = True
                self._gate_shown = False
            st["q"].put(("say", s))

    def _stream_end(self, st, run_status, final_text):
        """The finished answer rides the same lane: the sentences the ticks have not said (the
        budget remainder, the unfinished last sentence) go out, then the wait — the gate lifts on
        {"spoken"} + TTS_GRACE exactly like a plain say.  False when nothing was said or the run
        ended off-script (interrupted/timeout/…): the caller's plain say covers it, and a cut
        answer stays cut ({"stop"} — nothing of it remains queued).  A SPOKEN line is not appended:
        it carries the same result the streamed sentences already said."""
        try:
            while True:
                kind, gen = st["out"].get_nowait()
                if kind == "dead":
                    st["dead"] = True
                    if gen is not None and gen == self._tts_gen:
                        self._tts_busy = False
                    print("panel: answer stream lost the voice daemon — the finish speaks the answer in one go", file=sys.stderr, flush=True)
        except queue.Empty:
            pass
        if st["dead"] or st["gen"] is None:
            st["q"].put(("close", ""))
            return False                                                                # never spoke (no daemon, or no sentence landed): the plain say covers it
        if run_status not in ("done", "fail", "answer"):
            st["q"].put(("close", ""))
            self._voice_send({"stop": 1}, spawn=False)                                  # the answer was cut short: nothing of it stays queued
            return False
        raw = st["raw"].rstrip()
        if raw.endswith("»"):                                                           # the event closed between the last tick and the finish: the closers are structure
            raw = raw[:-1].rstrip()
            if raw.endswith('"'):
                raw = raw[:-1].rstrip()
        final = final_text.strip()
        if not raw or not final.startswith(raw):
            print(f"panel: answer stream desync at the finish ({raw[:40]!r} vs {final[:40]!r}) — the plain say covers it", file=sys.stderr, flush=True)
            st["q"].put(("close", ""))
            return False
        outs, tail, _ = stream_pieces(st["pending"], final[len(raw):], st["chars"], st["n"])
        if st["n"] + len(outs) < 1 and tail.strip():
            outs.append(tail.strip())                                                   # the unfinished first sentence: to_speech reads it too
        st["q"].put(("final", " ".join(outs)))
        return True

    def _speak_prompt(self):
        """The question is written by the LLM — a very short summary of the command in its own
        language — and spoken through _speak, so the mics stay deaf until the playback is truly
        done: the question ends with a confirm-and-execute ask, and the open mic must never hear
        it as the answer.  CONFIRM_PROMPT is the fallback when the server is unreachable."""
        pend = self._pending
        if pend is None:
            return                                                                                      # the window ended before the summary was ready
        line = _llm(SUMMARY_SYSTEM, f"command: {pend.get('task', '')}", max_tokens=80, timeout=3, temp=0.3)
        if not line or self._pending is None:
            line = CONFIRM_PROMPT
        if self._pending is None:
            return                                                                                      # …or while it was being written
        self._pending["prompt"] = line
        self._speak(line, then=("confirm_ready",), spawn=False)                              # never spawn for the question: a daemon that is still warming would speak it into the open mic a minute later

    def _confirm_mic_open(self):
        if not self._pending or self.busy:
            return
        self._confirm_mic = True
        self._dict_gated = False
        self.dictation = listen.Dictation(self.uiq.put)
        self.listening = True
        self._listen_refresh()
        self.set_status("Say「确认」to execute —「取消」cancels,「等一下」keeps talking", self.GREEN)
        self.dictation.start()

    def _confirm_check(self, text):
        """One piece of the confirmation window: it joins the answer so far, the deadline moves out,
        and the fixed words decide instantly — CANCEL, RESUME (a mistrigger: the dictation goes back
        on), or EXECUTE.  The words are matched on the new piece alone; everything seeded before the
        mic opened (the question's echo) can never re-fire an answer."""
        self._confirm_seen += text
        self._extend_confirm_window()
        word = self._confirm_word(text)
        if word is None:
            return
        print(f"panel: confirmation window heard 「{word}」 in 「{text.strip()[:60]}」", file=sys.stderr, flush=True)
        if word in CANCEL_WORDS:
            self._confirm_end("Cancelled — the task stays in the box", self.MUTED)
        elif word in CONFIRM_RESUME_WORDS:
            self._confirm_resume()
        else:
            self._confirm_yes()                                                       # a CONFIRM word: run the armed task now

    def _confirm_word(self, text):
        """The fixed word of this piece that decides the answer: CANCEL first (「不确认」 must not
        confirm through the 「确认」 inside it), then the resume words (「等一下,我还没说完」), then
        CONFIRM.  None while the piece carries no word."""
        for w in CANCEL_WORDS + CONFIRM_RESUME_WORDS + CONFIRM_WORDS:
            if self._hit_word(text, (w,)):
                return w
        return None

    def _confirm_resume(self):
        """The trigger was a mistrigger: the dictation goes back on, seeded with the words already
        spoken (the cleaned task), so the sentence can continue; the box keeps the task until Send.
        The seeded words are marked as already-spoken: pieces and the final joined text are judged
        from the words AFTER the seed, so a task that itself contains 「发送」 cannot re-trigger the
        moment the mic reopens."""
        seen = (self._pending or {}).get("task", "")
        self._confirm_end()
        self._dict_seen = seen
        self._dict_seed = seen
        self._dict_gated = False
        self._dict_resume = True
        self._set_input(seen)
        self.dictation = listen.Dictation(self.uiq.put)
        self.listening = True
        self._listen_refresh()
        self.set_status("Continuing — speak on; the task stays in the box until you send it", self.GREEN)
        self.dictation.start()

    def _confirm_yes(self):
        trig = (self._pending or {}).get("trigger", "?")
        self._confirm_end()                                                       # close the window, silently
        self.on_send(note=f"Confirmed「{trig}」— executing  (Stop to cancel)")

    def _confirm_timeout(self):
        self._confirm_after = None
        if self._pending:
            print("panel: confirmation window closed — no word heard; the task stays in the box", file=sys.stderr, flush=True)
            self._confirm_end("No confirmation heard — the task stays in the box; Send or Enter to run", self.ORANGE)

    def _confirm_end(self, msg=None, color=None):
        """Close the confirmation window however it ended.  The task stays in the box (the caller may
        send it right after — _confirm_yes); a prompt still playing is cut."""
        if self._confirm_after:
            try:
                self.root.after_cancel(self._confirm_after)
            except Exception:
                pass
            self._confirm_after = None
        self._pending = None
        self._confirm_seen = ""
        self._voice_send({"stop": 1}, spawn=False)                      # cut a prompt that is still playing
        if self._confirm_mic and self.dictation:
            try:
                self.dictation.cancel()                                           # no final: it would be stray anyway
            except Exception:
                pass
        self._confirm_mic = False
        self.listening = False
        self._listen_refresh()
        if msg:
            self.set_status(msg, color or self.MUTED, 8)

    def _start_stop_mic(self):
        """The mic stays open while a task runs, hearing only stop/resume words: nothing it hears goes
        into the box.  A dead ASR ends the listening quietly — the task runs on either way."""
        self._stop_mic = listen.Dictation(self.uiq.put)
        self._dict_gated = False
        self.dictation = self._stop_mic
        self.listening = True
        self._listen_refresh()
        self._stop_mic.start()

    def _stop_listening(self):
        """Close the task's stop-word mic; a final that still arrives is stray by then."""
        mic, self._stop_mic = self._stop_mic, None
        if mic is not None:
            try:
                mic.cancel()
            except Exception:
                pass
            self.listening = False
        self._listen_refresh()

    def _on_stop_word(self, text):
        """One piece of the task's open mic: fixed words, matched the instant they arrive — STOP ends
        a held task, PAUSE holds a running one, RESUME frees a held one; a word for the state the
        task does not hold is ignored (the echo of 已暂停 is one).  The mic types nothing into the
        box."""
        run = self.run_ref
        if run is None or not text.strip():
            return
        held = bool(getattr(run, "paused", False)) or run.stop_word.is_set()
        end = self._hit_word(text, STOP_TASK_WORDS)
        if end and held:
            self._stop_task_now()
            return
        pause = self._hit_word(text, PAUSE_WORDS)
        if pause and not held:
            self._pause_now(run)
            return
        resume = self._hit_word(text, RESUME_WORDS)
        if resume and held:
            self._resume_now(run)

    def _stop_task_now(self):
        """End a held task for good: the stop mic goes away and the run is torn down the same way
        the Stop button does it (finish + hands.drop); on_finished clears the rest."""
        if self._stop_mic is not None:
            try:
                self._stop_mic.cancel()
            except Exception:
                pass
            self._stop_mic = None
        self.stop_task(quiet=True)
        self.set_status("Task cancelled — say a task to start a new one", self.MUTED, 6)

    def _pause_now(self, run):
        """Freeze the task where it is (the run holds at its next checkpoint, never killed);
        已暂停 is spoken, the mic keeps listening for resume words."""
        run.stop_word.set()
        self.set_status("Paused — say「继续」to resume,「取消」to cancel", self.ORANGE, 6)
        self._speak(PAUSE_SAY, spawn=False)

    def _resume_now(self, run):
        """Let the held task run on (the run clears both events and resyncs the screen itself)."""
        run.pause_rel.set()
        self.set_status("Resumed", self.GREEN, 4)

    def _dict_box(self):
        """The box's text right now, read from the widget itself — not the cached _input_buf.
        A user edit lands in the widget immediately, while the <<Modified>> event that refreshes
        _input_buf is only delivered on a later turn of the event loop; a dictation frame drained
        by poll() in between would see the stale cache and mistake the box for untouched.  The
        widget is the single source of truth: whatever it holds is what the user sees (and edited).
        The reference is left untouched here — the caller compares against the PREVIOUS frame's
        reference, and refreshes it only after deciding."""
        canon = self._raw_text()
        if canon != self._input_buf:
            self._input_buf = canon                                                         # keep the cache in step (Send reads the widget anyway)
        return canon

    def _on_dictate(self, sub, text=""):
        if sub == "start":
            self._last = ""                                                                       # the server's newest transcript, piece or replace alike
            self._dict_rendered = None
            self._dict_seen = ""
            return
        if not self.listening:
            return                                                                          # stray messages from a cancelled dictation
        if sub == "replace":
            prev_last = getattr(self, "_last", "")                                             # the transcript before this frame: pieces AND replaces feed it, so it is never stale
            self._last = text
            # The new tail is measured against prev_last — not against the previous replace frame.
            # listen.py turns almost every server frame into a piece, so the last replace is usually
            # stale (often empty): measuring against it made delta the WHOLE transcript, and the
            # trigger scan below re-fired on words already spoken (a pass-2 correction re-armed the
            # task) while off went negative after a hand-edit (the armed task lost its middle).
            # A true correction to earlier words has no clean tail: delta stays empty, nothing re-fires.
            delta = text[len(prev_last):] if text.startswith(prev_last) else ""
            if self._tts_busy:
                self._dict_gated = True
                if not self._gate_shown:
                    self._gate_shown = True
                    self.set_status("🔊 Speaking — the mic listens again once the playback is done", self.MUTED, 6)
                return
            if self._stop_mic is not None:
                self._on_stop_word(delta)
                return
            if self._confirm_mic:
                self._confirm_check(delta)
                return
            seed = self._dict_seed if self._dict_resume else ""
            box = self._dict_box()                                                             # the widget, read now: the user's edits land in it at once
            if getattr(self, "_dict_rendered", None) is not None and box != self._dict_rendered:
                # The user edited the box mid-dictation (deleted words, or cleared it): their text is
                # what they want to see.  The server's transcript is the whole session — it still
                # carries the words they deleted, so re-rendering from it would bring them all back.
                # Keep their text; append only the new tail the server transcribed since the last frame.
                self._dict_seen = box + delta
            else:
                self._dict_seen = seed + text
            self._set_input(self._dict_seen)
            self._dict_rendered = self._dict_seen
            if not delta.strip() or self.busy or self._pending:
                return
            m = AUTO_SEND_TRIGGERS.search(delta)
            if m:
                off = len(self._dict_seen) - len(delta)
                self._arm_task(m.group(0), self._seam(self._dict_seen[:off + m.start()], self._dict_seen[off + m.end():]))
            return
        if self._tts_busy and sub == "piece":
            self._dict_gated = True                                                         # the server still transcribed it into the session's joined text
            if not self._gate_shown:
                self._gate_shown = True
                self.set_status("🔊 Speaking — the mic listens again once the playback is done", self.MUTED, 6)
            return                                                                          # the panel's own voice is on the air: anything heard now is its echo, never a command
        if self._stop_mic is not None:                                                      # the task's own mic: stop/resume words only, nothing into the box
            if sub == "piece":
                self._on_stop_word(text)
            elif sub == "final":                                                            # a stalled stream ended the session: reopen while the task runs
                self._stop_mic = None
                if self.busy and self._stop_restarts < 3:
                    self._stop_restarts += 1
                    self._start_stop_mic()
                else:
                    self.listening = False
                    self._listen_refresh()
            elif sub == "gone":                                                             # the ASR is unavailable: voice control ends, the task runs on
                self._stop_mic = None
                self.listening = False
                self._listen_refresh()
                if self.busy:
                    self.set_status("Voice control ended — ASR unavailable; the task runs on, Stop still works", self.ORANGE, 10)
            return
        if sub == "piece":
            if self._confirm_mic:
                self._confirm_check(text)                                                    # the window is open: this piece is the answer, not new text
                return
            self._last = getattr(self, "_last", "") + text                                    # the server's transcript grew by this tail
            box = self._dict_box()
            if getattr(self, "_dict_rendered", None) is not None and box != self._dict_rendered:
                self._dict_seen = box                                                         # the user edited the box: their text wins, deleted words stay deleted
            self._dict_seen += text
            self._set_input(self._dict_seen)                                                # the box follows the dictation live
            self._dict_rendered = self._dict_seen
            if not text.strip() or self.busy or self._pending:
                return
            m = AUTO_SEND_TRIGGERS.search(text) if text.strip() else None            # the NEW piece carries the signal: the accumulated/seeded text can never re-fire
            if m:
                # the task is the whole dictation with THIS trigger word removed: words dictated in
                # earlier pieces (and the seed of a continued dictation) are kept, so a trigger
                # spoken alone still arms what was said before it
                off = len(self._dict_seen) - len(text)
                self._arm_task(m.group(0), self._seam(self._dict_seen[:off + m.start()], self._dict_seen[off + m.end():]))
            return
        gated = sub == "final" and (self._tts_busy or self._dict_gated)
        if gated:
            text = ""                                                                        # the session overlapped the panel's voice: the server's joined text carries its echo, so it is not an answer
        self._dict_gated = False
        self.listening = False
        was_confirm = self._confirm_mic
        self._confirm_mic = False
        self._listen_refresh()
        if sub == "gone":
            if self._pending:
                self._confirm_end("The confirmation mic failed — the task stays in the box; Send to run", self.ORANGE)
                return
            self._show_placeholder()
            self.set_status("Speech recognition unavailable — asr/x2/funasr_server.py not running", self.ORANGE, 10)
            return
        if was_confirm:
            if self._pending:                                                       # the window ended (⏹, session closed) with no answer
                self._confirm_end("Confirmation ended — the task stays in the box; Send or Enter to run", self.ORANGE)
            return
        text = text.strip()
        box = self._dict_box()
        if getattr(self, "_dict_rendered", None) is not None and box != self._dict_rendered:
            text = box.strip()                                                               # the user edited the box: their text wins, deleted words stay deleted
        if len(text) < 2:
            self._show_placeholder()
            self.set_status("The panel was speaking — nothing heard; say it again once it is done" if gated
                            else "Heard nothing — click the mic and speak", self.ORANGE, 8)
            return
        self._dict_seen = text                                                               # the server's joined text is authoritative, even if a piece was lost
        self._set_input(text)
        self._dict_rendered = self._dict_seen
        if not self.busy and not self._pending:
            new = text[len(self._dict_seed):] if self._dict_resume and text.startswith(self._dict_seed) else text
            m = AUTO_SEND_TRIGGERS.search(new)                                             # ⏹ before the last flush: the joined text may still carry the word — but only the words after the seed of a continued dictation
            if m:
                off = len(text) - len(new)
                self._arm_task(m.group(0), self._seam(text[:off + m.start()], text[off + m.end():]))
                return
        self.set_status("Transcribed — edit if you like, then Send or Enter", self.GREEN, 10)

    def startup_check(self):
        relay = read_endpoint()
        if relay:
            self.set_status(f"Ready — server {relay}", self.MUTED)
        else:
            self.set_status("Server not running — start it with start.sh", self.ORANGE)

    def quit(self):
        self.stop_task(quiet=True)
        if self.escape:
            self.escape.cancel()
            self.escape = None
        if self.listening and self.dictation:
            self.dictation.cancel()                                                         # the mic goes quiet with the panel
            self.listening = False
        self._stop_mic = None
        if os.name == "nt" or VOICE_SOCK.exists():
            self._voice_send({"quit": 1}, spawn=False)                                     # take the voice daemon down with the panel
        try:
            self.root.destroy()
        except Exception:
            pass

    # ---- status
    def set_status(self, text, color=None, clear_after=None):
        if self.clear_after:
            self.root.after_cancel(self.clear_after)
            self.clear_after = None
        if len(text) > MAX_STATUS_CHARS:
            text = text[:MAX_STATUS_CHARS - 1].rstrip() + "…"
        self.status.configure(text=text, fg=color or self.MUTED)
        self._relayout()
        if clear_after:
            self.clear_after = self.root.after(int(clear_after * 1000), self.clear_status)

    def clear_status(self):
        self.clear_after = None
        if self.busy:
            return
        relay = read_endpoint()
        self.status.configure(text=f"Ready — server {relay}" if relay else "Ready — type a task",
                              fg=self.MUTED)
        self._relayout()

    def _tick(self):
        if not self.busy:
            return
        run = self.run_ref
        if run is not None and (getattr(run, "paused", False) or run.stop_word.is_set()):
            self.set_status("⏸ Paused — say「继续」to resume, or「取消/算了」to end the task", self.GREEN)
        else:
            sec = time.perf_counter() - self.task_start
            self.set_status(f"Working…  {sec:,.0f} s   (Stop to cancel)", self.BLUE)
        self.tick_after = self.root.after(500, self._tick)

    # ---- task flow
    def on_send(self, note=None):
        if self.busy:
            return
        if self._pending:
            self._confirm_end()                                                     # a manual Send is an answer too: the window closes with it
        if self.listening and self.dictation:
            self.dictation.stop()                                                            # sending ends the dictation: the mic must not type into a running task
            self.listening = False
            self._listen_refresh()
        task = self._input_text().strip()
        if not task:
            return
        self._voice_send({"stop": 1}, spawn=False)                                          # a new task cuts off the last answer, mid-sentence
        self._set_input("")
        relay = read_endpoint()
        if not relay:
            self._show_placeholder()
            self.set_status("Server not running — start it with ~/ninfer/ninfer-shim/start.sh", self.ORANGE, 12)
            return
        if not os.environ.get("LIVE_KEY"):
            self.give_back_keys()
            self._show_placeholder()
            self.set_status("No live key file", self.ORANGE, 12)
            return

        self.busy = True
        self.cancel_requested = False
        self.run_ref = None
        self.task_start = time.perf_counter()
        self.entry.configure(state="disabled")
        self.send_btn.configure(text="Stop", command=self.stop_task,
                                bg="#4a2226", fg="#ffd7d7", activebackground="#633036")
        self.set_status(note or "Working…  (Stop to cancel)", self.BLUE)
        self._relayout()
        self._tick()

        # Save the clean desktop behind the panel, then let the panel stay visible (masked in frames).
        self.root.update_idletasks()
        rect = self.rect()
        x, y, w, h = (int(v) for v in rect)
        self.root.withdraw()
        resume = self.resume_dir
        self.resume_dir = None
        self.root.after(180, lambda: self._begin_task(task, relay, (x, y, w, h), resume))

    def _capture_patch(self, rect):
        x, y, w, h = rect
        try:
            import mss
            with mss.MSS(display=self.display) as g:
                shot = g.grab({"left": x, "top": y, "width": w, "height": h})
                return Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
        except Exception:
            return None

    def _begin_task(self, task, relay, rect, resume=None):
        patch = self._capture_patch(rect)
        self.root.geometry(f"{WIDTH}x{self.panel_h}+{self.px}+{self.py}")
        self.root.deiconify()
        self.root.lift()
        self.root.attributes("-topmost", True)
        self._relayout()
        self.give_back_keys()
        threading.Thread(target=self.worker, args=(task, relay, patch, rect, resume),
                         daemon=True, name="panel-task").start()
        self.root.after(50, self.poll)
        self._stop_restarts = 0                                                          # the stop-word mic opens with the task and closes with it
        self._start_stop_mic()

    def start_escape(self):
        if self.escape:
            self.escape.cancel()
        self.escape = EscapeGrab(lambda: self.uiq.put(("stop",)))
        self.escape.start()

    def stop_escape(self):
        if self.escape:
            self.escape.cancel()
            self.escape = None

    def worker(self, task, relay, patch, rect, resume=None):
        out = None
        try:
            out = ROOT / "site/panel" / f"{time.strftime('%Y%m%d-%H%M%S')}-{cli.slug(task)}"
            out.mkdir(parents=True, exist_ok=True)
            desk = PanelDesk(self.display, (IMG_W, IMG_H), patch, rect)

            x0, y0, w, h = rect
            def inside(p):
                return x0 <= p[0] < x0 + w and y0 <= p[1] < y0 + h

            hands = PanelHands(desk, cmd="ctrl", typing_ms=10.0,
                               inside_fn=inside, passthrough_fn=self._set_passthrough)
            a = SimpleNamespace(frames="changed")
            run = cli.Run(a, task, out, desk, hands)
            if resume:
                run.resume_from = resume                                                # (goes into run.json: the report says this run continued that one)
            with self.run_lock:
                self.run_ref = run
                cancelled = self.cancel_requested
            self._stream = None                                                      # a fresh run gets a fresh streaming lane (the previous one was consumed at its finish)
            self._stream_failed = False
            if cancelled:
                run.finish("interrupted")
            # Tell the server this is the Linux desktop it is looking at, not the "a Mac" default.
            options = {"machine": "an Ubuntu Linux computer"}
            if resume:
                options["resume"] = resume                                              # (seed the history from the earlier run; the session does it before its first turn)
            r = run.go(relay, options, TIMEOUT)
            self.uiq.put(("finished", r, out))
        except Exception:
            err = traceback.format_exc()
            try:
                if out:
                    (out / "error.log").write_text(err)
            except Exception:
                pass
            print(err, file=sys.stderr, flush=True)
            self.uiq.put(("error", str(err).splitlines()[-1] if err.strip() else "error", out))

    def stop_task(self, quiet=False):
        if not self.busy:
            return
        if not quiet:
            self.set_status("Stopping…", self.ORANGE)
        self._voice_send({"stop": 1}, spawn=False)                                          # silence whatever the last answer was reading
        self.cancel_requested = True
        with self.run_lock:
            run = self.run_ref
        if run is not None:
            try:
                run.finish("interrupted")
            except Exception:
                pass
            try:
                if getattr(run, "hands", None):
                    run.hands.drop()
            except Exception:
                pass

    def poll(self):
        try:
            while True:
                msg = self.uiq.get_nowait()
                kind = msg[0]
                if kind == "stop":
                    self.stop_task()
                elif kind == "finished":
                    self.on_finished(msg[1], msg[2])
                elif kind == "error":
                    self.on_error(msg[1], msg[2])
                elif kind == "dictate":
                    self._on_dictate(msg[1], msg[2] if len(msg) > 2 else "")
                elif kind == "confirm_ready":
                    self._confirm_mic_open()                                        # the prompt finished playing: open the mic for the answer
        except queue.Empty:
            pass
        self._stream_poll()
        self._poll_thinking()
        if self.root.winfo_exists():
            self.root.after(50, self.poll)

    def _poll_thinking(self):
        """The thinking-token count of the running task (the server sends it with every increment)."""
        n = -1
        run = self.run_ref
        if run is not None:
            acts = getattr(run, "acts", None)
            if acts:
                last = acts[max(acts)]                               # (Run.acts is keyed by action number)
                if not last.get("final"):                             # (only while an answer is still streaming)
                    n = int(getattr(run, "thinking", 0) or 0)
        if n != self._think_shown:
            self._think_shown = n
            self.think.configure(text=f"🧠 thinking… {n} tokens" if n > 0 else "")

    def on_finished(self, r, out):
        self.busy = False
        self.run_ref = None
        self._stop_listening()                                                            # the task's stop-word mic closes with it
        self._poll_thinking()
        self.stop_escape()
        if self.tick_after:
            try:
                self.root.after_cancel(self.tick_after)
            except Exception:
                pass
            self.tick_after = None
        self._enable_entry()
        st, text = r.get("status"), r.get("text") or ""
        spoken = voice.to_speech(text) if text.strip() else ""
        text = voice.strip_spoken(text)                                             # the screen shows the answer; the SPOKEN line is for the ear
        if st == "done":
            msg, color = ("✓ " + (text or "Done")), self.GREEN
        elif st == "fail":
            msg, color = ("✗ " + (text or "Could not do it")), self.ORANGE
        elif st == "interrupted":
            msg, color = "Stopped", self.ORANGE
        elif st == "timeout":
            msg, color = ("! Timed out" + (" — " + text if text else "")), self.ORANGE
        elif st == "no server":
            msg, color = ("! Server unreachable" + (" — " + text if text else "")), self.ORANGE
        else:
            msg, color = ("! " + st + (" — " + text if text else "")), self.ORANGE
        # Keep the finished run's outcome on the status line (no auto-clear) so the last
        # result stays visible; the next task's "Working…" replaces it.
        self.set_status(msg, color)
        stream, self._stream = self._stream, None
        streamed = False
        if stream is not None:
            if self.voice_on:
                streamed = self._stream_end(stream, st, text)                    # the tail of the answer as it was written rides the same lane; the gate lifts on its {"spoken"}
            else:
                stream["q"].put(("close", ""))                                    # voice turned off mid-run: the lane goes quiet and the gate comes down
                if stream["gen"] is not None and stream["gen"] == self._tts_gen:
                    self._tts_busy = False
        if self.voice_on:
            said = spoken or ("Done" if st == "done" else "")
            if said and not streamed:
                self._speak(said)                                                            # read the short spoken line, not the whole screen answer — tracked, so every mic stays deaf until the playback is done and the answer's own「执行/发送」words can never trigger a task
        if out:
            print(f"panel: {st} {text!r} -> {out}/index.html", flush=True)

    def on_error(self, text, out):
        self.busy = False
        self.run_ref = None
        stream, self._stream = self._stream, None
        if stream is not None:
            stream["q"].put(("close", ""))
            if stream["gen"] is not None and stream["gen"] == self._tts_gen:
                self._tts_busy = False
        self._stop_listening()
        self.stop_escape()
        if self.tick_after:
            try:
                self.root.after_cancel(self.tick_after)
            except Exception:
                pass
            self.tick_after = None
        self._enable_entry()
        self.set_status("! Error — " + text, self.ORANGE, 20)

    def _enable_entry(self):
        self.entry.configure(state="normal")
        self.send_btn.configure(text="Send", command=self.on_send,
                                bg=self.FIELD, fg=self.TEXT, activebackground="#2c3444")
        self._set_input("")
        self.placeholder = False
        self._show_placeholder()
        self._relayout()

    def run(self):
        self.root.mainloop()


def main():
    if not os.environ.get("DISPLAY"):
        os.environ["DISPLAY"] = ":0"
    p = Panel()
    p.run()


if __name__ == "__main__":
    main()
