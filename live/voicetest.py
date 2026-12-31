"""Voice-control tests for the panel's fixed-word command flow: trigger (execute) → confirm →
pause → resume/end.  No LLM sits in the command path — every word match is answered synchronously.

The panel side runs the REAL methods: they are extracted from live/panel.py by AST (no copy of the
logic can drift) and driven on a fake panel with recorders.  The one LLM touchpoint left is the
confirm question's spoken summary (_speak_prompt), tested with a fake _llm.  The cli side drives
the REAL Run.play loop on a stubbed desktop/hands/link and checks the pause checkpoint: freeze,
held time excluded, resume, stop-while-frozen, and a resume that arrives before the freeze.

python live/voicetest.py   ->  one line per case, then a summary; exit 0 when all pass."""
import ast
import queue
import re
import socket
import sys
import threading
import time
import types
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "ril")]

PANEL = (HERE / "panel.py").read_text()
TREE = ast.parse(PANEL)

PASSED, FAILED = [], []


def check(name, ok, detail=""):
    (PASSED if ok else FAILED).append(name)
    print(f"  {'✓' if ok else '✗'} {name}" + (f"  — {detail}" if detail and not ok else ""), flush=True)


# ---------------------------------------------------------------- the real code, extracted
WANT_CONSTS = {"AUTO_SEND_TRIGGERS", "CONFIRM_PROMPT", "CONFIRM_WORDS", "CANCEL_WORDS",
               "CONFIRM_RESUME_WORDS", "CONFIRM_WINDOW", "TTS_GRACE", "PAUSE_WORDS", "RESUME_WORDS",
               "STOP_TASK_WORDS", "PAUSE_SAY", "NINFER_URL", "NINFER_MODEL", "SUMMARY_SYSTEM"}
WANT_METHODS = {"_hit_word", "_auto_send_hit", "_seam", "_arm_task", "_on_stop_word", "_on_dictate",
                "_dict_box", "_start_stop_mic", "_stop_listening", "_tick", "_escape_key", "_extend_confirm_window",
                "_speak", "_speak_prompt", "_confirm_check", "_confirm_word", "_confirm_resume",
                "_confirm_timeout", "_pause_now", "_resume_now", "_stop_task_now"}


def extracted():
    import json
    import os
    ns = {"re": re, "time": time, "os": os, "sys": sys, "json": json, "threading": threading, "socket": socket,
          "Path": Path, "listen": None,                            # listen/_llm are swapped for fakes below
          "VOICE_SOCK": Path("/nonexistent/voice.sock")}           # the socket dies fast: _speak takes its fallback lane
    for node in TREE.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") in WANT_CONSTS for t in node.targets):
            exec(compile(ast.Module(body=[node], type_ignores=[]), "<panel-const>", "exec"), ns)
        if isinstance(node, ast.FunctionDef) and node.name == "_llm":
            exec(compile(ast.Module(body=[node], type_ignores=[]), "<panel-fn>", "exec"), ns)
    cls = next(n for n in TREE.body if isinstance(n, ast.ClassDef) and n.name == "Panel")
    for node in cls.body:
        if isinstance(node, ast.FunctionDef) and node.name in WANT_METHODS:
            exec(compile(ast.Module(body=[node], type_ignores=[]), "<panel-method>", "exec"), ns)
    missing = (WANT_CONSTS | WANT_METHODS | {"_llm"}) - set(ns)
    if missing:
        raise SystemExit(f"voicetest: panel.py no longer defines {sorted(missing)} — update this test")
    return ns


class FakeDictation:
    instances = []

    def __init__(self, put, source=None):
        self.put, self.started, self.canceled, self.stopped = put, False, False, False
        FakeDictation.instances.append(self)

    def start(self): self.started = True
    def stop(self): self.stopped = True
    def cancel(self): self.canceled = True


class FakeRun:
    def __init__(self):
        self.stop_word = threading.Event()
        self.pause_rel = threading.Event()
        self.paused = False


def fake_panel(ns, busy=False):
    """A panel with recorders; the extracted real methods bound to it."""
    p = SimpleNamespace()
    p.busy, p.listening = busy, False
    p._stop_mic, p._stop_restarts = None, 0
    p._confirm_mic, p._pending, p._dict_seen = False, None, ""
    p._dict_rendered = None           # mirrors panel.py: the box text dictation last rendered
    p._dict_seed, p._dict_resume = "", False
    p._tts_busy, p._tts_gen, p._gate_shown, p._dict_gated = False, 0, False, False
    p._confirm_seen = ""
    p._confirm_after = None
    p.run_ref, p.task_start, p.tick_after, p.clear_after = None, time.perf_counter(), None, None
    p.uiq = queue.Queue()
    p.ORANGE = p.GREEN = p.BLUE = p.MUTED = p.RED = "#000000"          # the status colors, unused here
    p.statuses, p.voices, p.inputs, p.stops = [], [], [], []
    p.after_calls, p.after_cancels = [], []
    p.set_status = lambda text, color=None, clear_after=None: p.statuses.append(text)
    p._voice_send = lambda payload, spawn=True: p.voices.append(payload)
    p._set_input = lambda t: (setattr(p, "_widget", t or ""), setattr(p, "_input_buf", t or ""), p.inputs.append(t))
    p._input_buf = ""
    p._widget = ""                    # the simulated entry widget: _raw_text reads it, so a test can
    p._raw_text = lambda: p._widget   # simulate a user edit that the <<Modified>> cache has not caught up with
    p._listen_refresh = lambda: None
    p._show_placeholder = lambda: None
    p._ask_confirm = lambda trig, task: p.stops.append(("ask_confirm", trig, task))
    p._confirm_end = lambda msg=None, color=None: p.stops.append(("confirm_end", msg))
    p._confirm_yes = lambda: p.stops.append(("confirm_yes",))
    p.stop_task = lambda quiet=False: p.stops.append(("stop_task", quiet))
    p.root = SimpleNamespace(
        after=lambda ms, fn: (p.after_calls.append((ms, fn)), len(p.after_calls))[1],
        after_cancel=lambda i: p.after_cancels.append(i))
    for name in WANT_METHODS:
        setattr(p, name, types.MethodType(ns[name], p))
    return p


class LLM:
    """The fake _llm: the confirm question's summary replies, and every call it saw."""
    def __init__(self, ns):
        self.replies, self.calls = [], []
        ns["_llm"] = self

    def __call__(self, system, user, **kw):
        self.calls.append((system, user))
        return self.replies.pop(0) if self.replies else None


def wait_msg(p, kind, timeout=3.0):
    """Wait for one specific uiq message — _speak's lane is async."""
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        try:
            msg = p.uiq.get_nowait()
            if msg[0] == kind:
                return msg
        except queue.Empty:
            time.sleep(0.02)
    return None


def wait_gate(p, timeout=3.0):
    """Wait for the voice gate to come down: with the socket dead, _speak's fallback lane lands
    in milliseconds — but it lands on a thread, and the next assertion must not race it."""
    t0 = time.perf_counter()
    while p._tts_busy and time.perf_counter() - t0 < timeout:
        time.sleep(0.01)
    return not p._tts_busy


def panel_tests():
    print("panel.py — real methods on a fake panel (fixed-word lanes)")
    ns = extracted()
    ns["listen"] = SimpleNamespace(Dictation=FakeDictation)      # resolved at call time
    p = fake_panel(ns)
    llm = LLM(ns)                                                # only _speak_prompt consults it

    # --- the word lists: ASCII needs boundaries, Chinese matches anywhere
    check("hit: stop word", p._hit_word("please stop now", ns["PAUSE_WORDS"]) == "stop")
    check("hit: 停一下 (via 停)", p._hit_word("好,停一下", ns["PAUSE_WORDS"]) is not None)
    check("hit: 暂停 (via 停)", p._hit_word("先暂停", ns["PAUSE_WORDS"]) is not None)
    check("no hit: 'stopped' is not 'stop'", p._hit_word("stopped it", ns["PAUSE_WORDS"]) is None)
    check("no hit: unrelated chatter", p._hit_word("打开一个文件夹", ns["PAUSE_WORDS"]) is None)
    check("hit: 继续吧 resume", p._hit_word("继续吧", ns["RESUME_WORDS"]) == "继续")
    check("hit: 接着做 resume", p._hit_word("接着做", ns["RESUME_WORDS"]) is not None)
    check("no hit: 'know' is not 'no'", p._hit_word("i know", ns["CANCEL_WORDS"]) is None)

    # --- the confirm window: one word per piece decides, instantly (cancel before confirm)
    p.busy, p.listening, p._stop_mic = False, True, None
    p._pending = {"trigger": "发送", "task": "整理桌面"}
    p._confirm_mic, p.stops, p._confirm_seen = True, [], ""
    p._on_dictate("piece", "确认")
    check("confirm: 确认 executes", any(s[0] == "confirm_yes" for s in p.stops), f"{p.stops}")
    check("confirm: the piece extended the window",
          any(ms == ns["CONFIRM_WINDOW"] for ms, _ in p.after_calls))

    p._pending, p.stops, p._confirm_seen = {"trigger": "发送", "task": "整理桌面"}, [], ""
    FakeDictation.instances.clear()
    p._on_dictate("piece", "不是,我还没说完")                       # 不是 cancels before 没说完 could resume
    check("confirm: a cancel word ends the window", any(s[0] == "confirm_end" for s in p.stops), f"{p.stops}")

    p._pending, p.stops, p._confirm_seen = {"trigger": "发送", "task": "整理桌面"}, [], ""
    FakeDictation.instances.clear()
    p._on_dictate("piece", "等一下,我还没说完")                     # no cancel word: the resume words reopen the dictation
    mic = FakeDictation.instances[-1] if FakeDictation.instances else None
    check("confirm: 等一下 (mistrigger) reopens the dictation",
          any(s[0] == "confirm_end" for s in p.stops) and mic is not None and mic.started)
    check("confirm: RESUME keeps the cleaned task in the box and listening",
          "整理桌面" in p.inputs and p.listening)

    p._pending, p.stops, p._confirm_seen = {"trigger": "发送", "task": "x"}, [], ""
    p._on_dictate("piece", "算了不用了")
    check("confirm: 算了 cancels, the task stays in the box", any(s[0] == "confirm_end" for s in p.stops))

    p._pending, p.stops, p._confirm_seen = {"trigger": "发送", "task": "x"}, [], ""
    p._on_dictate("piece", "不确认")
    check("confirm: 不确认 cancels (not confirms through the 确认 inside)",
          any(s[0] == "confirm_end" for s in p.stops), f"{p.stops}")

    p._pending, p.stops, p._confirm_seen = {"trigger": "发送", "task": "x"}, [], ""
    n_before = len(p.stops)
    p._on_dictate("piece", "嗯嗯")
    check("confirm: filler waits — nothing decided", len(p.stops) == n_before and p._pending is not None)

    # --- the dictation's trigger lane: the word IS the decision, the moment it is heard
    p.busy, p.listening, p._stop_mic, p._confirm_mic = False, True, None, False
    p._pending = None
    p._dict_seen, p._dict_seed, p._dict_resume = "", "", False
    p.stops, p.inputs = [], []
    p._on_dictate("piece", "帮我把桌面整理干净,发送")
    check("trigger: 发送 arms the confirm window with the cleaned task",
          any(s[0] == "ask_confirm" and s[1] == "发送" and s[2] == "帮我把桌面整理干净" for s in p.stops),
          f"{p.stops}")
    check("trigger: the raw dictation still typed into the box",
          any("发送" in t for t in p.inputs), f"{p.inputs}")

    p.stops, p._dict_seen, p.inputs = [], "", []
    p._on_dictate("piece", "帮我整理桌面")
    check("trigger: no word keeps listening, the box keeps the words",
          not any(s[0] == "ask_confirm" for s in p.stops) and p.inputs and "帮我整理桌面" in p.inputs[-1])

    p.stops, p._dict_seen, p.inputs = [], "", []
    p._on_dictate("piece", "帮我整理桌面")
    p._on_dictate("piece", "发送")
    check("trigger: a lone trigger word arms the dictation before it",
          any(s[0] == "ask_confirm" and s[2] == "帮我整理桌面" for s in p.stops), f"{p.stops}")

    p.stops, p._dict_seen, p.inputs = [], "", []
    p._on_dictate("piece", "open the browser and search for weather")
    p._on_dictate("piece", "execute")
    check("trigger: a lone 'execute' arms the English task before it",
          any(s[0] == "ask_confirm" and s[2] == "open the browser and search for weather" for s in p.stops),
          f"{p.stops}")

    p.stops, p._dict_seen, p.inputs = [], "", []
    p._on_dictate("piece", "整理桌面,执行")
    check("trigger: 执行 in the same piece still arms with the cleaned task",
          any(s[0] == "ask_confirm" and s[2] == "整理桌面" for s in p.stops), f"{p.stops}")

    check("regex: executing/executes/execution are trigger words",
          all(ns["AUTO_SEND_TRIGGERS"].search(w) for w in ("executing", "executes", "execution", "Execute")))

    p.stops, p._dict_seen, p.inputs = [], "", []
    p._on_dictate("piece", "发送")
    check("trigger: a lone 发送 (empty task) is ignored", not any(s[0] == "ask_confirm" for s in p.stops))

    p.stops, p._dict_seen, p.inputs = [], "", []
    p._pending = {"trigger": "发送", "task": "x"}                 # a window is already open
    p._on_dictate("piece", "整理桌面,发送")
    check("trigger: a second trigger while a window is open changes nothing",
          not any(s[0] == "ask_confirm" for s in p.stops))
    p._pending = None

    p.stops, p._dict_seen, p.inputs = [], "", []
    p._on_dictate("piece", "send it now")
    check("trigger: 'send it' arms with the cleaned task",
          any(s[0] == "ask_confirm" and s[2] == "now" for s in p.stops), f"{p.stops}")

    # --- a continued dictation (after a mistrigger RESUME): the seeded words are never the signal
    p.stops, p.inputs = [], []
    p._dict_seen, p._dict_seed, p._dict_resume = "发送文件到群里", "发送文件到群里", True
    p._on_dictate("piece", "嗯")
    check("continue: filler after the seed does not re-arm",
          not any(s[0] == "ask_confirm" for s in p.stops))
    p._on_dictate("piece", "好了发送")
    check("continue: a new trigger word after the seed arms",
          any(s[0] == "ask_confirm" for s in p.stops), f"{p.stops}")

    # --- ⏹ before the last flush: the joined final text gets one last pass, after the session closed
    p.stops, p.listening, p._pending = [], True, None
    p._dict_seen, p._dict_resume, p._dict_seed = "", False, ""
    p._on_dictate("final", "打开浏览器搜索天气,执行")
    check("final: the joined text arms the task after the session closed",
          any(s[0] == "ask_confirm" and s[2] == "打开浏览器搜索天气" for s in p.stops), f"{p.stops}")
    p.stops, p.listening, p._pending = [], True, None
    p._dict_seen, p._dict_resume, p._dict_seed = "发送文件到群里", True, "发送文件到群里"
    p._on_dictate("final", "发送文件到群里嗯")                       # the seed's own 发送 must not re-fire on the joined text
    check("final: the seed's words never re-arm the continued dictation",
          not any(s[0] == "ask_confirm" for s in p.stops), f"{p.stops}")

    # --- a hand-edit mid-dictation: the user's text wins, deleted words never come back.
    # The widget is edited directly (what the user does); _input_buf is left stale on purpose —
    # the <<Modified>> event that would refresh it can lag a dictation frame by an event-loop turn.
    p.stops, p.listening, p._pending, p._confirm_mic = [], True, None, False
    p._dict_seen, p._dict_seed, p._dict_resume = "", "", False
    p._on_dictate("start", "")
    p._on_dictate("piece", "帮我把桌面整理干净")
    check("hand-edit: the dictation types into the box", p._widget == "帮我把桌面整理干净", f"widget={p._widget!r}")
    p._widget = "帮我把桌面整理"                                        # the user deletes 干净; the cache still holds the old text
    p._on_dictate("piece", "然后重启浏览器")
    check("hand-edit: deleted words stay deleted (piece)",
          p._widget == "帮我把桌面整理然后重启浏览器", f"widget={p._widget!r}")
    check("hand-edit: the stale cache caught up with the widget", p._input_buf == p._widget)

    p._widget = "整理桌面"                                              # a second edit, mid-flight
    p._on_dictate("replace", "帮我把桌面整理干净然后重启浏览器好了")    # a pass-2 correction: the server's whole transcript, with one new word
    check("hand-edit: deleted words stay deleted (replace)",
          p._widget == "整理桌面好了", f"widget={p._widget!r}")

    p._widget = "打开天气"                                              # the user rewrites the box entirely
    p._on_dictate("final", "帮我把桌面整理干净然后重启浏览器")         # the session's joined text
    check("hand-edit: the final keeps the user's text, not the transcript",
          p._widget == "打开天气", f"widget={p._widget!r}")
    check("hand-edit: no trigger re-fires on the user's own words",
          not any(s[0] == "ask_confirm" for s in p.stops), f"{p.stops}")

    # --- a pass-2 correction (replace frame): the new tail is measured against the transcript just
    # before the frame (pieces AND replaces feed _last), never against the previous replace — that
    # one is stale (listen.py turns most frames into pieces), and scanning it re-fired the trigger on
    # words already spoken and drove the offset negative after a hand-edit.
    p.stops, p.listening, p._pending, p._confirm_mic = [], True, None, False
    p._dict_seen, p._dict_seed, p._dict_resume = "", "", False
    p._on_dictate("start", "")
    p._on_dictate("piece", "发送消息给张三")                             # the trigger arms the task once
    check("pass-2: the trigger arms on the piece that spoke it",
          p.stops == [("ask_confirm", "发送", "消息给张三")], f"{p.stops}")
    p.stops = []
    p._on_dictate("replace", "请把消息发送给张三")                        # a correction to earlier words; 发送 survives
    check("pass-2: a correction re-fires no trigger", not p.stops, f"{p.stops}")
    check("pass-2: the correction lands in the box", p._widget == "请把消息发送给张三", f"widget={p._widget!r}")

    # a replace that GROWS with a genuinely new trigger arms once, with a cleanly seamed task
    p.stops, p.listening, p._pending = [], True, None
    p._dict_seen, p._dict_seed, p._dict_resume = "", "", False
    p._on_dictate("start", "")
    p._on_dictate("piece", "打开浏览器搜索天气")
    p._widget = "打开浏览器"                                              # the user deletes 搜索天气 mid-flight
    p._on_dictate("replace", "打开浏览器搜索天气然后发送给李四")          # pass-2: the tail 然后发送给李四 is new speech
    check("pass-2: a new tail with a trigger arms once",
          p.stops == [("ask_confirm", "发送", "打开浏览器然后给李四")], f"{p.stops}")
    check("pass-2: the hand-edit survives the correction", p._widget == "打开浏览器然后发送给李四", f"widget={p._widget!r}")

    # the user deletes the trigger, then a no-growth replace must NOT bring it back as an arm
    p.stops, p.listening, p._pending = [], True, None
    p._dict_seen, p._dict_seed, p._dict_resume = "", "", False
    p._on_dictate("start", "")
    p._on_dictate("piece", "整理桌面发送")
    p.stops = []
    p._widget = "整理桌面"                                               # the user removes 发送 on purpose
    p._on_dictate("replace", "整理桌面发送")                             # a correction with no new tail
    check("pass-2: a deleted trigger is not resurrected by a correction", not p.stops, f"{p.stops}")
    check("pass-2: the box keeps the user's deletion", p._widget == "整理桌面", f"widget={p._widget!r}")

    p._confirm_mic = False

    # --- the task's mic: fixed words, matched the instant they arrive
    FakeDictation.instances.clear()
    run = FakeRun()
    p.busy, p.listening, p.run_ref = True, True, run
    p.voices, p.inputs, p.stops = [], [], []
    p._stop_mic = FakeDictation(p.uiq.put)
    p._on_dictate("piece", "停")
    check("task mic: single 「停」 freezes at once", run.stop_word.is_set())
    wait_gate(p)                                                        # the 已暂停 utterance's fallback lane must land before its recording is read
    check("task mic: 已暂停 spoken", any(v.get("say") == ns["PAUSE_SAY"] for v in p.voices), f"voices={p.voices}")
    check("task mic: nothing typed into the box", p.inputs == [])
    n_voices = len(p.voices)
    p._on_dictate("piece", ns["PAUSE_SAY"])                         # the echo: 暂停 weighs PAUSE, but the run is held
    check("task mic: echo of 已暂停 does not re-fire", len(p.voices) == n_voices)
    p._on_dictate("piece", "往下做吧")
    check("task mic: 往下 releases the freeze", run.pause_rel.is_set())

    run = FakeRun()
    p.run_ref, p.voices = run, []
    p._on_dictate("piece", "这个界面怎么是黑色的")
    check("task mic: casual speech changes nothing",
          not run.stop_word.is_set() and not run.pause_rel.is_set())

    # --- end words: a held task can be ended by voice — and only then
    run = FakeRun()
    run.stop_word.set()                                             # held (frozen)
    p.run_ref, p.busy, p.stops = run, True, []
    p._on_dictate("piece", "就这样吧,结束吧")
    check("end word: 就这样吧 while held ends the task", ("stop_task", True) in p.stops, f"{p.stops}")
    p.stops.clear()
    run = FakeRun()                                                 # running: an end word must not kill anything
    p.run_ref = run
    p._on_dictate("piece", "算了")
    check("end word: 算了 while running is ignored", not p.stops and not run.stop_word.is_set())
    p.stops.clear()
    p._on_dictate("piece", "停止任务")
    check("end word: 停止任务 while running is ignored", not p.stops)

    # --- a pause word while held changes nothing; a resume word while running changes nothing
    run = FakeRun()
    run.stop_word.set()
    p.run_ref, p.stops, p.voices = run, [], []
    p._on_dictate("piece", "停")
    check("held: another 停 does not re-speak", not any(v.get("say") for v in p.voices), f"voices={p.voices}")
    run2 = FakeRun()
    p.run_ref = run2
    p._on_dictate("piece", "继续")
    check("running: 继续 changes nothing", not run2.stop_word.is_set() and not run2.pause_rel.is_set())

    # --- the spoken prompt is the LLM's summary; CONFIRM_PROMPT is the fallback
    ns["VOICE_SOCK"] = Path("/nonexistent/voice.sock")            # the socket dies fast; the window must survive
    ns["_llm"] = lambda *a, **k: "整理桌面文件,确认执行吗?"
    p._pending = {"trigger": "发送", "task": "整理桌面"}
    p.uiq = queue.Queue()
    p._speak_prompt()
    check("prompt: the LLM summary is the question", p._pending.get("prompt") == "整理桌面文件,确认执行吗?")
    check("prompt: the mic opens even without a voice daemon", wait_msg(p, "confirm_ready") is not None)
    ns["_llm"] = lambda *a, **k: None
    p._pending, p.uiq = {"trigger": "发送", "task": "x"}, queue.Queue()
    p._speak_prompt()
    check("prompt: CONFIRM_PROMPT when the server is down", p._pending.get("prompt") == ns["CONFIRM_PROMPT"])
    wait_msg(p, "confirm_ready")                                   # drain it: that thread must be done before the window below swaps the queue
    p._pending = None
    p.uiq = queue.Queue()
    p._speak_prompt()                                            # window ended mid-summary: silence
    check("prompt: a cancelled window speaks nothing", p.uiq.empty())

    # --- the voice gate: while the panel's own voice is on the air, every mic is deaf
    ns["_llm"] = llm
    p._tts_busy, p._tts_gen, p._gate_shown, p._dict_gated = False, 0, False, False
    p.busy, p.listening, p._stop_mic, p._confirm_mic, p._pending = False, True, None, False, None
    p._dict_seen, p._dict_seed, p._dict_resume, p.inputs, p.statuses, p.voices, p.stops = "", "", False, [], [], [], []
    p._tts_busy = True                                                              # an answer is being read aloud
    p._on_dictate("piece", "把桌面整理一下,发送")                                     # the answer's own echo, trigger words inside
    check("gate: a piece heard during playback is dropped — nothing typed, nothing armed",
          p.inputs == [] and not any(s[0] == "ask_confirm" for s in p.stops) and p._dict_gated, f"inputs={p.inputs}")
    check("gate: the status explains the silence", any("Speaking" in s for s in p.statuses), f"{p.statuses}")
    p._tts_busy = False
    p._on_dictate("piece", "你好")
    check("gate: once the playback is done the mic works again", "你好" in p.inputs[-1], f"inputs={p.inputs}")
    # the session's final carries the dropped echo — the server joined it into the text
    p._dict_gated, p.inputs = True, []
    p._on_dictate("final", "把桌面整理一下 发送")
    check("gate: a final contaminated by the echo arms nothing",
          not p.listening and not any(s[0] == "ask_confirm" for s in p.stops))
    check("gate: the status asks to say it again", any("speaking" in s for s in p.statuses), f"{p.statuses}")
    # a final that arrives while the gate is still up is voided even with no dropped piece seen
    p.listening, p._dict_gated, p.inputs = True, False, []
    p._tts_busy = True
    p._on_dictate("final", "继续往下做")
    check("gate: a final during playback is voided", not p.listening and p.inputs == [])
    p._tts_busy = False
    # the confirm window: a final during playback closes the window, the task stays in the box
    p.listening, p._confirm_mic, p.stops = True, True, []
    p._pending = {"trigger": "发送", "task": "整理桌面"}
    p._tts_busy = True
    p._on_dictate("final", "确认执行")
    check("gate: the confirm window's final during playback closes the window",
          bool(p.stops) and p.stops[0][0] == "confirm_end" and not p._confirm_mic, f"{p.stops}")
    # the task's stop mic is deaf too: the echo never reaches the word lane
    p._pending, p._confirm_mic = None, False
    run = FakeRun()
    p.busy, p.listening, p.run_ref = True, True, run
    p._stop_mic = FakeDictation(p.uiq.put)
    p._tts_busy = True
    p._on_dictate("piece", "继续")
    check("gate: the stop mic hears nothing while the panel speaks", not run.stop_word.is_set())
    p._tts_busy, p.busy, p.listening, p._stop_mic, p.run_ref = False, False, False, None, None
    # --- _speak with no daemon: the words fall back to the spawn lane, the gate lifts, the window opens
    p.voices, p.uiq = [], queue.Queue()
    p._speak("测试一下", then=("confirm_ready",))
    msg = wait_msg(p, "confirm_ready")
    check("speak: no daemon — the words fall back, the gate lifts, the window opens",
          msg is not None and not p._tts_busy and p._tts_gen == 1
          and any(v.get("say") == "测试一下" for v in p.voices), f"voices={p.voices} busy={p._tts_busy}")

    # --- the real _llm against a dead server: None, fast (the summary falls back to CONFIRM_PROMPT)
    ns2 = extracted()
    ns2["NINFER_URL"] = "http://127.0.0.1:9/v1/chat/completions"
    t0 = time.perf_counter()
    r = ns2["_llm"]("sys", "user", timeout=2)
    check("llm: dead server returns None fast", r is None and time.perf_counter() - t0 < 3)

    # --- teardown, escape, tick, dictation regressions
    p.busy, p.listening, p._stop_restarts = True, True, 0
    mic = FakeDictation(p.uiq.put)
    p._stop_mic = mic
    p._stop_listening()
    check("stop_listening: mic canceled, listening off", mic.canceled and p._stop_mic is None and not p.listening)
    p.busy = True
    p._escape_key()
    check("Esc during a task stops the task (not the mic)", ("stop_task", False) in p.stops)
    p.busy, run = True, FakeRun()
    run.paused = True
    p.run_ref = run
    p.statuses.clear()
    p._tick()
    check("tick while paused shows the resume hint", any("继续" in s for s in p.statuses), f"{p.statuses}")
    run.paused = False
    run.stop_word = threading.Event()
    p.statuses.clear()
    p._tick()
    check("tick while working shows Working…", any("Working" in s for s in p.statuses), f"{p.statuses}")
    p.busy, p.listening, p._stop_mic, p._confirm_mic, p._pending = False, True, None, False, None
    p._dict_seen, p.inputs = "", []
    p._on_dictate("piece", "帮我整理桌面")
    check("dictation regression: piece goes to the box", "帮我整理桌面" in p.inputs[-1])

    # --- the task's mic ends: gone ends voice control, final reopens it (bounded)
    p.busy, p.listening, p._stop_restarts = True, True, 0
    p._stop_mic = FakeDictation(p.uiq.put)
    p._on_dictate("gone")
    check("gone: listening ends quietly", p._stop_mic is None and not p.listening)
    check("gone: status says the task runs on", any("runs on" in s for s in p.statuses), f"{p.statuses}")
    p.statuses.clear()
    p.listening, p._stop_restarts = True, 0
    p._stop_mic = FakeDictation(p.uiq.put)
    p._on_dictate("final")
    check("final: mic reopened while the task runs", p._stop_mic is not None and p._stop_mic.started
          and p._stop_restarts == 1)
    for _ in range(3):                                             # a stalling stream must not loop forever
        p._on_dictate("final")
    check("final: restarts bounded at 3", p._stop_restarts == 3 and p._stop_mic is None)


# ---------------------------------------------------------------- the real Run.play pause path
class FakeDesk:
    name, W, H, size = "testdesk", 64, 64, (64, 64)

    def __init__(self):
        import numpy as np
        self.px = np.zeros((64, 64, 3), dtype=np.uint8)

    def look(self):
        return self.px, time.perf_counter()

    def pointer(self):
        return None

    def grab(self):
        return None


class FakeHands:
    def __init__(self):
        self.hold = threading.Event()
        self.units = (999.0, 999.0)
        self.dropped = 0

    def run(self, step, done):
        pass

    def drop(self):
        self.dropped += 1


class FakeLink:
    def __init__(self):
        self.sent = []
        self.closed = False

    def waiting(self):
        return False

    def send(self, kind, data):
        self.sent.append((kind, data))

    def close(self):
        self.closed = True


def wait_for(fn, timeout=4.0, step=0.02):
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        if fn():
            return True
        time.sleep(step)
    return False


def cli_tests():
    print("cli.py — the real Run.play pause checkpoint")
    import tempfile
    import cli

    def new_run(tmp):
        run = cli.Run(SimpleNamespace(frames="none"), "test task", Path(tmp), FakeDesk(), FakeHands())
        run.link = FakeLink()
        run.units = (999.0, 999.0)
        return run

    def spawn(run, results):
        t = threading.Thread(target=lambda: results.append(run.play(120)), daemon=True)
        t.start()
        return t

    with tempfile.TemporaryDirectory() as tmp:
        # freeze, hold, resume
        run = new_run(tmp)
        results = []
        t = spawn(run, results)
        check("play: first frames go up", wait_for(lambda: run.link.sent))
        n0 = len(run.link.sent)
        run.stop_word.set()
        check("pause: run reports paused", wait_for(lambda: run.paused))
        check("pause: hands held between steps", run.hands.hold.is_set())
        time.sleep(0.7)
        check("pause: no frames while frozen", len(run.link.sent) == n0, f"{n0} -> {len(run.link.sent)}")
        run.pause_rel.set()
        check("resume: run carries on", wait_for(lambda: not run.paused and len(run.link.sent) > n0))
        check("resume: hands released", not run.hands.hold.is_set())
        check("resume: stop/pause flags cleared for the next pause",
              not run.stop_word.is_set() and not run.pause_rel.is_set())
        run.stop_word.set()                                        # pause again, then stop underneath
        check("pause #2: frozen again", wait_for(lambda: run.paused))
        run.finish("done")
        check("stop while frozen: play ends with the result", wait_for(lambda: bool(results), 6.0))
        check("stop while frozen: status respected", results and results[0]["status"] == "done")
        check("stop while frozen: link closed", run.link.closed)
        t.join(2)
        ev = (Path(tmp) / "events.jsonl").read_text()               # (the log is flushed when close() shuts it)
        check("pause: logged", '"pause"' in ev)

        # a resume that arrives before the freeze took hold: no hang, no freeze
        run = new_run(tmp)
        results = []
        t = spawn(run, results)
        check("play #2: frames up", wait_for(lambda: run.link.sent))
        run.stop_word.set()
        run.pause_rel.set()                                        # said together, before the checkpoint
        time.sleep(1.0)
        run.finish("done")
        check("resume-before-freeze: no hang, run ends", wait_for(lambda: bool(results), 6.0))
        t.join(2)


def main():
    panel_tests()
    cli_tests()
    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed" + (f": {FAILED}" if FAILED else ""))
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())