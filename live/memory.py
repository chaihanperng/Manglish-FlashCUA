"""The memory file: durable notes plus one episode per finished run.

Every new session loads it into the system prompt (capped), so the model knows what
was inherited into it. After each run the client appends that run's episode — the
task, the status and the output text — and when the file grows past the cap the
oldest episodes are dropped first; the durable notes are never dropped.
"""
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent          # the FlashCUA folder
DEFAULT = ROOT / "memory" / "MEMORY.md"
MAX_CHARS = 8000                                       # ~2k tokens: the cap the memory is kept under
HEADER = "# FlashCUA memory\n\n## Durable notes\n"


def path():
    """The memory file: $FLASHCUA_MEMORY, else the option "memory" (the session passes it), else memory/MEMORY.md."""
    p = os.environ.get("FLASHCUA_MEMORY", "").strip()
    return Path(p) if p else DEFAULT


def _split(text):
    """-> (durable part, [(episode text)]) — the part before the first "### " is durable; each episode is one "### ..." block."""
    k = text.find("### ")
    if k < 0: return text, []
    head = text[:k].rstrip() + "\n\n"
    eps, cur = [], None
    for line in text[k:].splitlines():
        if line.startswith("### "):
            if cur is not None: eps.append("\n".join(cur))
            cur = [line]
        elif cur is not None:
            cur.append(line)
    if cur is not None: eps.append("\n".join(cur))
    return head, eps


def trim(text, cap=MAX_CHARS):
    """Keep the durable notes and the newest episodes that fit under cap; drop the oldest episodes first."""
    head, eps = _split(text)
    if not eps: return text
    body = "\n\n".join(eps)
    if len(head) + len(body) + 2 <= cap: return text
    kept = []
    total = len(head) + 2
    for e in reversed(eps):
        add = len(e) + (2 if kept else 0)
        if total + add > cap and kept: break          # (one episode that alone exceeds the cap still goes in: it is the newest)
        kept.append(e); total += add
    kept.reverse()
    return head + "\n\n".join(kept) + "\n"


def read(cap=MAX_CHARS, p=None):
    """The memory as text, trimmed to cap; "" when there is no file yet."""
    p = Path(p) if p else path()
    try: t = p.read_text(encoding="utf-8")
    except OSError: return ""
    t = t.strip()
    return trim(t, cap) if t else ""


def append_episode(task, status, text, when=None, cap=MAX_CHARS, p=None):
    """Add one finished run as an episode, then trim to the cap. Never raises."""
    when = when or time.strftime("%Y-%m-%d %H:%M")
    task = " ".join(str(task or "").split())[:160] or "(no task)"
    out = " ".join(str(text or "").split())[:600]
    ep = f"### {when} · {task}\nstatus: {status or '?'}\noutput: {out or '(none)'}\n"
    p = Path(p) if p else path()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        try: old = p.read_text(encoding="utf-8").strip()
        except OSError: old = ""
        if not old:
            old = HEADER + "\n(Things worth keeping across sessions: hardware, preferences, projects, where things live.)\n\n## Episodes\n"
        if "## Episodes" in old:                        # (episodes append at the end: the newest last; trim drops the oldest)
            base = old.rstrip() + "\n\n" + ep
        else:
            base = old.rstrip() + "\n\n## Episodes\n\n" + ep
        p.write_text(trim(base, cap), encoding="utf-8")
    except OSError:
        pass


def block(p=None, cap=MAX_CHARS):
    """The memory as it goes into the system prompt: a short lead-in, then the file."""
    t = read(cap, p)
    if not t: return ""
    return ("\n\n## Memory of earlier sessions\nWhat follows is what earlier sessions on this computer recorded — durable "
            "notes and the task, status and output of recent runs. Use it to understand follow-up questions; the screen "
            "in front of you is the current truth.\n\n" + t)