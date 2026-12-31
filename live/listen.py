"""The panel's ears: microphone → SenseVoice (asr/x2/funasr_server.py, :8010) → text.  A dictation runs
until the caller stops it — pauses never end it: the server's silence flushes deliver pieces as the
speaker pauses, and the joined text follows as the final.  One dictation at a time; everything reaches
the caller through its queue (put) as ("dictate", what, text), and nothing raises: a dead server or
missing mic says ("dictate", "gone").

python listen.py [wav]   standalone: dictate from the mic, or stream a file instead of the mic, and print what was heard."""
import asyncio, json, os, queue, re, shutil, subprocess, sys, threading, time
from pathlib import Path

import aiohttp

ASR = Path(__file__).resolve().parent.parent / "asr"
TAGS = re.compile(r"<\|[^|>]*\|>")
CHUNK = 3200                                   # bytes per message: 0.1 s of 16 kHz mono int16
MICS = ["plughw:CARD=Snowball,DEV=0", "plughw:CARD=PCH,DEV=0", "default"]

# The mic device is exclusive: a session that outlives its Dictation (a stream the panel dropped
# while it still ran, a cancel that raced the capture start) would hold the device and every later
# session would fail with "gone".  The holder is the capture of the newest session; a new one
# reclaims it first, so the mic is never left busy by a session nobody listens to anymore.
_MIC_LOCK = threading.Lock()
_MIC_HOLDER = None


def _reclaim_mic():
    """Kill the capture of an earlier session, if one is still alive."""
    global _MIC_HOLDER
    with _MIC_LOCK:
        prev, _MIC_HOLDER = _MIC_HOLDER, None
    if prev is not None:
        try:
            prev.kill()
            prev.wait(timeout=2)
        except Exception:
            pass


def _hold_mic(capture):
    global _MIC_HOLDER
    with _MIC_LOCK:
        _MIC_HOLDER = capture


def _release_mic(capture):
    global _MIC_HOLDER
    with _MIC_LOCK:
        if _MIC_HOLDER is capture:
            _MIC_HOLDER = None


def clean(t):
    return TAGS.sub("", t or "").strip()


def samples(f):
    """16 kHz mono int16 bytes of a wav (or of raw audio itself), for streaming a file instead of the mic."""
    import wave
    try:
        w = wave.open(f)
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2):
            return w.readframes(w.getnframes())
        w.close()
    except (wave.Error, OSError):
        pass
    if shutil.which("ffmpeg"):
        return subprocess.run(["ffmpeg", "-v", "error", "-i", f, "-f", "s16le", "-ac", "1", "-ar", "16000", "-"],
                              capture_output=True, check=True).stdout
    raise OSError("not a 16 kHz mono 16-bit wav, and no ffmpeg to convert")


class Dictation:
    """start() opens the mic and the stream; stop() ends the dictation (what was heard still arrives
    as ("dictate", "final", text)); cancel() ends it and lets the final fall away.  Pauses never end
    it: only stop()/cancel(), the end of a file source, or a broken stream do."""

    def __init__(self, put, source=None):
        self.put, self.source, self._data = put, source, None
        self._stop = threading.Event()
        self._cancelled = threading.Event()
        self._proc = None
        self._thread = None
        self._plock = threading.Lock()

    def _put(self, *msg):
        # A cancelled dictation must stay silent: its late "final"/"gone" could otherwise be
        # mistaken for the next dictation's message (e.g. clearing _stop_mic and orphaning
        # the new arecord, leaving the microphone busy until the panel restarts).
        if not self._cancelled.is_set():
            self.put(msg)

    def start(self):
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name="dictation")
        self._thread.start()

    def _set_proc(self, proc):
        with self._plock:
            self._proc = proc
            stopped = self._stop.is_set()
        if stopped and proc is not None:
            self._kill_proc(proc)
            _release_mic(proc)

    def _kill_proc(self, proc=None):
        p = proc if proc is not None else self._proc
        if p is not None:
            try:
                p.kill()
            except Exception:
                pass
            _release_mic(p)

    def stop(self):
        self._stop.set()
        self._kill_proc()
        self._joined()

    def cancel(self):
        self._cancelled.set()
        self._stop.set()
        self._kill_proc()
        self._joined()

    def _joined(self):
        """Wait briefly for the session thread to finish its own cleanup: the kill above only
        signals, and a session that outlives its stop() would keep the microphone (and its stream)
        alive.  Bounded, so a wedged session can never freeze the caller; the mic holder guard in
        _mic() reclaims the device from any session that is still slow to die."""
        t = getattr(self, "_thread", None)
        if t is not None and t.is_alive() and t is not threading.current_thread():
            try:
                t.join(timeout=3)
            except Exception:
                pass

    def _run(self):
        try:
            asyncio.run(self._session())
        except Exception:
            self._put("dictate", "gone")

    async def _session(self):
        try:
            ep = (ASR / ".endpoint").read_text().strip()
            key = (ASR / ".key").read_text().strip()
        except OSError:
            ep = ""
        if not ep:
            self._put("dictate", "gone")
            return
        if self.source:
            try:
                self._data = samples(self.source)
            except Exception:
                self._put("dictate", "gone")
                return
        proc = None if self.source else self._mic()
        if proc is None and not self.source:
            self._put("dictate", "gone")
            return
        if proc is not None:
            self._set_proc(proc)
        try:
            async with aiohttp.ClientSession() as sess:
                async with sess.ws_connect(ep + "/listen", headers={"Authorization": "Bearer " + key},
                                           compress=0) as ws:
                    self._put("dictate", "start")
                    await self._talk(ws, proc)
        except Exception:
            self._put("dictate", "gone")
        finally:
            if proc is not None:
                try:
                    proc.kill()
                    proc.wait(timeout=2)
                except Exception:
                    pass
                _release_mic(proc)                                                # the device is free for the next session
            with self._plock:
                if self._proc is proc:
                    self._proc = None

    def _mic_devices(self):
        """Capture devices in priority order. A connected Snowball is the only mic tried on Linux:
        silently falling back to the noisy PCH analog input turns silence into random ASR words."""
        if os.environ.get("FLASHCUA_MIC"):
            return [os.environ["FLASHCUA_MIC"]]
        try:
            cards = Path("/proc/asound/cards").read_text()
        except OSError:
            cards = ""
        if "Snowball" in cards:
            return ["plughw:CARD=Snowball,DEV=0"]
        return ["plughw:CARD=PCH,DEV=0", "default"]

    def _mic(self):
        if os.name == "nt":
            return self._mic_sd()
        if not shutil.which("arecord"):
            return None
        devs = self._mic_devices()
        for dev in devs:
            if self._stop.is_set():
                return None
            _reclaim_mic()                                                        # the device is exclusive: an earlier session's capture must be gone before this one opens it
            try:
                p = subprocess.Popen(["arecord", "-q", "-D", dev, "-f", "S16_LE", "-r", "16000", "-c", "1", "-t", "raw"],
                                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            except OSError:
                continue
            time.sleep(0.4)
            if p.poll() is None:
                _hold_mic(p)
                return p
            try:
                p.kill()
            except Exception:
                pass
        return None

    def _mic_sd(self):
        """sounddevice, dressed as an arecord process, for Windows: 16 kHz mono int16 raw, .stdout.read(n)
        blocks for n bytes (b"" once, and the session ends, like a stalled arecord), .kill()/.wait() stop
        it. FLASHCUA_MIC names a device (substring of its name, or its index); unset: the system default."""
        try:
            import queue as _q
            import sounddevice as sd
        except Exception:
            return None
        dev = os.environ.get("FLASHCUA_MIC")
        try:
            if dev is not None:
                dev = int(dev) if dev.isdigit() else next(
                    (i for i, d in enumerate(sd.query_devices()) if d["max_input_channels"] > 0 and dev.lower() in d["name"].lower()), None)
            _reclaim_mic()                                                        # the device is exclusive: an earlier session's capture must be gone before this one opens it
            q = _q.Queue()

            def cb(indata, frames, t, status):
                q.put(bytes(indata))

            st = sd.RawInputStream(samplerate=16000, blocksize=1600, channels=1, dtype="int16",
                                   device=dev, callback=cb)
            st.start()
        except Exception:
            return None
        time.sleep(0.4)

        class _Stdout:
            def read(self_, n):
                buf = b""
                while len(buf) < n:
                    try:
                        buf += q.get(timeout=2.5)
                    except _q.Empty:
                        return b""                                               # a stalled mic ends the session, it cannot hang it

        class _Mic:
            pass

        m = _Mic()
        m.stdout = _Stdout()

        def _kill():
            try:
                st.stop()
                st.close()
            except Exception:
                pass

        m.kill = _kill
        m.wait = lambda timeout=2: 0
        _hold_mic(m)
        return m

    async def _talk(self, ws, proc):
        """Pump audio in, take the pieces out.  The server's closing message is sent after its close
        frame and never arrives, so the text is the pieces, joined the way the server would join them."""
        loop = asyncio.get_running_loop()
        shown = ""            # what the caller currently has (the joined text so far)
        full = ""             # the server's authoritative whole transcript

        chunks = None
        if self._data is None and proc is not None:
            chunks = queue.Queue()
            def reader():
                try:
                    while not self._stop.is_set():
                        x = proc.stdout.read(CHUNK)
                        chunks.put(x)
                        if not x:
                            break
                except Exception:
                    chunks.put(b"")
            threading.Thread(target=reader, daemon=True, name="mic-reader").start()

        async def pump():
            """Stream until stop() is called — the panel's mic button — or the audio runs out.  Silence
            and long pauses pass straight through: the session belongs to the caller now.  The reader
            thread never blocks the event loop; stop() also kills arecord so a stalled device cannot
            leak a capture process and hold the microphone against the next session."""
            t0 = time.perf_counter()
            pos = 0
            while not self._stop.is_set():
                if self._data is not None:
                    if pos >= len(self._data):
                        break
                    await asyncio.sleep(max(0.0, t0 + (pos + CHUNK) / 32000 - time.perf_counter()))
                    x, pos = self._data[pos: pos + CHUNK], pos + CHUNK
                else:
                    waited = time.monotonic()
                    x = b""
                    while True:
                        if self._stop.is_set():
                            break
                        try:
                            x = chunks.get_nowait()
                            break
                        except queue.Empty:
                            if time.monotonic() - waited >= 2.5:
                                break                                                   # a stalled mic ends the session, it cannot hang it
                            await asyncio.sleep(0.02)
                    if not x:
                        break
                try:
                    await asyncio.wait_for(ws.send_bytes(x), timeout=10.0)
                except Exception:
                    break
            try:
                if not ws.closed:
                    await ws.send_str("end")
            except Exception:
                pass

        async def recv():
            nonlocal full, shown
            try:
                async for m in ws:
                    if m.type != aiohttp.WSMsgType.TEXT:
                        break
                    d = json.loads(m.data)
                    if d.get("end"):
                        full = clean(d.get("text", ""))                                        # the server's joined text: authoritative, even if a piece was lost
                        break
                    t = clean(d.get("text", ""))
                    if not t:
                        continue
                    if d.get("replace"):                                                      # the server's whole transcript so far (live partial or pass-2 correction)
                        full = t
                        if t == shown:
                            continue
                        if t.startswith(shown):                                               # growth: hand the caller just the new tail
                            self._put("dictate", "piece", t[len(shown):])
                        else:                                                                 # a correction to earlier words: replace the shown text
                            self._put("dictate", "replace", t)
                        shown = t
                    else:                                                                     # legacy delta piece
                        shown += t
                        full = shown
                        self._put("dictate", "piece", t)
            except Exception:
                pass

        recv_task = asyncio.ensure_future(recv())                                          # pieces must arrive while pump() streams
        try:
            await pump()
        except Exception:
            pass
        try:
            await asyncio.wait_for(recv_task, timeout=8)                                   # after "end" the server's close should follow at once
        except Exception:
            recv_task.cancel()
        self._put("dictate", "final", full or shown)


if __name__ == "__main__":
    import queue
    q = queue.Queue()
    d = Dictation(q.put, source=sys.argv[1] if len(sys.argv) > 1 else None)
    d.start()
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 90:
        try:
            kind, sub, *rest = q.get(timeout=0.2)
        except queue.Empty:
            continue
        if sub == "piece":
            print("  heard:", rest[0], flush=True)
        elif sub == "final":
            print("FINAL:", rest[0] or "(nothing) — mic silent or too quiet")
            break
        elif sub == "gone":
            print("GONE — asr server or microphone unavailable")
            break