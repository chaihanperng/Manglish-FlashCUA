"""The panel's voice: finished answers spoken aloud in English and Mandarin.
   Engines, in order: kuih-tts (systemd user unit kuih-tts, :8023, fixed yiklun voice) streams
   24 kHz PCM over HTTP and synthesizes ~10x faster than real time, so playback is gap-free with a
   quarter-second hold.  If the service is unavailable, the piper pair (ryan EN + chaowen ZH) takes
   over — local models on disk, no service in the path.
   python voice.py                 (daemon: listens on .run/voice.sock)
   python voice.py --say TEXT      (speak TEXT once and exit; for testing)
In:  JSON lines over the socket. {"say": text} speaks it, cutting off whatever was still being spoken;
     {"more": text} queues behind; {"stop": 1} goes quiet; {"quit": 1} exits.
     {"say": text, "wait": 1} adds {"spoken": true} once playback is done — the panel's confirm
     prompt uses it to know when the mic may open without hearing the question itself.
Out: JSON lines. {"ok": true} once the request is queued.
With piper, a sentence is split into its Chinese and non-Chinese stretches and each goes to its own
voice; with Qwen the whole text goes to the one multilingual voice."""
import json, os, queue, re, select, signal, socket, subprocess, sys, threading, time, urllib.request
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
# The daemon can be spawned from any environment (panel, cron, ssh): make sure its audio clients
# can find the desktop session, whatever the spawner's environment was missing.
if hasattr(os, "getuid"):    # (MeloTTS/BERT cache dirs; POSIX only — on Windows the piper pair speaks)
    os.environ.setdefault("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
    os.environ.setdefault("DBUS_SESSION_BUS_ADDRESS", f"unix:path=/run/user/{os.getuid()}/bus")
# The piper fallback tokenizes Mandarin through a cached bert-base-chinese tokenizer; offline mode
# stops huggingface_hub from checking the remote first, so a rate-limited (429) or air-gapped box
# reads the cache at once instead of burning ~50 s per utterance on retry backoff.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
VOICES = Path(os.environ.get("VOICE_DIR", str(HERE.parent / "voices")))
EN_ONNX, ZH_ONNX = VOICES / "en_US-ryan-high.onnx", VOICES / "zh_CN-chaowen-medium.onnx"
RATE, MAX_CHARS = 44100, 6000          # the shared aplay runs at 44100: MeloTTS is native, piper (22050) is upsampled
HALF_SECOND = int(0.5 * RATE) * 2      # one device write's cap (int16: 2 bytes a sample): backpressure paces the stream, and a cut lands between the slices
GAP_SILENCE = b"\x00" * HALF_SECOND    # the fixed 0.5 s pause between two consecutive sentences — written as real silence, so the gap is exactly this long
LEAD_SECONDS = 0.25                    # the writer's maximum run-ahead of real-time playback: the pipewire ring overflows and DROPS beyond a few seconds of run-ahead, so the writer keeps pace itself
KUIH_TTS_URL = os.environ.get("KUIH_TTS_URL", "http://127.0.0.1:8023").rstrip("/")      # kuih-tts rojak service (streaming, primary)
KUIH_VOICE = os.environ.get("KUIH_TTS_VOICE", "yiklun")                                 # the one fixed default voice
VOICE_TCP_PORT = int(os.environ.get("VOICE_TCP_PORT", "39100"))

def addr(path):
    """Where the daemon listens: an AF_UNIX path on POSIX. CPython on Windows has no AF_UNIX, so there the
    same JSON-line protocol rides on a TCP loopback port instead; panel.py connects through this too."""
    return ("127.0.0.1", VOICE_TCP_PORT) if os.name == "nt" else str(path)
RUN = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\u3000-\u303f\uff00-\uffef]+")   # Chinese stretches, punctuation included
NUM = re.compile(r"(\d+(?:\.\d+)*)")                                                 # numbers, Mandarin voice reads them; capture group so split keeps them
VER = re.compile(r"\d+(?:\.\d+){2,}")                                               # version-like numbers: 1.2.3, read digit by digit
CN_DIGIT = str.maketrans("0123456789", "零一二三四五六七八九")

def up44(pcm22):
    """Piper's 22050 Hz int16 to 44100 Hz by zero-order hold: the same sound at the shared aplay rate."""
    return np.repeat(np.frombuffer(pcm22, dtype=np.int16), 2).tobytes()

TARGET_SPEAK, PEAK_CAP, MAX_GAIN = 3400.0, 26000.0, 8.0    # one consistent, moderate speech level with headroom

def normalize(pcm, sr=44100, win=0.05):
    """Loudness-normalize one Melo sentence by its SPEECH level, not its overall RMS: the mixed voice
    comes out at different levels per sentence, and overall RMS counts pauses, so a sentence with more
    silence lands quieter even at equal RMS — heard as random louder/softer sentences. The level of the
    voiced stretches (75th pct) is lifted to one target instead; peak-limited, gain-capped, and true
    silence stays silence."""
    a = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
    w = int(win * sr)
    if a.size == 0:
        return pcm
    n = a.size // w
    if n < 4:
        return pcm
    env = np.sqrt((a[:n*w].reshape(n, w)**2).mean(1) + 1e-9)
    body = float(np.percentile(env[env > 50], 75)) if (env > 50).any() else 0.0
    if body < 1.0:
        return pcm                                          # silence stays silence
    speech = float(np.percentile(env[env > 0.10 * body], 75))
    out = a * min(MAX_GAIN, TARGET_SPEAK / speech)
    peak = float(np.abs(out).max())
    if peak > PEAK_CAP:
        out *= PEAK_CAP / peak
    return out.astype(np.int16).tobytes()

def head_fix(pcm, sr=44100, win=0.05, cap=6.0, onset=0.3):
    """MeloTTS lays down soft stretches anywhere in a sentence — sentence starts, but also whole
    phrases mid/end (e.g. 一共三个文件 at 15-40 % of the sentence's body level), which hear as parts
    of the answer getting quieter. Trim the leading silence and lift every soft-but-voiced window to
    the body level: capped at cap x and smoothed over ~150 ms. The first ~0.3 s gets a lower floor:
    Melo opens each sentence with a gradual energy ramp (an entry fade), so there even near-silent
    windows are lifted, while later pauses and breaths (below the floor) stay quiet."""
    a = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
    w = int(win * sr)
    if a.size < 4 * w:
        return pcm
    n = a.size // w
    env = np.sqrt((a[:n*w].reshape(n, w)**2).mean(1) + 1e-9)
    body = float(np.percentile(env[env > 50], 75)) if (env > 50).any() else 0.0
    if body > 0:                                                        # trim leading silence, keep 20 ms of air
        start = max(0, int((int(np.argmax(env > 0.05 * body)) - 0.4) * w))
        a = a[start:]
        n = a.size // w
        if n < 4:
            return pcm
        a = a[:n*w]
        env = np.sqrt((a.reshape(n, w)**2).mean(1) + 1e-9)
        voiced = env[env > 50]
        body = float(np.percentile(voiced, 75)) if voiced.size else body
    floor, thresh = max(120.0, 0.06 * body), 0.72 * body
    floor_head = max(50.0, 0.02 * body)                                 # the entry ramp is speech, not a pause
    n_onset = int(onset / win)
    gain = np.ones(n)
    for i in range(n):
        fl = floor_head if i < n_onset else floor
        if body > 0 and fl < env[i] < thresh:
            gain[i] = min(cap, body / env[i])                           # lift soft speech to the body level
    k = max(1, (int(0.15 / win) | 1) + 1)                               # odd smoothing kernel, ~150 ms
    gain = np.convolve(np.pad(gain, k // 2, mode="edge"), np.ones(k) / k, mode="valid")[:n]
    a *= np.interp(np.arange(a.size), (np.arange(n) + 0.5) * w, gain)
    # dip pass: after the smoothed lift, re-measure — a run still clearly below body level
    # (5-35 %, at most 150 ms) beside voiced speech is a level hole: a swallowed syllable, or a
    # lift the smoothing diluted. Near-silence (<5 %) stays put: that is a pause or a breath.
    # The lift is applied directly (no smoothing dilution), ramped over one window at each side,
    # so the gain change stays click-free.
    if body > 0:
        env2 = np.sqrt((a[:n*w].reshape(n, w)**2).mean(1) + 1e-9)
        i = n_onset
        while i < n:
            if 0.05 * body < env2[i] < 0.35 * body:
                j = i
                while j < n and 0.05 * body < env2[j] < 0.35 * body:
                    j += 1
                if j - i <= 3 and ((i > 0 and env2[i-1] > 0.5 * body) or (j < n and env2[j] > 0.5 * body)):
                    gs = np.ones(n)
                    for t in range(i, j):
                        gs[t] = min(8.0, body / env2[t])
                    lo, hi = max(0, i - 1) * w, min(a.size, (j + 1) * w)
                    a[lo:hi] *= np.interp(np.arange(lo, hi), (np.arange(n) + 0.5) * w, gs)
                    env2 = np.sqrt((a[:n*w].reshape(n, w)**2).mean(1) + 1e-9)
                i = j
            else:
                i += 1
    # fine trim pass: cut the near-silent preamble at 5 ms resolution so each sentence starts right
    # at the first audible speech. No loudness lift here — boosting the attack ramp peaked too much;
    # trimming to where the sentence is already audible gives a stronger entry for free.
    fw = int(0.005 * sr)                                                 # 5 ms
    m_all = a.size // fw
    if m_all > 8 and body > 0:
        fenv0 = np.sqrt((a[:m_all*fw].reshape(m_all, fw)**2).mean(1) + 1e-9)
        head = fenv0[:min(m_all, 120)]                                    # search only the first 600 ms:
        strong = head > 0.22 * body
        if not strong.any():                                              # a soft glide onset may never reach
            strong = head > 0.10 * body                                   # 22 %: fall back to clearly-voiced,
        if strong.any():                        # still better than leaving dead air in front
            a = a[max(0, (int(np.argmax(strong)) - 1) * fw):]
    return a.astype(np.int16).tobytes()

def cn_version(m):
    """1.2.3 -> 一点二点三: the Mandarin voice reads multi-dot numbers as one value (一点二三),
    so versions are spelled out here instead; single-dot numbers (23.7) are left to the voice."""
    return m.group().replace(".", "点").translate(CN_DIGIT)

_voices = {}
def voice(kind):
    """The piper voice of a language, loaded on first use (each medium voice is ~500 MB while it lives)."""
    if kind not in _voices:
        from piper_tts import PiperVoice
        _voices[kind] = PiperVoice.load(str(ZH_ONNX if kind == "zh" else EN_ONNX))
    return _voices[kind]

def clean(text):
    """What is worth reading aloud: no code blocks, no bare URLs, no markdown marks."""
    text = re.sub(r"```.*?```", " code omitted. ", text, flags=re.S)
    text = re.sub(r"https?://\S+", " a link. ", text)
    text = re.sub(r"[`*_#>|]", " ", text)
    return re.sub(r"\s+", " ", text).strip()[:MAX_CHARS]

SPOKEN_TAG = re.compile(r"(?:\\n|\s)*SPOKEN\s*[:：].*$", re.I | re.S)

def to_speech(text):
    """What gets read aloud: only the first sentence of the cleaned answer. Any SPOKEN tag or line
    the model may still write is dropped first; the rest is screen-only."""
    parts = sentences(clean(strip_spoken(text)))
    return parts[0] if parts else ""

def strip_spoken(text):
    """The answer as it is shown on the screen: without any SPOKEN tag/line (own line, same line
    after a space, or behind a literal \\n)."""
    return SPOKEN_TAG.sub("", text).strip()

def sentences(text):
    """The text in speakable pieces: lines, then sentence ends, English and Chinese alike."""
    out = []
    for line in re.split(r"\n+", text):
        line = line.strip(" \t•-·")
        if line:
            out.append(line)
    parts = []
    for line in out:
        for s in re.split(r"(?<=[。！？!?…])\s*|(?<=\.)\s+", line):
            s = s.strip()
            if s:
                parts.append(s)
    return parts

def runs(sentence):
    """Split a sentence into Chinese stretches and everything else: the Mandarin voice drops Latin
    words and the English voice cannot read Chinese at all, so each stretch goes to its own voice.
    Numbers are split out of the English stretches too and go to the Mandarin voice: the user wants
    them read 一二三, not one-two-three."""
    out, pos = [], 0
    for m in RUN.finditer(sentence):
        if m.start() > pos:
            out.append(("en", sentence[pos:m.start()]))
        out.append(("zh", m.group()))
        pos = m.end()
    if pos < len(sentence):
        out.append(("en", sentence[pos:]))
    split = []
    for kind, t in out:
        if kind == "zh":
            split.append((kind, t))
            continue
        parts = NUM.split(t)                                          # [text, number, text, number, ...]
        for i, p in enumerate(parts):
            if p:
                split.append(("zh" if i % 2 else "en", p))
    # an English stretch with no letters or digits is only punctuation: let it go
    return [(k, t) for k, t in split if t.strip() and (k == "zh" or re.search(r"[A-Za-z0-9]", t))]

class R24:
    """Streaming 24000 → 44100 Hz resampler: kuih-tts emits 24 kHz int16, the player runs at 44100.
    Windowed-sinc interpolation (32 taps, Hann), evaluated per output sample, so chunk boundaries leave
    no click and no state but a small carry of input samples.  Push int16 bytes as they arrive, get
    the 44100 Hz int16 bytes that are fully computable back; the tail waits for the next chunk."""
    UP, DOWN, L = 147, 80, 32                            # 44100/24000 = 147/80; L taps (even)
    def __init__(self):
        self.buf = np.zeros(0, np.float32)               # input samples not yet fully consumed
        self.base = 0                                    # global index of buf[0]
        self.go = 0                                      # global index of the next output sample
        self.k = np.arange(-(self.L // 2 - 1), self.L // 2 + 1)
    def push(self, pcm):
        self.buf = np.concatenate((self.buf, np.frombuffer(pcm, dtype=np.int16).astype(np.float32)))
        n_end = self.base + self.buf.size                # one past the last input sample held
        # output G reads input floor(G*80/147) - (L/2-1) … + L/2; all of it is held once
        # G*80 < (n_end - L/2)*147, so that is the last output computable from this chunk
        g_max = ((n_end - self.L // 2) * self.UP - 1) // self.DOWN
        if g_max < self.go:
            return b""
        G = np.arange(self.go, g_max + 1, dtype=np.float64)
        t = G * (self.DOWN / self.UP)                    # each output's position, in input samples
        m = np.floor(t).astype(np.int64)
        d = (t - m)[:, None] - self.k[None, :]          # tap distance to the output time
        w = np.sinc(d) * (0.5 * (1 + np.cos(np.pi * np.clip(d / (self.L / 2), -1.0, 1.0))))
        idx = np.clip(m[:, None] + self.k[None, :] - self.base, 0, self.buf.size - 1)
        y = (w * self.buf[idx]).sum(1)
        self.go = g_max + 1
        keep = (self.go * self.DOWN) // self.UP - self.L // 2 + 1 - self.base   # nothing left of this is ever read again
        if keep > 0:
            self.buf, self.base = self.buf[keep:], self.base + keep
        return np.clip(np.rint(y), -32768, 32767).astype(np.int16).tobytes()

class StreamTts:
    """A loopback TTS server that streams 24 kHz int16 PCM from POST /v1/audio/speech as it is
    generated (kuih-tts, :8023), so playback starts on the first buffered byte instead of after the
    whole utterance.  R24 lifts each chunk to the player's 44100.  hold_factor/hold_min shape
    prebuffer_seconds(): how much audio to hold before the first device write — an engine that
    outpaces playback by an order of magnitude only needs enough to cover player startup.  If the
    server is down or fails before the first byte, the caller falls through to piper."""
    def __init__(self, url, voice, hold_factor, hold_min, label):
        self.url, self.voice, self.label = url, voice, label
        self.hold_factor, self.hold_min = hold_factor, hold_min
        self.lock = threading.Lock()

    def ensure(self, timeout=3.0):
        """True when the server answers /health — both listen only once the model is loaded and warm."""
        try:
            with urllib.request.urlopen(self.url + "/health", timeout=timeout) as r:
                return json.loads(r.read().decode()).get("status") == "ok"
        except Exception:
            return False

    def prebuffer_seconds(self, text):
        """Seconds of audio to hold back before the first device write.  Synthesis slower than real
        time would starve a player started on the first byte, so it holds (RTF-1)/RTF of the
        utterance in the ring instead — clean audio, done a whole utterance sooner than waiting for
        the full response.  Length is estimated at a conservative 4.2 chars/s so the buffer errs
        big.  A hold_factor of 0 means the engine outpaces playback by an order of magnitude
        (kuih-tts, RTF ~0.1): hold_min alone covers player startup and nothing more."""
        est = len(text) / 4.2 + 0.8                        # the utterance's seconds, over-estimated
        return max(self.hold_min, self.hold_factor * est)  # kuih-tts: factor 0, hold_min alone

    def stream(self, text, timeout=300.0, alive=None):
        """44100 Hz int16 bytes for text, yielded chunk by chunk as the server synthesizes.  With
        alive, a False there stops fetching at once (a cut during the pre-buffer must not wait for
        the rest of the utterance).  Raises on failure."""
        body = json.dumps({"input": text, "voice": self.voice, "response_format": "pcm"}).encode()
        req = urllib.request.Request(self.url + "/v1/audio/speech", data=body,
                                     headers={"Content-Type": "application/json"})
        r = urllib.request.urlopen(req, timeout=timeout)
        rs, left = R24(), b""
        try:
            while True:
                if alive is not None and not alive():
                    return
                data = r.read(1200)                        # 25 ms of 24 kHz audio: a small read never waits behind a big chunk
                if not data:
                    break
                data = left + data
                if len(data) % 2:                          # a sample split across two reads: keep its byte for next time
                    left, data = data[-1:], data[:-1]
                else:
                    left = b""
                out = rs.push(data)
                if out:
                    yield out
        finally:
            r.close()

    def kill(self):
        pass

# The streaming primary: kuih-tts synthesizes ~10x real time (RTF ~0.1 on 2 cores), so a 0.25 s hold
# is all player startup needs.  Piper (local models on disk) is the fallback when the service is down.
kuih = StreamTts(KUIH_TTS_URL, KUIH_VOICE, 0.0, 0.25, "kuih-tts")

class _SDPlay:
    """sounddevice output dressed as an aplay process, for Windows: .poll(), .stdin.write/.flush, plus the
    .close()/.wait()/.kill() that _kill() calls. Raw int16 at RATE, mono. A callback feeds the device from
    a buffer under a lock, so a cut (STOP or a newer say) empties it at once — nothing keeps playing."""
    def __init__(self):
        import sounddevice as sd
        self.buf, self.lock, self.alive = bytearray(), threading.Lock(), True
        self.stream = sd.OutputStream(samplerate=RATE, channels=1, dtype="int16", blocksize=2048,
                                      callback=self._cb)
        self.stream.start()
        outer = self

        class _Stdin:
            def write(self_, data):
                with outer.lock:
                    outer.buf += data

            def flush(self_):
                pass

            def close(self_):
                with outer.lock:
                    outer.buf.clear()                                             # a cut: whatever is held never plays
                try:
                    outer.stream.stop()
                    outer.stream.close()
                except Exception:
                    pass
                outer.alive = False

        self.stdin = _Stdin()

    def _cb(self, outdata, frames, t, status):
        import numpy as np
        outdata.fill(0)
        with self.lock:
            take = min(frames * 2, len(self.buf))
            take -= take % 2                                                      # whole int16 samples only
            if take:
                outdata.reshape(-1)[:take // 2] = np.frombuffer(bytes(self.buf[:take]), dtype=np.int16)
                del self.buf[:take]

    def poll(self):
        return None if self.alive else 0

    def wait(self, timeout=2):
        return 0

    def kill(self):
        self.alive = False


class Player:
    """A prefetch thread synthesizes items ahead of the worker; the worker writes them through a
    single aplay.  Consecutive sentences are separated by a fixed 0.5 s pause, and the next sentence's
    audio is already synthesized when the pause ends — the gap never starves into an underrun.
    A new say() bumps the generation: the worker drops the sentence it was on and the audio it had
    left, then speaks the new one. STOP drops everything queued and cuts the audio."""
    def __init__(self):
        self.q = queue.Queue()
        self.handoff = queue.Queue(maxsize=1)                                  # prefetch thread → worker: one synthesized item
        self.cut = threading.Event()
        self.lock = threading.Lock()
        self.gen = 0
        self.proc = None
        self.gap = False                                                       # whatever comes next starts behind the fixed pause
        self.t = threading.Thread(target=self.run, daemon=True, name="voice-play")
        self.t.start()
        self.pf = threading.Thread(target=self._prefetch, daemon=True, name="voice-prefetch")
        self.pf.start()

    def _aplay(self):
        if self.proc is None or self.proc.poll() is not None:
            if os.name == "nt":
                self.proc = _SDPlay()                                              # Windows: sounddevice, no aplay
            else:
                # No --buffer-size: ALSA's default here is the pipewire plugin, and a huge ring (the
                # old 45 s one) never triggers playback — its period outgrows a whole utterance, so
                # aplay buffers to EOF and hangs in silence.  The default ring is small; run() paces
                # the writer to the playback rate so the ring never overfills (it drops, not blocks).
                self.proc = subprocess.Popen(["aplay", "-q", "-r", str(RATE), "-f", "S16_LE", "-c", "1", "-t", "raw", "-"],
                                             stdin=subprocess.PIPE)
        return self.proc

    def _prefetch(self):
        """Synthesis runs ahead of playback: take the next item, generate its PCM in full while the
        sentence before it is still playing, and hand it over — by the time the fixed 0.5 s pause ends
        the audio is already waiting for the ring.  A stale generation is dropped here (counted as
        done, never synthesized further); everything else passes on, and the worker owns task_done
        until the item's audio has played (or been cut)."""
        while True:
            item = self.q.get()
            if item == "STOP" or item is None:
                self.handoff.put(item)                                              # control rides the same lane
                continue
            gen, kind, text = item
            if gen != self.gen:                                                     # superseded before it ever played
                self.q.task_done()
                continue
            err = None
            try:
                # alive is generation-based, NOT cut-based: say() sets cut to stop the audio being
                # played, but that same cut must not starve the NEW item's own synthesis — cut-based
                # alive made every say() after the prefetch split synthesize zero bytes (silent).
                payload = list(self._speak(kind, text, alive=lambda: gen == self.gen))   # the whole sentence, in background
            except Exception as e:
                payload, err = None, e
            if gen != self.gen:                                                     # …or while it was being synthesized
                self.q.task_done()
                continue
            self.handoff.put((gen, kind, text, payload, err))

    def run(self):
        while True:
            entry = self.handoff.get()                                              # the prefetch thread feeds it
            if entry is None:
                self.q.task_done()
                self._kill()
                return
            if entry == "STOP":
                self.q.task_done()
                self.cut.set()
                self._drain()
                self._kill()
                self.cut.clear()
                self.gap = False
                continue
            gen, kind, text, payload, err = entry
            if err is not None:
                self.q.task_done()
                print(f"voice: {kind} {text[:40]!r} failed: {err}", file=sys.stderr, flush=True)
                self._kill()
                self.gap = False
                continue
            if gen != self.gen:                                                 # superseded while it sat in the handoff
                self.q.task_done()
                continue
            if self.cut.is_set():                                               # a newer say cut the audio we were holding
                self._kill()
                self.cut.clear()
                self.gap = False
            p = self._aplay()
            t_first, written = None, 0
            try:
                if self.gap:                                                    # the fixed pause: exactly 0.5 s, not a dry-ring guess
                    self.gap = False
                    t_first = time.perf_counter()
                    written += len(GAP_SILENCE)
                    p.stdin.write(GAP_SILENCE)
                    p.stdin.flush()
                for pcm in payload:
                    if self.cut.is_set():
                        break
                    if t_first is None:
                        t_first = time.perf_counter()
                    written += len(pcm)
                    for i in range(0, len(pcm), HALF_SECOND):
                        # Pace: never hand aplay more than LEAD_SECONDS of audio beyond real-time
                        # playback.  Backpressure alone proved not enough — on a long run-ahead the
                        # ring overflowed and dropped the excess in silence (a sentence lost its
                        # tail while the writer's byte count still matched), so the writer keeps
                        # pace itself and the ring never overfills.
                        while written / (RATE * 2) - (time.perf_counter() - t_first) > LEAD_SECONDS:
                            if self.cut.is_set():
                                break
                            time.sleep(0.02)
                        if self.cut.is_set():
                            break
                        p.stdin.write(pcm[i:i + HALF_SECOND])
                        p.stdin.flush()
                self.gap = not self.cut.is_set()                                   # the next sentence waits behind the fixed pause
                if t_first is not None and not self.cut.is_set():
                    # The ring absorbs what the (fast) synthesis wrote ahead of playback, so task_done
                    # would fire while the speaker is still talking it — and the panel opens its mic on
                    # "spoken", on top of the question's own tail.  Playback advances in real time from
                    # the first byte, so hold until that should be silent.
                    left = written / (RATE * 2) - (time.perf_counter() - t_first)   # int16: 2 bytes a sample
                    while left > 0 and not self.cut.is_set():
                        dt = min(0.1, left)
                        time.sleep(dt)
                        left -= dt
            except Exception as e:
                print(f"voice: {kind} {text[:40]!r} failed: {e}", file=sys.stderr, flush=True)
                self._kill()
                self.gap = False
            finally:
                self.q.task_done()                                               # every get() is accounted for: q.join() can return

    def _speak(self, kind, text, alive=None):
        """44100 Hz int16 bytes for one queued item.  'qwen' items stream from kuih-tts — audio
        starts as it is generated; if the service fails before the first byte, the piper pair via
        runs() takes over.  alive() False (a newer say or a stop superseded this item) ends the
        stream early: no tail flush, no piper fallback — the caller's generation check drops it."""
        if kind == "qwen":
            started = False
            need = int(kuih.prebuffer_seconds(text) * RATE) * 2        # bytes to hold before the first write…
            keep = int(0.2 * RATE) * 2                                  # …and headroom to keep once playing
            buf = bytearray()
            try:
                for pcm in kuih.stream(text, alive=alive):
                    buf += pcm
                    if not started:
                        if len(buf) < need:
                            continue                                    # hold: the ring starts full and never starves
                        started = True
                    if len(buf) > keep:
                        n = (len(buf) - keep) & ~1
                        if n:
                            yield bytes(buf[:n])
                            del buf[:n]
                if alive is not None and not alive():
                    return                                              # superseded mid-stream: dropped by the gen check; no flush, no fallback
                if buf:
                    yield bytes(buf)                                    # the held-back headroom (or an under-threshold stream) IS the sentence's end:
                    return                                              # …flush it — dropped, it once truncated the last syllable away
                if not started:
                    raise RuntimeError("kuih-tts sent no audio")
                return                                                  # started, and every byte already went to the ring
            except Exception as e:
                if started:                                                 # a cut or a mid-stream failure: what was spoken stands, never repeat it
                    print(f"voice: {kuih.label} ended early on {text[:40]!r} ({e})", file=sys.stderr, flush=True)
                    return
                print(f"voice: {kuih.label} failed on {text[:40]!r} ({e}); piper fallback", file=sys.stderr, flush=True)
            for k2, t2 in runs(text):
                for chunk in voice(k2).synthesize(t2):
                    yield up44(chunk.audio_int16_bytes)
            return
        for chunk in voice(kind).synthesize(text):
            yield up44(chunk.audio_int16_bytes)

    def _drain(self):
        try:
            while True:
                item = self.q.get_nowait()
                self.q.task_done()                                          # dropped items count as done too
                if item is None:
                    raise StopIteration
        except queue.Empty:
            pass
        except StopIteration:
            self.q.put(None)
        try:
            while True:                                                     # …and whatever the prefetch thread
                entry = self.handoff.get_nowait()                           # already synthesized but will
                self.q.task_done()                                          # never play: counted as done, dropped
        except queue.Empty:
            pass

    def _kill(self):
        if self.proc is not None:
            try:
                self.proc.stdin.close()
            except Exception:
                pass
            try:
                self.proc.terminate()                                          # SIGTERM stops it at once: the big ring is never drained as a cut's tail
            except Exception:
                pass
            try:
                self.proc.wait(timeout=2)
            except Exception:
                self.proc.kill()
            self.proc = None

    def say(self, text):
        """Speak text now, cutting off anything queued or playing."""
        with self.lock:
            self.gen += 1
            gen = self.gen
        self.cut.set()                                                        # abandon whatever is being spoken
        return self._enqueue(gen, text)

    def more(self, text):
        """Add text behind whatever is already queued, without cutting it (long readings)."""
        with self.lock:
            gen = self.gen
        return self._enqueue(gen, text)

    def _enqueue(self, gen, text):
        text = VER.sub(cn_version, clean(text))
        chunks, cur = [], ""
        for s in sentences(text):
            if cur and len(cur) + 1 + len(s) > 240:                  # very long answers: one request per ~240 chars
                chunks.append(cur)
                cur = s
            else:
                cur = f"{cur} {s}".strip() if cur else s
        if cur:
            chunks.append(cur)
        for chunk in chunks:                                          # 'qwen' = the multilingual path: kuih-tts streams it, piper is the fallback
            self.q.put((gen, "qwen", chunk))
        return len(chunks)

    def stop(self):
        with self.lock:
            self.gen += 1                                                      # everything queued or mid-synthesis is stale from now on
        self.q.put("STOP")

def serve(path):
    win = os.name == "nt"                                                                 # Windows: TCP loopback, no AF_UNIX (and no socket file to unlink)
    a = addr(path)
    probe = socket.socket(socket.AF_INET if win else socket.AF_UNIX, socket.SOCK_STREAM)
    probe.settimeout(0.5)
    try:
        probe.connect(a)                                                                 # a daemon answers: never steal its socket
        print("voice: another daemon already owns the socket, exiting", file=sys.stderr, flush=True)
        sys.exit(0)
    except OSError:
        pass                                                                             # stale socket file from a dead daemon
    finally:
        probe.close()
    if not win:
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
    srv = socket.socket(socket.AF_INET if win else socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(a)
    srv.listen(4)
    print(f"voice: listening on {a} (voices in {VOICES})", file=sys.stderr, flush=True)

    def handle(conn):
        with conn:
            f = conn.makefile("rwb")

            def drained():
                """{"wait": 1} after say/more: ack at once, {"spoken": true} when the queue has played
                out — the player holds each item until its audio should be silent, so that is the true
                end of the reading (Queue.join takes no timeout — poll)."""
                f.write(json.dumps({"ok": True}).encode() + b"\n"); f.flush()
                deadline = time.monotonic() + 240          # synthesis (kuih RTF ~0.1) + playback
                while player.q.unfinished_tasks > 0 and time.monotonic() < deadline:
                    time.sleep(0.05)
                f.write(json.dumps({"spoken": True}).encode() + b"\n"); f.flush()

            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except Exception:
                    continue
                if msg.get("quit"):
                    f.write(json.dumps({"ok": True}).encode() + b"\n"); f.flush()
                    player.stop()
                    player.q.put(None)
                    os._exit(0)
                if "say" in msg:
                    n = player.say(str(msg["say"]))
                    print(f"voice: speaking {n} sentences", file=sys.stderr, flush=True)
                    if msg.get("wait"):                                     # {"wait": 1}: the caller wants to
                        drained()                                           # …know when playback is done
                        continue
                elif "more" in msg:
                    n = player.more(str(msg["more"]))
                    print(f"voice: queued {n} more sentences", file=sys.stderr, flush=True)
                    if msg.get("wait"):                                     # the streaming reader's last
                        drained()                                           # word: everything played out
                        continue
                else:
                    player.stop()
                f.write(json.dumps({"ok": True}).encode() + b"\n")
                f.flush()

    def accept():
        while True:
            try:
                conn, _ = srv.accept()
            except OSError:
                return
            threading.Thread(target=handle, args=(conn,), daemon=True).start()

    return accept, srv

if __name__ == "__main__":
    player = Player()
    if len(sys.argv) > 2 and sys.argv[1] == "--say":
        n = player.say(" ".join(sys.argv[2:]))
        print(f"voice: {n} sentences, waiting for playback", flush=True)
        player.q.join()
        sys.exit(0)
    path = sys.argv[1] if len(sys.argv) > 1 else HERE / ".run" / "voice.sock"
    accept, srv = serve(path)
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: (player.stop(), player.q.put(None), srv.close(), os.unlink(str(path)) if os.path.exists(path) else None, os._exit(0)))
    threading.Thread(target=kuih.ensure, daemon=True, name="kuih-warm").start()           # check the streaming voice while idle; piper needs no warming
    accept()