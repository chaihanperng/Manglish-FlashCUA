"""SenseVoice ASR websocket server (asr/x2/funasr_server.py, :8010).

Two-pass live dictation:
  pass 1 (partial): every ASR_PARTIAL_SEC seconds of audio, transcribe the buffered speech and push
        the growing text ({"replace": true, "text": full-so-far, "heard": s}) so the box follows live.
  pass 2 (final):   when the buffer ends in silence, transcribe the same utterance again and commit
        the corrected text. If it differs from pass 1, another replace frame carries the correction.
  {"end": true, "text": whole-transcript, "heard": s} closes the session and stays authoritative.

SenseVoice is offline/non-autoregressive, so "streaming" is this incremental re-transcription of the
current utterance; FunASR does support real batching (list input + batch_size) but one live stream has
nothing to batch.
"""
import os, json, hmac, asyncio, re
import numpy as np
from aiohttp import web, WSMsgType

MODEL = os.environ.get("SENSEVOICE_MODEL", "/home/chai/asr-sense/models")
KEYF = os.environ.get("ASR_KEY_FILE", "/home/chai/FlashCUA/asr/.key")
PORT = int(os.environ.get("ASR_PORT", "8010"))
HOST = os.environ.get("ASR_HOST", "127.0.0.1")        # loopback unless asked otherwise: only local clients (say.py, live/listen.py)
PARTIAL_SEC = float(os.environ.get("ASR_PARTIAL_SEC", "1.0"))   # pass-1 cadence: one partial per second of audio
SILENCE_SEC = float(os.environ.get("ASR_SILENCE_SEC", "0.5"))   # trailing quiet needed to end an utterance (hangover)
NOISE_FLOOR = float(os.environ.get("ASR_SILENCE_RMS", "0.005")) # minimum speech RMS: quieter frames are silence even in a quiet room
NOISE_MULT, NOISE_CAP = 2.0, 0.02                      # adaptive threshold: 2x the quietest tenth of frames, capped (a loud steady voice is not "silence")
FRAME = 640                                            # 20 ms of 16 kHz int16
TAGS = re.compile(r"<\|[^|>]*\|>")
TAIL = 9600                                            # 0.3 s of silence kept across segments

def read_key():
    try:
        return open(KEYF).read().strip()
    except OSError:
        return ""

MH = None

def get_model():
    global MH
    if MH is None:
        from funasr import AutoModel
        MH = AutoModel(model=MODEL, disable_update=True, device="cpu")
    return MH

async def health(q):
    return web.json_response({"status": "ok", "asr": "sensevoice", "two_pass": True,
                              "partial_sec": PARTIAL_SEC, "silence_sec": SILENCE_SEC,
                              "silence_rms": NOISE_FLOOR})

async def listen(q):
    key = read_key()
    if key and not hmac.compare_digest(q.headers.get("Authorization", ""), "Bearer " + key):
        return web.Response(status=401, text="unauthorized")
    ws = web.WebSocketResponse(compress=False, max_msg_size=1 << 22)
    await ws.prepare(q)
    await ws.send_str(json.dumps({"hello": True}))
    loop = asyncio.get_running_loop()
    m = await loop.run_in_executor(None, get_model)
    buf = bytearray()                                  # audio of the current utterance (since the last silence commit)
    heard = 0.0
    committed = ""                                     # finalized text of earlier utterances in this dictation
    partial = ""                                       # pass-1 text of the current utterance
    sent = ""                                          # last full transcript pushed to the client
    since_pass = 0                                     # bytes received since the last pass-1 run

    from collections import deque
    hist = deque(maxlen=500)                           # 20 ms frame RMS over the last ~10 s of this session
    frame_rem = bytearray()

    def add_frames(data):
        """Track the session's noise floor from a long rolling history, not the current slice: in a
        slice that is all speech the quietest tenth is the speech itself, which would make the
        threshold swallow the speech; the history always includes earlier pauses or background."""
        frame_rem.extend(data)
        n = len(frame_rem) // FRAME
        if n == 0:
            return
        a = np.frombuffer(bytes(frame_rem[:n * FRAME]), np.int16).astype(np.float32) / 32768
        rms = np.sqrt((a.reshape(n, -1) ** 2).mean(1) + 1e-12)
        hist.extend(rms.tolist())
        del frame_rem[:n * FRAME]

    def threshold():
        if not hist:
            return NOISE_FLOOR
        noise = float(np.percentile(hist, 10))
        return max(NOISE_FLOOR, min(NOISE_CAP, NOISE_MULT * noise))

    def quiet_frames(data):
        """20 ms frame RMS below an adaptive speech threshold: a fixed peak threshold breaks under mic
        hiss/hum (never silent) or quiet speech (always silent)."""
        n = len(data) // FRAME
        if n == 0:
            return np.zeros(0, dtype=bool)
        a = np.frombuffer(bytes(data[:n * FRAME]), np.int16).astype(np.float32) / 32768
        rms = np.sqrt((a.reshape(n, -1) ** 2).mean(1) + 1e-12)
        return rms < threshold()

    def has_speech(data):
        return bool((~quiet_frames(data)).any())

    def trailing_silence(data):
        """True once the last SILENCE_SEC of audio is quiet — a hangover so short pauses inside a
        sentence do not cut it in two, and clicks in a quiet stretch do not reset the count."""
        need = max(1, int(round(SILENCE_SEC * 16000 * 2 / FRAME)))
        if len(data) < need * FRAME:
            return False
        q = quiet_frames(bytes(data[-need * FRAME:]))
        return len(q) >= need and bool(q[-need:].all())

    def is_silent(data):                               # no speech anywhere in the buffer
        return len(data) < 3200 or not has_speech(data)

    async def asr(pcm_bytes):
        wav = np.frombuffer(bytes(pcm_bytes), np.int16).astype(np.float32) / 32768
        res = await loop.run_in_executor(None, lambda: m.generate(input=wav, fs=16000, disable_pbar=True))
        try:
            return TAGS.sub("", res[0].get("text", "") or "").strip()
        except Exception:
            return ""

    async def push(full):
        nonlocal sent
        if full == sent:
            return False
        await ws.send_str(json.dumps({"text": full, "heard": heard, "replace": True}))
        sent = full
        return True

    async def partial_pass():
        nonlocal partial
        if is_silent(buf):
            return
        t = await asr(buf)
        if t:
            partial = t
            await push(committed + partial)

    async def finalize(keep_tail=True):
        nonlocal buf, committed, partial, sent
        if len(buf) < 3200:
            if not keep_tail:
                buf = bytearray()
            return
        if is_silent(buf):                             # all silence: nothing to transcribe, keep the tail
            buf = bytearray(buf[-TAIL:]) if keep_tail else bytearray()
            return
        audio = bytes(buf)
        t = await asr(audio)
        buf = bytearray(audio[-TAIL:]) if keep_tail else bytearray()   # keep a little tail for the next segment's silence checks
        first = partial
        partial = ""
        if t:
            committed += t
        # pass-2 verification: push a correction when the batch pass disagrees with pass 1
        if committed != sent:
            await ws.send_str(json.dumps({"text": committed, "heard": heard, "replace": True,
                                          "corrected": bool(first and t and first != t),
                                          "first_pass": first, "second_pass": t}))
            sent = committed

    ended = False
    try:
        while True:
            msg = await ws.receive()
            if msg.type == WSMsgType.BINARY:
                add_frames(msg.data)
                buf.extend(msg.data)
                heard += len(msg.data) / 2 / 16000
                since_pass += len(msg.data)
                if trailing_silence(buf):
                    since_pass = 0
                    await finalize()
                elif since_pass >= int(PARTIAL_SEC * 32000):
                    since_pass = 0
                    await partial_pass()
            elif msg.type == WSMsgType.TEXT:
                d = msg.data.strip()
                if d == "end":
                    ended = True
                    await finalize(keep_tail=False)
                    break
                if d == "ping":
                    await ws.send_str(json.dumps({"pong": True, "text": "", "heard": 0}))
            else:
                break
    finally:
        if not ended and len(buf) >= 3200 and not is_silent(buf):   # abnormal close mid-speech: salvage the rest
            try:
                t = await asr(buf)
                if t:
                    committed += t
            except Exception:
                pass
        try:                                            # sent before the close frame now: after it, the message is lost
            await ws.send_str(json.dumps({"end": True, "text": committed, "heard": heard}))
        except Exception:
            pass
        if not ws.closed:
            await ws.close()
    return ws

async def warm(app):
    """Load SenseVoice at startup, in the background, so the first dictation is not stalled by it."""
    asyncio.get_running_loop().run_in_executor(None, get_model)

app = web.Application()
app.on_startup.append(warm)
app.router.add_get("/listen", listen)
app.router.add_get("/health", health)
if __name__ == "__main__":
    web.run_app(app, host=HOST, port=PORT)
