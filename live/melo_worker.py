"""Resident MeloTTS synthesis worker: one ZH_MIX_EN voice reads mixed Chinese-English text,
no voice-switch gaps. voice.py (FlashCUA venv) owns this process and talks to it over
stdin/stdout, because the two venvs must not be mixed. Runs under the tts-melo python.
  python melo_worker.py
In:  {"text": "...", "speed": 1.0}   ->  Out: {"ok": true, "rate": 44100, "pcm": <base64 int16 mono>}
                                                  or {"error": "..."} when that text fails.
Prints {"ready": true} once the model is loaded. CPU only: the GPU belongs to ninfer."""
import base64, json, os, sys, tempfile, wave

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
THREADS = os.environ.get("MELO_THREADS", "16")            # benchmarked best on this box (RTF ~0.26)
os.environ.setdefault("OMP_NUM_THREADS", THREADS)
os.environ.setdefault("MKL_NUM_THREADS", THREADS)
import torch
torch.set_num_threads(int(THREADS))

from melo.api import TTS

model = TTS(language="ZH", device="cpu")
SPK = list(model.hps.data.spk2id.values())[0]

def say(text, speed):
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        path = f.name
    try:
        model.tts_to_file(text, SPK, path, speed=speed, quiet=True)
        with wave.open(path, "rb") as w:
            return w.getframerate(), w.readframes(w.getnframes())
    finally:
        os.unlink(path)

print(json.dumps({"ready": True}), flush=True)
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    try:
        req = json.loads(line)
    except Exception as e:
        print(json.dumps({"error": f"bad request: {e}"}), flush=True)
        continue
    if req.get("quit"):
        sys.exit(0)
    try:
        rate, pcm = say(str(req.get("text", "")), float(req.get("speed", 1.0)))
        print(json.dumps({"ok": True, "rate": rate, "pcm": base64.b64encode(pcm).decode()}), flush=True)
    except Exception as e:
        print(json.dumps({"error": str(e)[:300]}), flush=True)