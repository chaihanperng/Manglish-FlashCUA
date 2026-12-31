<div align="center">
  <h1>Manglish FlashCUA</h1>
  <p><strong>Real-time computer use with open‑source VLMs — always replies in Chinese with English technical terms</strong></p>
</div>

> **Fork notice:** Manglish FlashCUA is a modified derivative of
> [Pranjal2041/FlashCUA](https://github.com/Pranjal2041/FlashCUA),
> based on upstream `origin/main` at commit `ab2b1b1`.
> The original project is Copyright 2026 FlashCUA contributors and is
> licensed under the Apache License 2.0. See [LICENSE](LICENSE) and
> [NOTICE](NOTICE) for details.

Give Manglish FlashCUA a typed or spoken instruction. A vision-language model reads your screen and streams clicks and keystrokes back to your desktop. It always responds in Mandarin Chinese while keeping technical terms and names in English.

## CPU-based ASR & TTS enhancement

The main enhancement in this fork is a **CPU-only speech layer** for Manglish FlashCUA: live spoken dictation is handled by a CPU SenseVoice ASR server, and replies are spoken back through a CPU kuih-tts service with Piper as local fallback. The GPU stays reserved for the CUA/VLM model. All FlashCUA replies are in Chinese (Mandarin) with English technical terms.

### Packages and models used

#### ASR (CPU)

- **SenseVoice** (`iic/SenseVoiceSmall`, [FunAudioLLM/SenseVoice](https://github.com/FunAudioLLM/SenseVoice)) — offline, non-autoregressive speech-recognition model.
- **FunASR** ([modelscope/FunASR](https://github.com/modelscope/FunASR)) — model runtime (`funasr.AutoModel`).
- **ModelScope** ([modelscope/modelscope](https://github.com/modelscope/modelscope)) — downloads and resolves the SenseVoice model.
- **PyTorch CPU** ([pytorch.org](https://pytorch.org/)) and **TorchAudio** ([pytorch.org/audio](https://pytorch.org/audio/)) — CPU inference backend.
- **aiohttp** ([aio-libs/aiohttp](https://github.com/aio-libs/aiohttp)) — WebSocket ASR server and panel client.
- **NumPy** ([numpy.org](https://numpy.org/)) — PCM and frame processing.
- **sounddevice** ([python-sounddevice](https://python-sounddevice.readthedocs.io/)) — microphone capture on Windows; Linux uses **`arecord`** from ALSA utils.

#### TTS (CPU)

- **kuih-tts** ([suarify/kuih-tts-py](https://github.com/suarify/kuih-tts-py)) — primary streaming CPU TTS service (`yiklun` voice, 24 kHz). Its runtime stack includes **onnxruntime**, **jieba**, **misaki**, **spaCy**, **soundfile**, **huggingface-hub**, **pypinyin**, **cn2an**, **num2words**, **ordered-set**, **ToJyutping**, and **opencc-python-reimplemented**.
- **Piper** (`piper-tts[zh]`, [OHF-Voice/piper1-gpl](https://github.com/OHF-Voice/piper1-gpl)) — local fallback voices `en_US-ryan-high` and `zh_CN-chaowen-medium`; the `[zh]` extra installs **g2pw**, **transformers**, **sentence-stream**, and **unicode-rbnf**.
- **NumPy** — PCM resampling and loudness normalization.
- **sounddevice** — audio playback on Windows; Linux uses **`aplay`** from ALSA utils.

CPU ASR/TTS keeps dictation and speech synthesis off the GPU, so the CUA/VLM inference remains the main GPU consumer.

## Local changes in this fork

Relative to upstream `origin/main` at commit `ab2b1b1`, this fork adds:

- **Voice interaction and TTS** (`live/voice.py`): spoken answers, streamed sentence playback, kuih-tts with Piper fallback, voice gating, and voice commands for confirm/cancel, pause/resume, and stopping a task.
- **Live dictation and ASR** (`live/listen.py`, `asr/x2/funasr_server.py`): a SenseVoice two-pass streaming WebSocket ASR server and microphone client, live text on screen, confirmation/stop-word microphones, and a fix so cancelled dictation cannot leave an `arecord` process holding the microphone.
- **Linux floating panel** (`live/panel.py`, `live/panel.sh`): an always-on-top Tkinter task panel with text and dictation input, run history, resume, live thinking/status display, task controls, and voice integration.
- **Session memory and continuity** (`live/memory.py`, `live/session.py`, `live/cli.py`): persistent memory notes plus per-run episodes, recent-run context seeding, resume from past runs, and periodic reflection (`reflect_every`).
- **Pause/resume and thinking support** (`live/cli.py`, `live/desk.py`, `live/session.py`, `live/backends/`): pausing between actions, streaming thinking/reflection state, and backend thought reporting.
- **Prompt and action robustness** (`live/prompt.txt`, `live/session.py`, `live/progtest.py`, `live/backends/ninfer.py`): Manglish-style replies in Mandarin Chinese with English technical terms kept verbatim, a voice-friendly first sentence, CJK grammar support in ninfer, filtering leaked think markers, and recovery from malformed quotes/newlines.
- **Local/Windows client support** (`live/desk_win.py`, `live/local.sh`, `tools/requirements-win*.txt`): a Windows desktop/input adapter and requirements, LAN binding default, and updated local startup options.
- **Tests and validation** (`live/progtest.py`, `live/voicetest.py`): expanded parser regression tests and voice tests.

On Click Grid, the [time from screen capture to click](https://cmu-l3.github.io/blog/2026/flashcua/#results-models) was **~100&nbsp;ms** with **Qwen4-35B-A3B** on one B300 and **~114&nbsp;ms** with **DeepSeek-V4.1-Flash-1214** on four B300s. We used both models without additional training.

## Demos

Watch FlashCUA and Skydive side by side.

<table>
  <tr>
    <td align="center" width="33%"><a href="https://cmu-l3.github.io/blog/2026/flashcua/#qual-flights"><img src="docs/demos/flights.jpg" width="300" alt="Find a flight from Pittsburgh to New York"><br><strong>▶ Google Flights</strong></a><br><sub>Qwen4</sub></td>
    <td align="center" width="33%"><a href="https://cmu-l3.github.io/blog/2026/flashcua/#qual-robot"><img src="docs/demos/robot.jpg" width="300" alt="Use a pair of robot arms to pick up a cup"><br><strong>▶ Real Robot</strong></a><br><sub>DeepSeek</sub></td>
    <td align="center" width="33%"><a href="https://cmu-l3.github.io/blog/2026/flashcua/#qual-mona-lisa"><img src="docs/demos/mona-lisa.jpg" width="300" alt="Paint the Mona Lisa from a reference"><br><strong>▶ Paint Mona Lisa</strong></a><br><sub>DeepSeek</sub></td>
  </tr>
  <tr>
    <td align="center" width="33%"><a href="https://cmu-l3.github.io/blog/2026/flashcua/#qual-doom"><img src="docs/demos/doom.jpg" width="300" alt="Play DOOM in real time"><br><strong>▶ Play DOOM</strong></a><br><sub>DeepSeek</sub></td>
    <td align="center" width="33%"><a href="https://cmu-l3.github.io/blog/2026/flashcua/#qual-aim"><img src="docs/demos/aim.jpg" width="300" alt="Click 30 targets in Human Benchmark Aim Trainer"><br><strong>▶ Aim Trainer</strong></a><br><sub>Qwen4</sub></td>
    <td align="center" width="33%"><a href="https://cmu-l3.github.io/blog/2026/flashcua/#qual-story"><img src="docs/demos/story.jpg" width="300" alt="Write a 2,000-word story in Google Docs"><br><strong>▶ Write a Story</strong></a><br><sub>Qwen4</sub></td>
  </tr>
</table>

## Where can I run FlashCUA?

You can use FlashCUA on [macOS](live/README.md#macos), [Windows](live/WINDOWS.md), or [Linux](live/README.md#linux) with a local or cloud GPU.

| Server | Setup |
| :--- | :--- |
| [**Modal**](#run-qwen4-on-a-live-desktop) | You can run Qwen4 on one B300 or choose [DeepSeek, Inkling, or Glimmer](live/README.md#profiles). |
| [**Reactor Serve**](https://www.reactor.inc/product/serve) | You can use [BlueDiver](https://github.com/reactor-team/reactor-cookbook/tree/main/examples/bluediver#set-up-reactor-serve)’s Mac app or Python client to run Qwen4 on one B200. |
| [**Local GPU**](#run-qwen4-on-your-own-gpu) | You can run Qwen4 on [Windows (RTX&nbsp;3090)](live/WINDOWS.md#build-from-source), [Linux (RTX&nbsp;3090, NInfer-all UD-Q4_K_M)](#local-rtx-3090-stack-ninfer-all--qwen4-35b-a3b-ud-q4_k_m), [Linux (RTX&nbsp;5090)](live/README.md#linux-server), and soon&nbsp;on&nbsp;Mac. |

## Quickstart

On **Windows 11**, start with the [native Windows client](live/WINDOWS.md). It includes a desktop panel, a CLI and a source build of NInfer for the RTX 3090. The Linux quickstart below uses a private X11 desktop.

### Build and check the source

Try a click on a private virtual desktop. This uses the real client, transport and session loop with scripted model replies. You can run it without a GPU, weights or cloud credentials.

Use Linux x86-64 with Python 3.12, Git, Bash, a C compiler, current stable Rust with Cargo, `Xvfb`, `xvfb-run` and `xauth`.

```bash
git clone https://github.com/Pranjal2041/FlashCUA.git
cd FlashCUA
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.0
python -m pip install -r tools/requirements-test.txt

live/net/build.sh
python tools/check_desktop.py --out .build/demo
```

All profiles should click the green stripe at **`(511, 413)`**. Open `.build/demo/qwen4/index.html` in a browser to inspect the frames and actions. Use a new output directory for each run, or omit `--out` to discard the reports.

### Run Qwen4 on a live desktop

[Set up Modal and the model volume](live/README.md#set-up-the-server) first. You need B300 access and the Qwen4 NVFP4 weights, tokenizer and compatible processor in the `rt-vllm-models` volume. You supply these files separately.

**This launches a paid GPU.** Live can operate your desktop and saves screenshots and prompts by default. Use an isolated desktop on a trusted network and read the [privacy and deployment notes](live/README.md#privacy-and-deployment) before connecting.

```bash
# Start one B300 with typed input and a 20-minute idle timeout.
N=1 HOURS=1 IDLE=20 GPU=B300 LIVE_ASR=0 LIVE_MODEL=qwen4 live/serve.sh
```

Keep that terminal open. Once the server is ready, run a request from another terminal in the same checkout. This example gives the model its own virtual X11 display.

```bash
source .venv/bin/activate
python live/cli.py run "Click the center of the screen, then finish." \
  --xvfb 1280x736 --timeout 30
```

For the floating **Live** panel, follow the [macOS build and connection instructions](live/README.md#macos). Type a request and press Return. Press Escape to interrupt an action. The [Live guide](live/README.md) also covers voice input, screen size and session playback.

When finished, run `live/serve.sh stop`. The server runs detached and can keep billing after you close the terminal.

### Run Qwen4 on your own GPU

On **Windows with an RTX 3090**, install the [build prerequisites](live/WINDOWS.md#build-from-source), then run these commands from PowerShell at the repository root. The two model files need about 31 GiB.

```powershell
python live/windows.py setup
python live/windows.py build
python live/windows.py model
python live/windows.py app
```

Click **Control computer** at the top of the screen, type a request and press **Enter**. You can also click the microphone to speak. Live can control the real desktop. Press **Esc** once to stop, even from another app. The [Windows guide](live/WINDOWS.md) covers packaging, connecting to an existing server and measuring capture-to-click latency.

[live/local.sh](live/local.sh) runs the live server on a Linux machine with its own GPU, without Modal or vLLM. The model runs in a [ninfer](https://github.com/Neroued/ninfer) server, which must be built from a fork for now. It has been tested on one RTX 5090. [Setup and differences](live/README.md#run-locally-with-ninfer).

### Local RTX 3090 stack: NInfer-all + Qwen4-35B-A3B UD-Q4_K_M

Manglish FlashCUA's local deployment runs on an **NVIDIA RTX 3090 (24 GB)** with **NInfer-all** and the **Qwen4-35B-A3B UD-Q4_K_M** quant (host expert offload, BF16 n-gram table, vision enabled). NInfer-all serves the standard Chat Completions API on port `8080`; a small compatibility shim on port `8000` translates FlashCUA's `/v1/chat/serialized` requests (prompt pieces, token IDs, `/dev/shm` images, grammar, assistant prefill) to and from NInfer-all. This is needed because the `flashcua-live` ninfer fork targets newer architectures and does not support the RTX 3090 (`sm_86`).

| Component | Port | Details |
| :--- | :--- | :--- |
| NInfer-all + Qwen4-35B-A3B | `8080` | `qwen4-35b-a3b-ud-q4_k_m`; `kv-dtype rk8v4`, max concurrency 2, 262144 context, vision overlay, structured outputs, assistant prefill |
| Serialized-chat shim | `8000` | OpenAI Chat Completions ↔ FlashCUA serialized protocol, including images, grammar and streamed token IDs |
| FlashCUA live server | `9000` | `LIVE_ENGINE=ninfer`, bound to the LAN address for the Windows/Linux panels |
| SenseVoice ASR | `8010` | CPU only, two-pass streaming dictation |
| kuih-tts | `8023` | CPU streaming TTS (`yiklun`); Piper ryan/chaowen is the local fallback |
| NInfer monitor | `8090` | NInfer-all stats dashboard |

The live stack uses the shared API key `~/.ninfer_api_key` and model id `qwen4-35b-a3b`. Local startup and stop scripts live outside the repository under `~/ninfer/ninfer-shim/`: `start-q4km.sh` launches the full stack (NInfer-all, shim, FlashCUA live, SenseVoice, kuih-tts, voice daemon, monitor and panel), and `stop.sh` stops it.

## How it works

A click is just `«click!511,413»` in FlashCUA’s real-time interaction language (RIL). For longer actions such as `«type!"Hello">key!return»`, the client can start typing **Hello** while the model is still generating the rest of the command.

| Stage | What happens |
| --- | --- |
| [Capture and upload](live/net/) | The client keeps a QUIC connection open. [Linux](live/cli.py) sends changed tiles and [macOS](live/mac/Sources/Live/Video.swift) can stream HEVC video. |
| [Read the screen](live/session.py) | A [patched vLLM engine](live/vllm.patch) can process a frame before the instruction arrives. Live uses gaps between turns to [compact older screenshots](live/README.md#context-and-timing). |
| [Decode](q4/kern/) | Qwen4 proposes up to five tokens with multi-token prediction. A custom CUDA kernel checks the draft alongside the current token in one pass. |
| Execute | The [Python](live/ril.py) and [Swift](live/mac/Sources/Live/Ril.swift) parsers emit text as it arrives and dispatch each complete action. |

Read the [engineering walkthrough](https://cmu-l3.github.io/blog/2026/flashcua/#efficient-kernels) or follow the [developer guide](docs/development.md) to rebuild the vLLM patches, compile the CUDA kernels and run the tests.

## Models and results

[![FlashCUA and Skydive playing Human Benchmark Aim Trainer side by side at normal speed](docs/aim-trainer.gif)](https://cmu-l3.github.io/blog/2026/flashcua/#qual-aim)

**Aim Trainer at 1× speed.** Across 30 targets, FlashCUA averaged **219 ms per target** with Qwen4, compared with **504 ms** for Skydive. The next target appears only after a hit, so the [game clock](https://cmu-l3.github.io/blog/2026/flashcua/#results-reaction) also includes the wait for the browser to draw it and the client to capture it.

Each [Aim Trainer time](https://cmu-l3.github.io/blog/2026/flashcua/#results-reaction) is an average over 30 targets. Use `LIVE_MODEL` to select a [serving profile](live/README.md#profiles).

| Model | Time per target | `LIVE_MODEL` | GPUs per worker |
| --- | ---: | --- | --- |
| [Qwen4-35B-A3B](q4/) | **219&nbsp;ms** | `qwen4` | 1 × B300 or B200 |
| [DeepSeek-V4.1-Flash-1214](deepseek/) | 225&nbsp;ms | `deepseek` | 4 × B300 by default |
| [Inkling 2 Small](inkling/) | 235&nbsp;ms | `inkling` | 2 × B300 |
| [Muse Glimmer 1.5 30B](glimmer/) | 383&nbsp;ms | `glimmer` | 1 × B300 |

Inkling can place clicks [about 40 pixels above or below the target](https://cmu-l3.github.io/blog/2026/flashcua/#limitations). The quickstart tests coordinate mapping with fixed replies. It cannot measure how accurately a model picks a target.

## Citation

If you use FlashCUA in your research, please cite the [blog post](https://cmu-l3.github.io/blog/2026/flashcua/).

```bibtex
@misc{aggarwal2026flashcua,
  title  = {{FlashCUA}: Turning Open-Source {VLMs} into Real-Time Computer-Use},
  author = {Aggarwal, Pranjal and Welleck, Sean},
  year   = {2026},
  url    = {https://cmu-l3.github.io/blog/2026/flashcua/}
}
```

## License

FlashCUA is licensed under the [Apache License, Version 2.0](LICENSE). Third-party code and separately distributed model weights retain their own licenses. See [NOTICE](NOTICE) for third-party credits and license files.
