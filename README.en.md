<div align="center">

<img src="assets/icon.svg" width="72" height="72" alt="OmniVoice Studio">

# OmniVoice Studio · ObliviousMic-OmniVoice

**All-in-One Voice Hub Module for ObliviousMic: Passthrough · Realtime RVC VC · Parallel Manual TTS · ASR-to-TTS**

[简体中文](README.md) | [English](README.en.md)

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![ObliviousMic](https://img.shields.io/badge/ObliviousMic-0.3.0rc1%2B-brightgreen.svg)](https://github.com/Labiey/ObliviousMic)
[![Module API](https://img.shields.io/badge/Module_API-v1-orange.svg)](package/obliviousmic.module.json)

</div>

---

## Key Features

- **Single-Node Unified Voice Hub**: Wire once in the ObliviousMic graph and hot-switch on the fly:
  - **Original Passthrough (`passthrough`)**: Zero extra latency microphone passthrough.
  - **Mode 1 · Realtime Voice Conversion (`vc`)**: Native low-latency streaming integration with **Applio RVC** (SOLA + Phase Vocoder overlap-add), supporting hot-swapping `.pth` / `.index` voice models and live pitch offset.
  - **Mode 2 · Independent Parallel Manual TTS (`text` port)**: Runs concurrently alongside the main voice track (passthrough, Mode 1 VC, or Mode 3 ASR-TTS). Supports `mix` (simultaneous overlay), `duck` (auto-attenuate main mic), and `solo` (temporarily mute main mic) with output soft-limiting.
  - **Mode 3 · ASR-to-TTS (`asr_tts`)**: Dual-track ASR support — consumes the optional `asr_text` port from official Whisper / ASR API graph nodes, or runs an on-demand built-in energy VAD + OpenAI-compatible `/v1/audio/transcriptions` endpoint (active only when Mode 3 is enabled and unmuted).
- **3-Way Independent Hot Mute**: `mute_mode1`, `mute_mode2`, and `mute_mode3` operate independently with click-free cosine crossfades (`apply_policy: "hot"`).
- **First-Class Engine Support + Extensible Adapters**:
  - **Applio RVC**: Reuses your local Applio Python/CUDA runtime with a bundled lightweight binary streaming worker — no Gradio UI clicks required.
  - **GPT-SoVITS (`api_v2.py`)**: Streaming WAV decoding for low time-to-first-audio and on-demand `/set_gpt_weights` + `/set_sovits_weights` hot-swapping (`v2 / v2Pro / v2ProPlus / v4 / v5`).
  - **Fish Speech (`api_server.py`)**: Zero-shot voice cloning via `/v1/tts`.
  - **Custom HTTP TTS Template**: Connect community engines (CosyVoice, OpenAI-compatible TTS proxies, etc.) without touching module code.
- **Managed Subprocess Lifecycle & Dual VRAM Performance Modes**:
  - Automatically launches required local backends windowlessly (`CREATE_NO_WINDOW`) and cleans up the entire process tree on stop/exit via a Windows Job Object (zero zombie processes).
  - **`fast_switch` (Warm Residency)**: Keeps backends resident in VRAM even when switching back to passthrough for instant AI re-engagement.
  - **`game_saver` (3A Game VRAM Release)**: Automatically terminates managed AI backends after a configurable idle passthrough delay, freeing **100% GPU VRAM and CPU** for demanding 3A games, and lazily re-wakes them when AI modes or TTS text are triggered again.
  - Includes a one-click hot toggle and control action to unload all backends immediately.
- **Zero Heavy Dependencies & Full Bilingual Support**: Uses only ObliviousMic's built-in Python environment (`installation.direct: true`) — never installs PyTorch or CUDA into ObliviousMic's `.venv`. Full `zh-CN` / `en` localization and UTF-8 / CJK path support.

---

## Graph Wiring

```text
Mic Input -> (Optional Denoiser) ---> [ OmniVoice Studio ].audio ---> Output Device / Virtual Mic
Text Input (core.text_source) ------> [ OmniVoice Studio ].text
(Optional Whisper / ASR API) -------> [ OmniVoice Studio ].asr_text
                                      [ OmniVoice Studio ].status_text ---> (Optional Subtitle HUD)
```

> `text`, `asr_text`, and `status_text` are optional ports — connect only what you use.

---

## Installation

### Option 1: Install from ObliviousMic Module Discovery (Recommended)

1. Open ObliviousMic (`0.3.0rc1+`) WebUI → **Modules → Install New Module**.
2. Search for `OmniVoice`, review and trust the module, and click **Install**.

### Option 2: Manual `.obmic.zip` Import

1. Download the latest `io.github.changtianyise12oj.omnivoice-v*.obmic.zip` from [Releases](https://github.com/changtianyise12oj/ObliviousMic-OmniVoice/releases).
2. Import the archive in ObliviousMic WebUI and confirm installation.

---

## Quick Setup

### 1. Create Your Local `profiles.json`

Copy [`examples/profiles.example.json`](examples/profiles.example.json) anywhere on disk and point it to your own locally obtained voice models and reference audio files:

```json
{
  "schema_version": 1,
  "base_dirs": {
    "models_root": "models",
    "refs_root": "refs"
  },
  "profiles": [
    {
      "id": "example_voice_a",
      "display_names": {
        "zh-CN": "示例音色 A",
        "en": "Example Voice A"
      },
      "vc": {
        "enabled": true,
        "engine": "applio_rvc",
        "model_path": "example_voice_a/voice.pth",
        "index_path": "example_voice_a/voice.index",
        "pitch": 0,
        "index_rate": 0.5,
        "f0_method": "rmvpe"
      },
      "tts": {
        "enabled": true,
        "engine": "gpt_sovits",
        "gpt_weights": "example_voice_a/example_gpt.ckpt",
        "sovits_weights": "example_voice_a/example_sovits.pth",
        "ref_audio": "example_voice_a/ref_01.wav",
        "ref_text": "Sample reference transcript.",
        "ref_lang": "en",
        "target_lang": "en",
        "speed": 1.0
      }
    }
  ]
}
```

### 2. Configure Engine Directories

- `profiles_path`: Path to your `profiles.json` (supports hot-reload via `reload_profiles_token`).
- `applio_root_dir`: Local Applio RVC installation folder (auto-detects `runtime/python.exe` or `.venv`).
- `gptsovits_root_dir`: Local GPT-SoVITS folder containing `api_v2.py`.
- `fish_root_dir`: Local Fish Speech folder containing `tools/api_server.py`.
- `performance_mode`: Choose `fast_switch` (stay warm) or `game_saver` (auto-unload VRAM on idle passthrough).

To connect to externally managed or remote servers, set `*_auto_start` to `false` and fill in `*_base_url` under Advanced settings.

### 3. Built-in Control Actions

- `check_backends`: Verifies configured directories, detected Python runtimes, and HTTP health.
- `scan_profiles`: Loads and validates every file referenced in `profiles.json`.
- `test_tts`: Runs a quick synthesis probe and reports audio duration, sample rate, and latency.
- `unload_backends`: Immediately stops managed AI subprocesses and frees GPU VRAM.

---

## Development & Packaging

```bash
# Run unit tests & ObliviousMic SDK integration tests
<path-to-obliviousmic-venv>/python tools/run_tests.py

# Deterministically build & validate .obmic.zip
<path-to-obliviousmic-venv>/python tools/build_release.py
```

---

## License & Compliance

- Licensed under the [Apache License 2.0](LICENSE).
- This repository does **not** include or distribute any AI model checkpoints, voice weights, or reference recordings. Users must supply their own lawfully obtained models and comply with all applicable licenses and voice/likeness rights.
