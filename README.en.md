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
- **3-Way Split Audio Outputs & Built-in Local Live Console**:
  - Exposes 3 inputs (`audio`, `text`, `asr_text`) and 3 independent audio outputs (`audio` for passthrough/Mode 1 VC, optional `tts_audio` for Mode 2 manual TTS, optional `asr_tts_audio` for Mode 3 ASR-to-TTS) plus `status_text`. Wire per-track `core.volume` and route any track directly to headphones or virtual mic on the graph (falls back to single-output mix when split ports are unconnected).
  - Includes a zero-dependency loopback-only web console (`http://127.0.0.1:9895`) with dynamic localized voice dropdowns per mode, instant hot mode/mute/pitch switching, and quick manual TTS input.
- **First-Class Engine Support + Extensible Adapters**:
  - **Applio RVC**: Reuses your local Applio Python/CUDA runtime with a bundled lightweight binary streaming worker — no Gradio UI clicks required.
  - **GPT-SoVITS (`api_v2.py`)**: Streaming WAV decoding for low time-to-first-audio and on-demand `/set_gpt_weights` + `/set_sovits_weights` hot-swapping (`v2 / v2Pro / v2ProPlus / v4 / v5`).
  - **Fish Speech (`api_server.py`)**: Zero-shot voice cloning via `/v1/tts`.
  - **Custom HTTP TTS Template**: Connect community engines (CosyVoice, OpenAI-compatible TTS proxies, etc.) without touching module code.
- **Clean 3×3 Default UI & Hybrid Connection Modes (`connection_mode`)**:
  - Only **9 essential controls (clean 3×3 grid)** and **2 zero-input buttons** (Open Live Console / Check Backends & Profiles) are shown by default; local directories, voice profiles, external URLs, and tuning controls tuck neatly into 2 collapsible drawers.
  - **`auto` (Default: External First, Local Fallback)**: Automatically detects and attaches to already-running external RVC / GPT-SoVITS / Fish Speech services (never duplicates ports or kills external servers); seamlessly falls back to local managed subprocesses when no external server is running and local directories are configured.
  - **`external_only` (Thin Adapter Mode)**: Never spawns local subprocesses; connects purely to externally managed servers (see [`examples/launch-backends.example.ps1`](examples/launch-backends.example.ps1)).
  - **`local_managed` (Managed Subprocess & 3A Game VRAM Release)**: Automatically launches windowless local backends (`CREATE_NO_WINDOW`) with Windows Job Object cleanup, supports `fast_switch` (stay warm) and `game_saver` (auto-unload managed backends on idle passthrough to free 100% GPU VRAM), plus an instant hot toggle to release VRAM.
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

### 2. Connect Your Backends (Default `auto` Hybrid Mode)

- `connection_mode`: Defaults to `auto` (connects to already-running external servers first; falls back to local managed spawning if none is detected). Can also be set to `external_only` or `local_managed`.
- `show_local_managed`: Toggle open to configure local engine folders (`applio_root_dir`, `gptsovits_root_dir`, `fish_root_dir`), `profiles_path`, and per-track voice profile IDs.
- `show_advanced_settings`: Toggle open to configure external URLs (`applio_base_url`, `gptsovits_base_url`, etc.), mixing strategy, pitch offset, engine selection, Mode 3 ASR, and timeouts.
- `performance_mode`: Choose `fast_switch` (stay warm) or `game_saver` (auto-unload managed local processes on idle passthrough).

See [`examples/launch-backends.example.ps1`](examples/launch-backends.example.ps1) for a ready-to-adapt external launcher script.

### 3. Built-in Control Action

- `check_backends`: One-click zero-input diagnostic that inspects external server connectivity, local fallback readiness (`external_connected` / `local_fallback_ready` / `offline_unconfigured`), and `profiles.json` status in a single report.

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
