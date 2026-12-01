<div align="center">

<img src="assets/icon.svg" width="72" height="72" alt="OmniVoice Studio">

# 全能声境 · ObliviousMic-OmniVoice

**ObliviousMic 单节点全能语音中枢：原声直通 · 实时变声（RVC）· 独立并行手动 TTS · 语音识别转 TTS**

[简体中文](README.md) | [English](README.en.md)

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![ObliviousMic](https://img.shields.io/badge/ObliviousMic-0.3.0rc1%2B-brightgreen.svg)](https://github.com/Labiey/ObliviousMic)
[![Module API](https://img.shields.io/badge/Module_API-v1-orange.svg)](package/obliviousmic.module.json)

</div>

---

## 核心特性

- **单节点四合一整合**：在 ObliviousMic 画布中只需连线一次，即可随时热切换：
  - **原声直通 (`passthrough`)**：零额外延迟直通麦克风原声。
  - **模式 1 · 实时变声 (`vc`)**：原生对接 **Applio RVC** 本地低延迟流式推理（SOLA + Phase Vocoder 重叠相加），支持运行中热切 `.pth` / `.index` 音色与半音变调。
  - **模式 2 · 独立并行手动 TTS (`text` 端口)**：与主麦通道完全独立并行，说话（原声 / 变声 / 识别转 TTS）的同时可由文字输入触发角色朗读，支持 `mix`（双轨叠加）、`duck`（自动压低主麦）、`solo`（临时静音主麦）三种混音策略与末级软限幅防削波。
  - **模式 3 · 语音识别转 TTS (`asr_tts`)**：双轨兼容，优先直连画布上的官方 Whisper / ASR API 节点（`asr_text` 端口），亦支持内置按需能量 VAD + OpenAI 兼容 `/v1/audio/transcriptions` 接口（仅在模式 3 激活且未静音时工作，零后台空转）。
- **三路独立输入与三路独立音频输出口 + 内置实时 Web 控制台**：
  - 节点提供 3 个输入口（`audio`、`text`、`asr_text`）与 3 个独立音频输出口（`audio` 主麦/变声、`tts_audio` 模式 2 手动 TTS、`asr_tts_audio` 模式 3 识别转 TTS）加 `status_text` 状态字幕。可在画布为每路单独串接官方「音量调节」，并自由分流给虚拟麦或本地耳机监听（未连接分路口时自动回退单口混音兼容旧图）。
  - 内置仅监听 `127.0.0.1` 的零依赖深色实时控制台（默认 `http://127.0.0.1:9895`），动态读取 `profiles.json` 生成三路完全独立的中文下拉角色选择器，支持一键热切模式、半音变调、三路静音与快捷打字朗读，无需二次点击保存。
- **三大主流引擎原生支持 + 可扩展抽象层**：
  - **Applio RVC**：复用本地 Applio 自带 Python/CUDA 环境，内置轻量二进制流式推理 Worker，无需手工打开 Gradio 界面。
  - **GPT-SoVITS (`api_v2.py`)**：支持流式 WAV 分块低首包延迟、`/set_gpt_weights` 与 `/set_sovits_weights` 按需热切权重，兼容 `v2 / v2Pro / v2ProPlus / v4 / v5`。
  - **Fish Speech (`api_server.py`)**：对接 `/v1/tts` 零样本语音克隆。
  - **自定义 HTTP TTS 模板**：支持任意社区引擎（CosyVoice、OpenAI TTS 代理等）。
- **极简 3×3 默认面板 + 混合双模式连接 (`connection_mode`)**：
  - 默认界面仅展示 **9 个高频控制项（3×3 整齐网格）** 与 **2 个零输入一键动作按钮**（打开实时控制台 / 检测服务与角色状态），本地目录、角色档案、外部地址与高级微调全部收进 2 个可展开抽屉。
  - **`auto`（默认：外部优先，本地回退）**：优先探测并直连你本机或远程已经运行中的 RVC / GPT-SoVITS / Fish Speech 服务（绝不重复抢端口、绝不误杀外部进程）；未检测到运行中的外部服务且配置了本地目录时，自动回退到本地后台托管模式。
  - **`external_only`（纯外部薄 Adapter）**：绝不拉起本地子进程，轻量直连外部服务（可配合 [`examples/launch-backends.example.ps1`](examples/launch-backends.example.ps1) 或官方启动器使用）。
  - **`local_managed`（全自动本地托管 + 3A 游戏显存释放）**：后台无黑框自动拉起引擎，退出时通过 Windows Job Object 回收进程树；支持 `fast_switch`（常驻秒切）与 `game_saver`（切回原声空闲后自动卸载受管进程释放 100% 显存），并提供实时热开关「立即释放显存」。
- **零重型依赖 & 中英双语**：仅依赖 ObliviousMic 本体内置环境（`installation.direct: true`），不向本体 `.venv` 写入任何 PyTorch / CUDA 依赖；支持中英双语面板、路径全自定义（兼容中文路径）。

---

## 画布连线示意

```text
麦克风输入 → (可选 降噪节点) ──→ [ 全能声境 · OmniVoice ].audio ──→ 音频输出（耳机 / 虚拟麦克风）
文本输入 (core.text_source) ──→ [ 全能声境 · OmniVoice ].text
(可选 Whisper / ASR API) ─────→ [ 全能声境 · OmniVoice ].asr_text
                                [ 全能声境 · OmniVoice ].status_text ──→ (可选 字幕文本输出 HUD)
```

> `text`、`asr_text` 与 `status_text` 均为可选端口，只需连接你实际使用的功能端口即可。

---

## 安装指南

### 方式一：通过 ObliviousMic 模块库在线安装（推荐）

1. 启动 ObliviousMic（`0.3.0rc1` 及以上版本），打开 WebUI 的 **模块库 → 安装新模块**。
2. 搜索 `OmniVoice` 或 `全能声境`，勾选信任后点击安装即可（无需安装额外 Python 依赖）。

### 方式二：手动导入 `.obmic.zip`

1. 前往本仓库 [Releases](https://github.com/changtianyise12oj/ObliviousMic-OmniVoice/releases) 下载最新的 `io.github.changtianyise12oj.omnivoice-v*.obmic.zip`。
2. 在 ObliviousMic WebUI 中选择 **导入本地模块包（ZIP）** 并信任安装。

---

## 快速配置

### 1. 准备本地角色档案 `profiles.json`

复制仓库中的脱敏模板 [`examples/profiles.example.json`](examples/profiles.example.json) 到任意你喜欢的本地目录（支持绝对路径、相对路径及含中文目录），按你的本地模型填写路径：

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
        "ref_text": "这是一段用于语音克隆参考的示例台词。",
        "ref_lang": "zh",
        "target_lang": "zh",
        "speed": 1.0
      }
    }
  ]
}
```

### 2. 连接后端（推荐默认 `auto` 混合模式）

| 配置项 | 说明 |
| --- | --- |
| `connection_mode` | 默认 `auto`（优先直连外部运行中的服务，未检测到再回退本地托管）；也可切为 `external_only`（仅连外部）或 `local_managed`（本地托管） |
| `show_local_managed` | 勾选展开本地引擎目录（`applio_root_dir`、`gptsovits_root_dir`、`fish_root_dir`）、`profiles.json` 与三路音色热切 ID |
| `show_advanced_settings` | 勾选展开外部服务 URL（`applio_base_url` / `gptsovits_base_url` 等）、混音策略、变调、引擎类型、模式 3 识别与超时微调 |
| `performance_mode` | `fast_switch`（常驻秒切）或 `game_saver`（切回原声空闲后自动卸载受管子进程释放显存） |

> 外部直连用户可参考 [`examples/launch-backends.example.ps1`](examples/launch-backends.example.ps1) 一键启停外部 API 服务；若外部 RVC 服务已加载模型，甚至无需配置 `profiles.json` 即可直接变声。

### 3. 一键检测动作（Control Action）

- **一键检测服务与角色状态 (`check_backends`)**：无需填任何参数，自动读取当前已保存参数，一次性汇报各引擎的实际工作状态（`external_connected` / `local_fallback_ready` / `offline_unconfigured`）以及 `profiles.json` 角色校验结果。

---

## 本地开发与打包

```bash
# 运行完整单元测试与 ObliviousMic SDK 集成测试
<path-to-obliviousmic-venv>/python tools/run_tests.py

# 确定性打包 .obmic.zip 并校验 Manifest/Schema
<path-to-obliviousmic-venv>/python tools/build_release.py
```

---

## 合规与开源协议

- 本项目采用 [Apache-2.0](LICENSE) 协议开源。
- 本仓库**不包含、不分发**任何第三方 AI 模型权重、预训练文件或人物参考音频。所有推理引擎与声音模型均由用户自行合规获取并在本地配置；请遵守相关开源协议及肖像权/声音权法律法规，切勿用于未经授权的商业用途或冒充他人。
