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
- **三路独立热静音**：`mute_mode1`、`mute_mode2`、`mute_mode3` 彼此完全独立，全部支持无爆音淡化热更新（`apply_policy: "hot"`）。
- **三大主流引擎原生支持 + 可扩展抽象层**：
  - **Applio RVC**：复用本地 Applio 自带 Python/CUDA 环境，内置轻量二进制流式推理 Worker，无需手工打开 Gradio 界面。
  - **GPT-SoVITS (`api_v2.py`)**：支持流式 WAV 分块低首包延迟、`/set_gpt_weights` 与 `/set_sovits_weights` 按需热切权重，兼容 `v2 / v2Pro / v2ProPlus / v4 / v5`。
  - **Fish Speech (`api_server.py`)**：对接 `/v1/tts` 零样本语音克隆。
  - **自定义 HTTP TTS 模板**：支持任意社区引擎（CosyVoice、OpenAI TTS 代理等）。
- **后端进程自动托管 & 3A 游戏显存释放双模式**：
  - 应用处理图并启动后自动在后台无黑框拉起所需引擎；模块停止或软件退出时通过 Windows Job Object 彻底回收子进程树，绝不残留僵尸进程。
  - **`fast_switch`（快速切换 · 适合日常开黑）**：引擎常驻显存，切回原声也不卸载，再次切回 AI 模式极速响应。
  - **`game_saver`（游戏节能 · 适合 3A 大作）**：切回原声空闲超过设定秒数后自动关闭并卸载 AI 子进程，将 **100% GPU 显存与 CPU 算力释放给游戏**；再次切回 AI 模式或发送文本时自动异步重新唤醒，全程原声不断流。
  - 提供一键热更新开关与 Control Action「立即卸载所有 AI 后端释放显存」。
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

### 2. 在节点参数面板中填写本地引擎目录

| 配置项 | 说明 |
| --- | --- |
| `profiles_path` | 指向你的 `profiles.json` 路径（修改后可通过 `reload_profiles_token` 不停机热重载） |
| `applio_root_dir` | 本机 Applio RVC 安装目录（自动探测 `runtime/python.exe` 或 `.venv` 并托管流式 Worker） |
| `gptsovits_root_dir` | 本机 GPT-SoVITS 安装目录（含 `api_v2.py`，自动后台启动并托管） |
| `fish_root_dir` | 本机 Fish Speech 安装目录（含 `tools/api_server.py`，自动后台启动并托管） |
| `performance_mode` | `fast_switch`（常驻秒切）或 `game_saver`（切回原声空闲后自动卸载子进程释放显存） |

> 如果你更希望手动或远程运行引擎，可将对应 `*_auto_start` 设为 `false`，并在高级设置中填入 `*_base_url`（例如 `http://127.0.0.1:9880`）。

### 3. 内置控制动作（Actions）

模块提供 4 个控制面动作，可在 ObliviousMic WebUI 中一键执行：

- **检测引擎连通与环境 (`check_backends`)**：检查本地目录、Python 解释器与引擎在线状态。
- **扫描与校验角色档案 (`scan_profiles`)**：解析 `profiles.json` 并逐一校验模型与参考音频文件是否存在。
- **测试 TTS 合成发声 (`test_tts`)**：向当前 TTS 后端发送测试文本，返回音频时长与合成耗时。
- **立即卸载所有 AI 后端释放显存 (`unload_backends`)**：进入大型 3A 游戏前一键秒清显存。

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
