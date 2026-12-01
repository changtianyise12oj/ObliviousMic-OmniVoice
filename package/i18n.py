"""Bilingual (zh-CN / en) localization utilities for OmniVoice Studio."""

from __future__ import annotations

import locale
import os
from typing import Any

SUPPORTED_LANGUAGES = ("zh-CN", "en")

_CATALOG: dict[str, dict[str, str]] = {
    "status_ready": {
        "zh-CN": "全能声境已就绪 | 模式：{mode} | 性能：{perf}",
        "en": "OmniVoice ready | Mode: {mode} | Perf: {perf}",
    },
    "status_mode_switched": {
        "zh-CN": "主麦模式切换为：{mode}",
        "en": "Main voice mode switched to: {mode}",
    },
    "status_perf_switched": {
        "zh-CN": "性能策略切换为：{perf}",
        "en": "Performance mode switched to: {perf}",
    },
    "status_waking_backend": {
        "zh-CN": "正在唤醒 {engine} 引擎，请稍候...",
        "en": "Waking up {engine} engine, please wait...",
    },
    "status_backend_ready": {
        "zh-CN": "{engine} 引擎已就绪",
        "en": "{engine} engine is ready",
    },
    "status_backend_ready_external": {
        "zh-CN": "已直连外部 {engine} 服务",
        "en": "Connected to external {engine} service",
    },
    "status_backend_failed": {
        "zh-CN": "{engine} 引擎异常，已安全降级（原声不断流）",
        "en": "{engine} engine unavailable; safely degraded (audio unaffected)",
    },
    "status_backends_unloaded": {
        "zh-CN": "已卸载所有受管 AI 后端并释放显存",
        "en": "All managed AI backends unloaded and VRAM released",
    },
    "status_game_saver_unloaded": {
        "zh-CN": "游戏节能模式：原声空闲超时，已自动释放显存",
        "en": "Game Saver: idle passthrough timeout reached, VRAM released",
    },
    "status_voice_switched": {
        "zh-CN": "{track} 角色已切换为：{voice}",
        "en": "{track} voice switched to: {voice}",
    },
    "status_profiles_reloaded": {
        "zh-CN": "已重新加载角色档案（共 {count} 个）",
        "en": "Reloaded voice profiles ({count} loaded)",
    },
    "status_tts_speaking": {
        "zh-CN": "[{track}] 朗读：{preview}",
        "en": "[{track}] Speaking: {preview}",
    },
    "status_asr_recognized": {
        "zh-CN": "[识别] {preview}",
        "en": "[ASR] {preview}",
    },
    "mode_passthrough": {
        "zh-CN": "原声直通",
        "en": "Passthrough",
    },
    "mode_vc": {
        "zh-CN": "模式 1 实时变声",
        "en": "Mode 1 Realtime VC",
    },
    "mode_asr_tts": {
        "zh-CN": "模式 3 识别转 TTS",
        "en": "Mode 3 ASR-to-TTS",
    },
    "perf_fast_switch": {
        "zh-CN": "快速切换（常驻）",
        "en": "Fast Switch (Warm)",
    },
    "perf_game_saver": {
        "zh-CN": "游戏节能（自动卸显存）",
        "en": "Game Saver (Auto-Unload)",
    },
    "track_mode1": {
        "zh-CN": "模式 1",
        "en": "Mode 1",
    },
    "track_mode2": {
        "zh-CN": "模式 2",
        "en": "Mode 2",
    },
    "track_mode3": {
        "zh-CN": "模式 3",
        "en": "Mode 3",
    },
    "action_check_ok": {
        "zh-CN": "后端检测完成",
        "en": "Backend check completed",
    },
    "action_scan_ok": {
        "zh-CN": "角色档案扫描完成：共 {count} 个角色",
        "en": "Profile scan completed: {count} profiles found",
    },
    "action_scan_missing": {
        "zh-CN": "未找到角色档案文件：{path}",
        "en": "Profiles file not found: {path}",
    },
    "action_tts_ok": {
        "zh-CN": "TTS 测试合成成功（时长 {duration_ms} ms，采样率 {sr} Hz，耗时 {elapsed_ms} ms）",
        "en": "TTS synthesis succeeded (duration {duration_ms} ms, {sr} Hz, elapsed {elapsed_ms} ms)",
    },
    "action_tts_failed": {
        "zh-CN": "TTS 测试失败：{reason}",
        "en": "TTS test failed: {reason}",
    },
    "action_unload_ok": {
        "zh-CN": "已向 {count} 个活跃实例发送显存卸载指令",
        "en": "Sent VRAM unload command to {count} active instance(s)",
    },
    "action_unload_none": {
        "zh-CN": "当前无正在运行的受管 AI 后端实例",
        "en": "No active managed AI backend instances are currently running",
    },
}


def detect_system_language() -> str:
    """Detect framework/system language, defaulting to zh-CN when ambiguous."""
    for env_key in ("OBLIVIOUSMIC_LANGUAGE", "OBLIVIOUSMIC_LANG", "LC_ALL", "LANG"):
        raw = os.environ.get(env_key, "").strip()
        if raw:
            low = raw.lower().replace("_", "-")
            if low.startswith("en"):
                return "en"
            if low.startswith("zh"):
                return "zh-CN"
    try:
        loc = locale.getlocale()[0] or ""
    except Exception:
        loc = ""
    low = loc.lower().replace("_", "-")
    if low.startswith("en"):
        return "en"
    if low.startswith("zh") or "chinese" in low:
        return "zh-CN"
    return "zh-CN"


def resolve_language(preference: str | None) -> str:
    """Resolve user setting ('auto' | 'zh-CN' | 'en') to a supported language code."""
    if preference in SUPPORTED_LANGUAGES:
        return str(preference)
    if isinstance(preference, str):
        low = preference.strip().lower().replace("_", "-")
        if low.startswith("en"):
            return "en"
        if low.startswith("zh"):
            return "zh-CN"
    return detect_system_language()


def t(key: str, language: str = "zh-CN", **kwargs: Any) -> str:
    """Translate a catalog key with zh-CN / en fallback and safe formatting."""
    lang = resolve_language(language)
    entry = _CATALOG.get(key)
    if not entry:
        return key
    template = entry.get(lang) or entry.get("en") or entry.get("zh-CN") or key
    try:
        return template.format(**kwargs)
    except Exception:
        return template


def localized_display_name(
    display_names: dict[str, str] | None,
    fallback: str,
    language: str = "zh-CN",
) -> str:
    """Select localized display name following language -> en -> zh-CN -> fallback."""
    if not isinstance(display_names, dict):
        return fallback
    lang = resolve_language(language)
    return (
        display_names.get(lang)
        or display_names.get("en")
        or display_names.get("zh-CN")
        or fallback
    )
