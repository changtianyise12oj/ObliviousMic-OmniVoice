"""Unit tests for bilingual i18n and UTF-8 / CJK path voice profile store."""

from __future__ import annotations

import json
from pathlib import Path

from package.i18n import localized_display_name, resolve_language, t
from package.profiles import ProfileStore, validate_profiles_document


def test_i18n_resolution_and_translation() -> None:
    assert resolve_language("zh-CN") == "zh-CN"
    assert resolve_language("en") == "en"
    assert resolve_language("en_US") == "en"
    assert "原声" in t("mode_passthrough", "zh-CN")
    assert "Passthrough" in t("mode_passthrough", "en")
    assert localized_display_name({"zh-CN": "示例甲", "en": "Demo A"}, "fallback", "zh-CN") == "示例甲"
    assert localized_display_name({"zh-CN": "示例甲", "en": "Demo A"}, "fallback", "en") == "Demo A"
    assert localized_display_name({"en": "Only EN"}, "fallback", "zh-CN") == "Only EN"


def test_profiles_utf8_cjk_paths_and_hot_reload(tmp_path: Path) -> None:
    cjk_root = tmp_path / "语音资产目录"
    models_dir = cjk_root / "模型权重"
    refs_dir = cjk_root / "参考干声"
    models_dir.mkdir(parents=True)
    refs_dir.mkdir(parents=True)

    pth = models_dir / "示例角色.pth"
    idx = models_dir / "示例角色.index"
    ckpt = models_dir / "示例角色.ckpt"
    wav = refs_dir / "参考台词.wav"
    for f in (pth, idx, ckpt, wav):
        f.write_bytes(b"stub")

    profiles_file = cjk_root / "profiles.json"
    doc = {
        "schema_version": 1,
        "base_dirs": {"models_root": "模型权重", "refs_root": "参考干声"},
        "profiles": [
            {
                "id": "char_a",
                "display_names": {"zh-CN": "角色甲", "en": "Character A"},
                "vc": {
                    "enabled": True,
                    "engine": "applio_rvc",
                    "model_path": "示例角色.pth",
                    "index_path": "示例角色.index",
                    "pitch": 4,
                },
                "tts": {
                    "enabled": True,
                    "engine": "gpt_sovits",
                    "gpt_weights": "示例角色.ckpt",
                    "sovits_weights": "示例角色.pth",
                    "ref_audio": "参考台词.wav",
                    "ref_text": "你好世界",
                },
            }
        ],
    }
    profiles_file.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")

    store = ProfileStore()
    ok, err = store.load_file(profiles_file)
    assert ok and err == ""
    prof = store.resolve_vc_profile("char_a")
    assert prof is not None
    assert Path(prof.vc.model_path) == pth.resolve()
    assert Path(prof.tts.ref_audio) == wav.resolve()
    assert prof.label("zh-CN") == "角色甲"
    assert prof.label("en") == "Character A"

    inspection = store.inspect_profiles("zh-CN")
    assert len(inspection) == 1
    assert inspection[0]["ready"] is True

    # Hot-reload after editing profile
    doc["profiles"].append(
        {
            "id": "char_b",
            "display_names": {"zh-CN": "角色乙", "en": "Character B"},
            "tts": {"enabled": True, "engine": "fish_speech", "ref_audio": "参考台词.wav"},
        }
    )
    profiles_file.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    ok2, _ = store.load_file(profiles_file)
    assert ok2
    assert store.resolve_tts_profile("char_b") is not None


def test_validate_profiles_document_detects_duplicates_and_bad_engines() -> None:
    errs = validate_profiles_document(
        {
            "schema_version": 1,
            "profiles": [
                {"id": "dup", "vc": {"engine": "invalid_vc"}},
                {"id": "dup", "tts": {"engine": "invalid_tts"}},
            ],
        }
    )
    assert any("duplicate" in e for e in errs)
    assert any("unsupported vc engine" in e for e in errs)
    assert any("unsupported tts engine" in e for e in errs)
