"""Tests for obliviousmic.module.json, settings/actions schemas, and deterministic zip build."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

from obliviousmic.package_declaration import read_declaration
from obliviousmic.sdk.manifest import Manifest, ModuleRegistration

from package.runtime import OmniVoiceModule
from tools.build_release import build_zip

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "package"


def test_manifest_and_settings_validate_against_obliviousmic_schemas() -> None:
    doc = read_declaration(PKG, "module")
    assert "distribution" not in doc
    assert doc["module_id"] == "io.github.changtianyise12oj.omnivoice"
    assert not doc["module_id"].startswith(("org.obliviousmic.", "core."))
    assert doc["display_names"]["zh-CN"]
    assert doc["display_names"]["en"]
    assert doc["descriptions"]["zh-CN"]
    assert doc["descriptions"]["en"]
    assert doc["installation"] == {"direct": True}

    manifest = Manifest(doc)
    settings_schema = json.loads((PKG / doc["settings_schema"]).read_text("utf-8"))
    reg = ModuleRegistration(
        manifest,
        settings_schema,
        OmniVoiceModule,
        settings_validator=OmniVoiceModule.validate_settings,
    )
    defaults = reg.settings({})
    assert defaults["main_mode"] == "passthrough"
    assert defaults["connection_mode"] == "auto"
    assert defaults["mute_mode1"] is False
    assert defaults["mute_mode2"] is False
    assert defaults["mute_mode3"] is False
    assert defaults["performance_mode"] == "fast_switch"
    assert defaults["console_enabled"] is True
    assert defaults["console_port"] == 9895
    out_ports = {p["id"]: p for p in doc["ports"]["outputs"]}
    assert "tts_audio" in out_ports and out_ports["tts_audio"].get("optional") is True
    assert "asr_tts_audio" in out_ports and out_ports["asr_tts_audio"].get("optional") is True
    assert "monitor_audio" not in out_ports


def test_settings_enum_labels_have_bilingual_entries() -> None:
    schema = json.loads((PKG / "settings.schema.json").read_text("utf-8"))
    for key, prop in schema["properties"].items():
        if "enum" in prop and "enum_labels" in prop:
            for opt in prop["enum"]:
                label = prop["enum_labels"][opt]
                assert isinstance(label, dict), f"{key}.{opt} enum_label must be localized dict"
                assert "zh-CN" in label and "en" in label


def test_actions_schema_matches_runtime_handlers() -> None:
    from package import runtime as rt

    actions_doc = json.loads((PKG / "actions.schema.json").read_text("utf-8"))
    actions = actions_doc["actions"]
    assert set(actions.keys()) == {"open_console", "check_backends"}
    for name, cfg in actions.items():
        handler = getattr(rt, cfg["handler"], None)
        assert callable(handler), f"Missing callable handler for action {name}"
        assert len(cfg["settings_schema"]["properties"]) == 0

    # Verify default settings panel hides all advanced fields behind 2 categorized collapsible drawers
    settings_schema = json.loads((PKG / "settings.schema.json").read_text("utf-8"))
    drawer_keys = {"show_local_managed", "show_advanced_settings"}
    for key, prop in settings_schema["properties"].items():
        if prop.get("advanced"):
            cond = prop.get("visible_when", {})
            assert any(cond.get(dk) == [True] for dk in drawer_keys), (
                f"Advanced field {key} must be gated by a collapsible drawer toggle"
            )
    defs = {k: v.get("default") for k, v in settings_schema["properties"].items()}
    default_visible = [
        k
        for k, v in settings_schema["properties"].items()
        if all(defs.get(ck) in cv for ck, cv in v.get("visible_when", {}).items())
    ]
    assert len(default_visible) == 15, (
        f"Expected 15 top-level fields (including 10 workbench_control quick controls), got {len(default_visible)}: {default_visible}"
    )


def test_validate_settings_rejects_port_conflict_and_bad_headers() -> None:
    from obliviousmic.sdk import PublicModuleError

    try:
        OmniVoiceModule.validate_settings({"custom_tts_headers_json": "not-json"})
        raise AssertionError("Expected PublicModuleError for invalid headers JSON")
    except PublicModuleError as exc:
        assert exc.code == "invalid_custom_tts_headers"

    try:
        OmniVoiceModule.validate_settings(
            {
                "vc_engine": "applio_rvc",
                "applio_auto_start": True,
                "applio_port": 9880,
                "tts_engine": "gpt_sovits",
                "gptsovits_auto_start": True,
                "gptsovits_port": 9880,
            }
        )
        raise AssertionError("Expected PublicModuleError for backend port conflict")
    except PublicModuleError as exc2:
        assert exc2.code == "backend_port_conflict"

    # external_only mode never spawns local processes so identical default ports are allowed
    OmniVoiceModule.validate_settings(
        {
            "connection_mode": "external_only",
            "vc_engine": "applio_rvc",
            "applio_auto_start": True,
            "applio_port": 9880,
            "tts_engine": "gpt_sovits",
            "gptsovits_auto_start": True,
            "gptsovits_port": 9880,
        }
    )


def test_deterministic_zip_build(tmp_path: Path) -> None:
    out1, sha1, size1 = build_zip(PKG, tmp_path / "run1")
    out2, sha2, size2 = build_zip(PKG, tmp_path / "run2")
    assert sha1 == sha2
    assert size1 == size2
    with zipfile.ZipFile(out1) as zf:
        names = set(zf.namelist())
        assert "obliviousmic.module.json" in names
        assert "settings.schema.json" in names
        assert "actions.schema.json" in names
        assert "runtime.py" in names
        assert "workers/applio_vc_worker.py" in names
        assert not any("__pycache__" in n for n in names)
