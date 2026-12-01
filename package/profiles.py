"""Data-driven voice profile loader, path resolver, and hot-reload store."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .i18n import localized_display_name

VALID_VC_ENGINES = {"applio_rvc", "disabled"}
VALID_TTS_ENGINES = {"gpt_sovits", "fish_speech", "http_custom", "disabled"}


def _clean_path_str(raw: Any) -> str:
    if raw is None:
        return ""
    return str(raw).strip().strip('"').strip("'")


def resolve_user_path(raw: str, base_dir: Path | None = None) -> str:
    """Resolve absolute or relative path safely, preserving UTF-8 / CJK characters."""
    cleaned = _clean_path_str(raw)
    if not cleaned:
        return ""
    expanded = os.path.expandvars(os.path.expanduser(cleaned))
    candidate = Path(expanded)
    if candidate.is_absolute():
        return str(candidate)
    if base_dir is not None:
        return str((base_dir / candidate).resolve())
    return str(candidate.resolve())


@dataclass(frozen=True)
class VCProfileConfig:
    enabled: bool = False
    engine: str = "applio_rvc"
    model_path: str = ""
    index_path: str = ""
    pitch: int = 0
    index_rate: float = 0.5
    protect: float = 0.33
    volume_envelope: float = 1.0
    f0_method: str = "rmvpe"
    sid: int = 0


@dataclass(frozen=True)
class TTSProfileConfig:
    enabled: bool = False
    engine: str = "gpt_sovits"
    gpt_weights: str = ""
    sovits_weights: str = ""
    ref_audio: str = ""
    aux_ref_audios: tuple[str, ...] = ()
    ref_text: str = ""
    ref_lang: str = "zh"
    target_lang: str = "zh"
    speed: float = 1.0
    top_k: int = 15
    top_p: float = 1.0
    temperature: float = 1.0
    text_split_method: str = "cut5"
    voice_name: str = ""
    reference_id: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class VoiceProfile:
    id: str
    display_names: dict[str, str] = field(default_factory=dict)
    vc: VCProfileConfig = field(default_factory=VCProfileConfig)
    tts: TTSProfileConfig = field(default_factory=TTSProfileConfig)

    def label(self, language: str = "zh-CN") -> str:
        return localized_display_name(self.display_names, self.id, language)


def validate_profiles_document(doc: Any) -> list[str]:
    """Pure, side-effect-free validation of a parsed profiles.json document."""
    errors: list[str] = []
    if not isinstance(doc, dict):
        return ["profiles root must be a JSON object"]
    schema_version = doc.get("schema_version", 1)
    if schema_version != 1:
        errors.append(f"unsupported profiles schema_version: {schema_version}")
    profiles = doc.get("profiles")
    if not isinstance(profiles, list):
        errors.append("'profiles' must be a list")
        return errors
    seen_ids: set[str] = set()
    for idx, entry in enumerate(profiles):
        if not isinstance(entry, dict):
            errors.append(f"profiles[{idx}] must be an object")
            continue
        pid = entry.get("id")
        if not isinstance(pid, str) or not pid.strip():
            errors.append(f"profiles[{idx}].id must be a non-empty string")
            continue
        if pid in seen_ids:
            errors.append(f"duplicate profile id: {pid}")
        seen_ids.add(pid)
        vc = entry.get("vc")
        if vc is not None:
            if not isinstance(vc, dict):
                errors.append(f"profile '{pid}': vc must be an object")
            else:
                eng = vc.get("engine", "applio_rvc")
                if eng not in VALID_VC_ENGINES:
                    errors.append(f"profile '{pid}': unsupported vc engine '{eng}'")
        tts = entry.get("tts")
        if tts is not None:
            if not isinstance(tts, dict):
                errors.append(f"profile '{pid}': tts must be an object")
            else:
                eng = tts.get("engine", "gpt_sovits")
                if eng not in VALID_TTS_ENGINES:
                    errors.append(f"profile '{pid}': unsupported tts engine '{eng}'")
    return errors


class ProfileStore:
    """Thread-safe holder for loaded voice profiles with hot-reload support."""

    def __init__(self) -> None:
        self.profiles: dict[str, VoiceProfile] = {}
        self.order: list[str] = []
        self.source_path: Path | None = None
        self.last_error: str = ""

    @staticmethod
    def default_profiles_path() -> Path:
        env_path = os.environ.get("OMNIVOICE_PROFILES_PATH", "").strip()
        if env_path:
            return Path(env_path).expanduser().resolve()
        return (Path(__file__).resolve().parent / "profiles.json").resolve()

    def load_from_settings(self, settings: dict[str, Any]) -> tuple[bool, str]:
        raw_path = _clean_path_str(settings.get("profiles_path", ""))
        path = Path(os.path.expandvars(os.path.expanduser(raw_path))).resolve() if raw_path else self.default_profiles_path()
        models_override = _clean_path_str(settings.get("models_root_dir", ""))
        refs_override = _clean_path_str(settings.get("refs_root_dir", ""))
        return self.load_file(path, models_root_override=models_override, refs_root_override=refs_override)

    def load_file(
        self,
        path: Path | str,
        *,
        models_root_override: str = "",
        refs_root_override: str = "",
    ) -> tuple[bool, str]:
        file_path = Path(path)
        self.source_path = file_path
        if not file_path.is_file():
            self.profiles = {}
            self.order = []
            self.last_error = f"profiles file not found: {file_path}"
            return False, self.last_error
        try:
            doc = json.loads(file_path.read_text(encoding="utf-8-sig"))
        except Exception as exc:
            self.last_error = f"failed to parse profiles JSON: {exc}"
            return False, self.last_error

        errors = validate_profiles_document(doc)
        if errors:
            self.last_error = "; ".join(errors)
            return False, self.last_error

        profile_dir = file_path.parent
        base_dirs = doc.get("base_dirs") if isinstance(doc.get("base_dirs"), dict) else {}
        doc_models_root = _clean_path_str(base_dirs.get("models_root", ""))
        doc_refs_root = _clean_path_str(base_dirs.get("refs_root", ""))

        if models_root_override:
            models_base = Path(resolve_user_path(models_root_override, profile_dir))
        elif doc_models_root:
            models_base = Path(resolve_user_path(doc_models_root, profile_dir))
        else:
            models_base = profile_dir

        if refs_root_override:
            refs_base = Path(resolve_user_path(refs_root_override, profile_dir))
        elif doc_refs_root:
            refs_base = Path(resolve_user_path(doc_refs_root, profile_dir))
        else:
            refs_base = profile_dir

        loaded: dict[str, VoiceProfile] = {}
        order: list[str] = []
        for entry in doc.get("profiles", []):
            pid = str(entry["id"]).strip()
            disp = entry.get("display_names") if isinstance(entry.get("display_names"), dict) else {}
            display_names = {str(k): str(v) for k, v in disp.items() if isinstance(v, str)}

            vc_raw = entry.get("vc") if isinstance(entry.get("vc"), dict) else {}
            vc_cfg = VCProfileConfig(
                enabled=bool(vc_raw.get("enabled", False)),
                engine=str(vc_raw.get("engine", "applio_rvc")),
                model_path=resolve_user_path(vc_raw.get("model_path", ""), models_base),
                index_path=resolve_user_path(vc_raw.get("index_path", ""), models_base),
                pitch=int(vc_raw.get("pitch", 0)),
                index_rate=float(vc_raw.get("index_rate", 0.5)),
                protect=float(vc_raw.get("protect", 0.33)),
                volume_envelope=float(vc_raw.get("volume_envelope", 1.0)),
                f0_method=str(vc_raw.get("f0_method", "rmvpe")),
                sid=int(vc_raw.get("sid", 0)),
            )

            tts_raw = entry.get("tts") if isinstance(entry.get("tts"), dict) else {}
            aux_list = tts_raw.get("aux_ref_audios", [])
            aux_resolved = tuple(
                resolve_user_path(item, refs_base)
                for item in (aux_list if isinstance(aux_list, list) else [])
                if _clean_path_str(item)
            )
            known_tts_keys = {
                "enabled",
                "engine",
                "gpt_weights",
                "sovits_weights",
                "ref_audio",
                "aux_ref_audios",
                "ref_text",
                "ref_lang",
                "target_lang",
                "speed",
                "top_k",
                "top_p",
                "temperature",
                "text_split_method",
                "voice_name",
                "reference_id",
            }
            extra = {k: v for k, v in tts_raw.items() if k not in known_tts_keys}
            tts_cfg = TTSProfileConfig(
                enabled=bool(tts_raw.get("enabled", False)),
                engine=str(tts_raw.get("engine", "gpt_sovits")),
                gpt_weights=resolve_user_path(tts_raw.get("gpt_weights", ""), models_base),
                sovits_weights=resolve_user_path(tts_raw.get("sovits_weights", ""), models_base),
                ref_audio=resolve_user_path(tts_raw.get("ref_audio", ""), refs_base),
                aux_ref_audios=aux_resolved,
                ref_text=str(tts_raw.get("ref_text", "")),
                ref_lang=str(tts_raw.get("ref_lang", "zh")),
                target_lang=str(tts_raw.get("target_lang", "zh")),
                speed=float(tts_raw.get("speed", 1.0)),
                top_k=int(tts_raw.get("top_k", 15)),
                top_p=float(tts_raw.get("top_p", 1.0)),
                temperature=float(tts_raw.get("temperature", 1.0)),
                text_split_method=str(tts_raw.get("text_split_method", "cut5")),
                voice_name=str(tts_raw.get("voice_name", pid)),
                reference_id=str(tts_raw.get("reference_id", "")),
                extra=extra,
            )

            loaded[pid] = VoiceProfile(id=pid, display_names=display_names, vc=vc_cfg, tts=tts_cfg)
            order.append(pid)

        self.profiles = loaded
        self.order = order
        self.last_error = ""
        return True, ""

    def get(self, profile_id: str) -> VoiceProfile | None:
        if not profile_id:
            return None
        key = profile_id.strip()
        if not key:
            return None
        exact = self.profiles.get(key)
        if exact is not None:
            return exact
        # Allow matching by localized display name (exact, case-insensitive, or unique substring)
        low = key.casefold()
        for pid in self.order:
            prof = self.profiles[pid]
            if pid.casefold() == low:
                return prof
            for label in prof.display_names.values():
                if label.strip().casefold() == low:
                    return prof
        partial_hits = [
            self.profiles[pid]
            for pid in self.order
            if any(low in label.casefold() for label in self.profiles[pid].display_names.values())
        ]
        if len(partial_hits) == 1:
            return partial_hits[0]
        return None

    def resolve_vc_profile(self, preferred_id: str) -> VoiceProfile | None:
        if preferred_id:
            prof = self.get(preferred_id)
            if prof and prof.vc.enabled:
                return prof
        for pid in self.order:
            prof = self.profiles[pid]
            if prof.vc.enabled:
                return prof
        return None

    def resolve_tts_profile(self, preferred_id: str, fallback_id: str = "") -> VoiceProfile | None:
        for candidate in (preferred_id, fallback_id):
            if candidate:
                prof = self.get(candidate)
                if prof and prof.tts.enabled:
                    return prof
        for pid in self.order:
            prof = self.profiles[pid]
            if prof.tts.enabled:
                return prof
        return None

    def inspect_profiles(self, language: str = "zh-CN") -> list[dict[str, Any]]:
        """Inspect resolved file existence for each loaded profile (for scan_profiles action)."""
        summary: list[dict[str, Any]] = []
        for pid in self.order:
            prof = self.profiles[pid]
            missing: list[str] = []
            if prof.vc.enabled:
                if prof.vc.model_path and not Path(prof.vc.model_path).is_file():
                    missing.append(f"vc.model_path:{prof.vc.model_path}")
                if prof.vc.index_path and not Path(prof.vc.index_path).is_file():
                    missing.append(f"vc.index_path:{prof.vc.index_path}")
            if prof.tts.enabled:
                if prof.tts.gpt_weights and not Path(prof.tts.gpt_weights).is_file():
                    missing.append(f"tts.gpt_weights:{prof.tts.gpt_weights}")
                if prof.tts.sovits_weights and not Path(prof.tts.sovits_weights).is_file():
                    missing.append(f"tts.sovits_weights:{prof.tts.sovits_weights}")
                if prof.tts.ref_audio and not Path(prof.tts.ref_audio).is_file():
                    missing.append(f"tts.ref_audio:{prof.tts.ref_audio}")
            summary.append(
                {
                    "id": prof.id,
                    "label": prof.label(language),
                    "vc_enabled": prof.vc.enabled,
                    "vc_engine": prof.vc.engine if prof.vc.enabled else "disabled",
                    "tts_enabled": prof.tts.enabled,
                    "tts_engine": prof.tts.engine if prof.tts.enabled else "disabled",
                    "missing_files": missing,
                    "ready": len(missing) == 0,
                }
            )
        return summary
