"""Deterministic builder and validator for ObliviousMic .obmic.zip module packages."""

from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
PACKAGE_DIR = ROOT_DIR / "package"
DIST_DIR = ROOT_DIR / "dist"

ALLOWED_EXTENSIONS = {".py", ".json", ".md", ".txt", ".dll", ".so", ".dylib", ".exe"}
ALLOWED_EXACT_NAMES = {"LICENSE", "NOTICE"}
ALLOWED_ASSET_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
EXCLUDED_DIRS = {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
EXCLUDED_FILES = {"profiles.local.json", "profiles.json"}

FIXED_ZIP_TIME = (2026, 1, 1, 0, 0, 0)


def collect_package_files(package_dir: Path) -> list[Path]:
    files: list[Path] = []
    for path in sorted(package_dir.rglob("*")):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(package_dir).parts
        if any(part in EXCLUDED_DIRS for part in rel_parts):
            continue
        if path.name in EXCLUDED_FILES or path.name.endswith(".local.json"):
            continue
        rel_posix = path.relative_to(package_dir).as_posix()
        if rel_posix.startswith("assets/") and path.suffix.lower() in ALLOWED_ASSET_EXTS:
            files.append(path)
            continue
        if path.suffix.lower() in ALLOWED_EXTENSIONS or path.name in ALLOWED_EXACT_NAMES:
            files.append(path)
            continue
        raise ValueError(f"Disallowed file in package/: {rel_posix}")
    return files


def validate_manifest(package_dir: Path) -> dict:
    manifest_path = package_dir / "obliviousmic.module.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing {manifest_path}")
    manifest = json.loads(manifest_path.read_text("utf-8"))
    if "distribution" in manifest:
        raise ValueError("Internal package manifest must NOT include 'distribution'")
    if manifest.get("schema_version") != 1 or manifest.get("package_type") != "module":
        raise ValueError("Manifest must declare schema_version=1 and package_type='module'")

    # Validate against ObliviousMic SDK if available in current Python environment
    try:
        from obliviousmic.sdk.manifest import Manifest, ModuleRegistration

        m = Manifest(manifest)
        settings_schema = json.loads((package_dir / manifest["settings_schema"]).read_text("utf-8"))
        ModuleRegistration(m, settings_schema, lambda: None)
    except ImportError:
        pass
    return manifest


def build_zip(package_dir: Path = PACKAGE_DIR, dist_dir: Path = DIST_DIR) -> tuple[Path, str, int]:
    manifest = validate_manifest(package_dir)
    module_id = manifest["module_id"]
    version = manifest["module_version"]
    dist_dir.mkdir(parents=True, exist_ok=True)
    out_path = dist_dir / f"{module_id}-v{version}.obmic.zip"

    files = collect_package_files(package_dir)
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for file_path in files:
            rel_posix = file_path.relative_to(package_dir).as_posix()
            info = zipfile.ZipInfo(filename=rel_posix, date_time=FIXED_ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            zf.writestr(info, file_path.read_bytes())

    data = out_path.read_bytes()
    sha256 = hashlib.sha256(data).hexdigest()
    return out_path, sha256, len(data)


def main() -> int:
    out_path, sha256, size = build_zip()
    print(
        json.dumps(
            {
                "archive": str(out_path),
                "bytes": size,
                "sha256": sha256,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
