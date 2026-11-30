"""Generate repository-root external obliviousmic.module.json with verified GitHub Release metadata."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
INTERNAL_MANIFEST = ROOT_DIR / "package" / "obliviousmic.module.json"
EXTERNAL_MANIFEST = ROOT_DIR / "obliviousmic.module.json"


def _resolve_gh() -> str:
    found = shutil.which("gh")
    if found:
        return found
    default_win = Path(r"C:\Program Files\GitHub CLI\gh.exe")
    if default_win.is_file():
        return str(default_win)
    return "gh"


def _gh_json(endpoint: str) -> dict:
    proc = subprocess.run(
        [_resolve_gh(), "api", endpoint],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return json.loads(proc.stdout)


def main() -> int:
    parser = argparse.ArgumentParser(description="Write root external obliviousmic.module.json")
    parser.add_argument("--repo", required=True, help="GitHub owner/repo, e.g. user/ObliviousMic-OmniVoice")
    parser.add_argument("--tag", required=True, help="Release tag, e.g. v1.0.0")
    parser.add_argument("--zip", required=True, dest="zip_path", help="Path to local .obmic.zip asset")
    args = parser.parse_args()

    zip_file = Path(args.zip_path).resolve()
    if not zip_file.is_file():
        raise FileNotFoundError(f"Archive not found: {zip_file}")
    zip_bytes = zip_file.read_bytes()
    local_size = len(zip_bytes)
    local_sha256 = hashlib.sha256(zip_bytes).hexdigest()

    repo_meta = _gh_json(f"repos/{args.repo}")
    rel_meta = _gh_json(f"repos/{args.repo}/releases/tags/{args.tag}")
    asset = next((a for a in rel_meta.get("assets", []) if a["name"] == zip_file.name), None)
    if asset is None:
        raise RuntimeError(f"Asset '{zip_file.name}' not found on release {args.tag}")
    if int(asset["size"]) != local_size:
        raise RuntimeError(
            f"Asset size mismatch: GitHub={asset['size']} bytes vs local={local_size} bytes"
        )

    internal_doc = json.loads(INTERNAL_MANIFEST.read_text("utf-8"))
    if "distribution" in internal_doc:
        raise RuntimeError("Internal manifest must not contain 'distribution'")

    external_doc = dict(internal_doc)
    external_doc["distribution"] = {
        "repository_id": int(repo_meta["id"]),
        "release_id": int(rel_meta["id"]),
        "asset_id": int(asset["id"]),
        "release": str(args.tag),
        "url": str(asset["browser_download_url"]),
        "bytes": local_size,
        "sha256": local_sha256,
    }

    # Verify strict equality once 'distribution' is stripped
    stripped = {k: v for k, v in external_doc.items() if k != "distribution"}
    if stripped != internal_doc:
        raise RuntimeError("External declaration diverged from internal declaration")

    EXTERNAL_MANIFEST.write_text(
        json.dumps(external_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote verified external declaration to {EXTERNAL_MANIFEST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
