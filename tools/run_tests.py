"""Zero-dependency test runner compatible with pytest-style tests (including tmp_path fixture)."""

from __future__ import annotations

import importlib.util
import inspect
import sys
import tempfile
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def run_all() -> int:
    tests_dir = ROOT / "tests"
    passed = 0
    failed = 0
    for file_path in sorted(tests_dir.glob("test_*.py")):
        spec = importlib.util.spec_from_file_location(file_path.stem, file_path)
        if spec is None or spec.loader is None:
            continue
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        for name, obj in inspect.getmembers(mod, inspect.isfunction):
            if not name.startswith("test_"):
                continue
            sig = inspect.signature(obj)
            try:
                if "tmp_path" in sig.parameters:
                    with tempfile.TemporaryDirectory(prefix=f"omv_{name}_") as td:
                        obj(Path(td))
                else:
                    obj()
                print(f"[PASS] {file_path.name}::{name}")
                passed += 1
            except Exception:
                print(f"[FAIL] {file_path.name}::{name}")
                traceback.print_exc()
                failed += 1
    print(f"\nSummary: {passed} passed, {failed} failed")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(run_all())
