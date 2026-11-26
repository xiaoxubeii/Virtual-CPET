"""Verify all source-release file bindings using only the Python standard library."""
from pathlib import Path
import hashlib
import json

root = Path(__file__).resolve().parent
expected = json.loads((root / "MANIFEST.json").read_text())["files"]
for name, digest in expected.items():
    path = (root / name).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("Missing or escaping file: " + name)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("File changed: " + name)
for path in root.rglob("*"):
    if not path.is_file():
        continue
    name = path.relative_to(root).as_posix()
    if name == "MANIFEST.json" or "__pycache__" in path.parts or name.startswith((".git/", ".pytest_cache/", ".venv/", "build/")) or any(p.endswith(".egg-info") for p in path.parts):
        continue
    if name not in expected:
        raise ValueError("Unlisted release file: " + name)
print(json.dumps({"status": "verified_source_release", "files": len(expected)}))
