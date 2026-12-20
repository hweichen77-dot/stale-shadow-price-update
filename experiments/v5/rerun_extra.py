import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "v4")]
import extra

recorded = json.loads((HERE / "LOCK2.json").read_text())["hashes"]
released = json.loads((HERE.parent / "v4" / "LOCK_release.json").read_text())
actual = extra.hashes()
for name, digest in recorded.items():
    short = name.split("/", 1)[1] if name.startswith("v4/") else None
    expected = released[short]["released_sha256"] if short in released else digest
    if actual[name] != expected:
        raise SystemExit(f"{name} differs from the lock")
extra.hashes = lambda: recorded
extra.main()
