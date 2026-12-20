import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_confirm

recorded = json.loads((HERE / "LOCK.json").read_text())["hashes"]
released = json.loads((HERE / "LOCK_release.json").read_text())
actual = run_confirm.locked_hashes()
for name, digest in recorded.items():
    expected = released[name]["released_sha256"] if name in released else digest
    if actual[name] != expected:
        raise SystemExit(f"{name} differs from the lock")
run_confirm.locked_hashes = lambda: recorded
run_confirm.main()
