import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "v5_paper"))
from build_spec5 import build

TARGET = HERE.parent.parent / "pgai4e_team_v4" / "spec.json"

if __name__ == "__main__":
    spec = {"base": os.path.relpath(HERE.parent, TARGET.parent), "output": "numbers.tex", "code_dirs": ["v4", "v5", "v4_paper", "v5_paper", "v6_paper"], "numbers": build()}
    TARGET.write_text(json.dumps(spec, indent=1))
    print(len(spec["numbers"]), "numbers in spec")
