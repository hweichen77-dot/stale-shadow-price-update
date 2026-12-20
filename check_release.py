import filecmp
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP, PAPER, TEAM = HERE / "experiments", HERE / "pgai4e_v5", HERE / "pgai4e_team_v4"
OUTPUTS = [EXP / "v5_paper" / "claims5.json", PAPER / "spec.json", PAPER / "numbers.tex", PAPER / "numbers.ledger.csv"] + sorted((PAPER / "generated").glob("*.tex"))
OUTPUTS += [EXP / "v6_paper" / "claims6.json", TEAM / "spec.json", TEAM / "numbers.tex", TEAM / "numbers.ledger.csv"] + sorted((TEAM / "generated").glob("*.tex"))

with tempfile.TemporaryDirectory() as tmp:
    saved = {}
    for path in OUTPUTS:
        saved[path] = Path(tmp) / f"{len(saved)}_{path.name}"
        shutil.copy2(path, saved[path])
    for step in (["experiments/v5_paper/assert5.py"], ["experiments/v5_paper/build_spec5.py"], ["tools/make_numbers.py", "pgai4e_v5/spec.json"], ["experiments/v5_paper/paper_tables5.py"], ["experiments/v6_paper/assert6.py"], ["experiments/v6_paper/spec6.py"], ["tools/make_numbers.py", "pgai4e_team_v4/spec.json"], ["experiments/v6_paper/tables6.py"], ["verify_scores.py"]):
        subprocess.run([sys.executable, *step], cwd=HERE, check=True, stdout=subprocess.DEVNULL)
    changed = [str(path.relative_to(HERE)) for path in OUTPUTS if not filecmp.cmp(path, saved[path], shallow=False)]
print("all regenerated files identical" if not changed else f"changed: {changed}")
sys.exit(1 if changed else 0)
