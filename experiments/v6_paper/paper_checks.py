import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
V4 = HERE.parent / "v4"
sys.path.insert(0, str(V4))
import stats

REPEATED_HOURS = {("20241103", 1), ("20241103", 2), ("20251102", 1), ("20251102", 2)}
PERIODS = {"Y": ("confirm", "archive_raw", "2024-09-01", "2025-09-01"), "A": ("ext_a", "archive_ext", "2025-09-02", "2025-12-05"),
           "B": ("ext_b", "archive_ext", "2025-12-05", "2026-08-28"), "C": ("ext_c", "archive_ext", "2026-08-28", "2026-11-01")}


def late_runs(folder, start, end):
    rows = []
    for path in sorted((V4 / folder).glob("lmp_*.json")):
        for doc in json.loads(path.read_text()):
            match = re.search(r"_(\d{8})_(\d{6})", doc["friendlyName"])
            run = pd.to_datetime(match.group(1) + match.group(2), format="%Y%m%d%H%M%S")
            if pd.Timestamp(start) <= run < pd.Timestamp(end) and (match.group(1), run.hour) not in REPEATED_HOURS:
                rows.append((run, pd.Timestamp(doc["postDatetime"])))
    frame = pd.DataFrame(rows, columns=["run", "post"]).sort_values("run").drop_duplicates("run")
    frame["next"] = frame["run"].shift(-1)
    return set(frame.loc[frame["post"] > frame["next"], "run"])


def main():
    out = {}
    for p, (name, folder, start, end) in PERIODS.items():
        late = late_runs(folder, start, end)
        panel = pickle.loads((V4 / f"{name}_panel.pkl").read_bytes())
        days = pickle.loads((V4 / f"{name}_pair60.pkl").read_bytes())
        local = panel.times.tz_convert("US/Central").tz_localize(None).floor("s")
        scored = 0
        for d in days:
            d["ontime"] = np.array([local[i] not in late for i in d["pos"]])
            scored += int((~d["ontime"]).sum())
        out[p] = {"late_runs": len(late), "late_scored": scored, "all": stats.relative_gain(days, "update", "last"),
                  "without_late": stats.relative_gain(days, "update", "last", mask="ontime"),
                  "pair_labels_above_window_cap": {key: sum(d["above_cap"] for d in pickle.loads((V4 / f"{name}_{key}.pkl").read_bytes())) for key in ("pair60", "pair20")}}
    (HERE / "paper_checks.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({p: (v["late_runs"], round(v["without_late"]["gain_pct"] - v["all"]["gain_pct"], 4)) for p, v in out.items()}))


if __name__ == "__main__":
    main()
