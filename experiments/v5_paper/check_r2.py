import ast
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LEAK_LOG = ROOT.parent / "pgai_v4" / "cleanroom" / "leak_test.log"
sys.path[:0] = [str(ROOT / "v5"), str(ROOT / "v4_paper"), str(ROOT / "v4")]
import derive
from data import label_matrix

PERIODS = {"year1": ("confirm", "2024-09-01", "2025-08-31"), "a": ("ext_a", "2025-09-02", "2025-12-04"), "b": ("ext_b", "2025-12-05", "2026-08-27"), "c": ("ext_c", "2026-08-28", "2026-10-31")}
out = {}
for key, (prefix, start, end) in PERIODS.items():
    with open(ROOT / "v4" / f"{prefix}_panel.pkl", "rb") as handle:
        panel = pickle.load(handle)
    labels = panel.labels
    local = pd.DatetimeIndex(labels["time"]).tz_convert("US/Central")
    sub = labels[(local >= pd.Timestamp(start, tz="US/Central")) & (local < pd.Timestamp(end, tz="US/Central") + pd.Timedelta(days=1))]
    excess = sub["price"] - sub["cap"]
    row = {"rows": int(len(sub)), "max_price_minus_cap": float(excess.max()), "min_price": float(sub["price"].min()), "rows_above_cap_exact": int((excess > 0).sum())}
    if key in ("year1", "b"):
        names, theta, caps = label_matrix(panel, "pair")
        spread = np.nanmax(panel.prices, axis=1).astype(float) - np.nanmin(panel.prices, axis=1)
        inside = (panel.local_day >= start) & (panel.local_day <= end)
        flat = (spread < 0.005) & inside
        flat_pos = flat & (theta > 0).any(axis=1)
        row["flat_positive_runs"] = int(flat_pos.sum())
        totals = theta[flat_pos].sum(axis=1)
        row["flat_positive_total_above_1"] = int((totals > 1).sum())
        targets = np.where((theta[flat] > 1).any(axis=0))[0]
        per = {str(names[t]): int((flat & (theta[:, t] > 0)).sum()) for t in targets}
        union = flat & (theta[:, targets] > 0).any(axis=1)
        row["blind_targets"] = per
        row["blind_sum"] = int(sum(per.values()))
        row["blind_union"] = int(union.sum())
        hh = int(np.where(names == "HHGTOM_1|BASE CASE")[0][0])
        row["hh_flat_runs"] = int((flat & (theta[:, hh] > 0)).sum())
        row["hh_flat_only_positive"] = bool(((theta[flat & (theta[:, hh] > 0)] > 0).sum(axis=1) == 1).all())
    out[key] = row
    print(key, row, flush=True)
    del panel
rows = [line.split(" runs ")[0] for line in LEAK_LOG.read_text().splitlines() if " runs " in line]
changes = [max(ast.literal_eval(line[line.index("{"):]).values()) for line in LEAK_LOG.read_text().splitlines() if " runs " in line]
out["leak"] = {"days": len(set(rows)), "max_change": float(max(changes))}
(HERE / "r2_checks.json").write_text(json.dumps(out, indent=1))
