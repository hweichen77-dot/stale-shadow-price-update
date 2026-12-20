import os
import json, pickle, sys
import numpy as np
V4 = os.path.join(os.environ.get("PROJECT_ROOT", ".."), "experiments/v4")
sys.path.insert(0, V4)
import stats
from silent_runs import silent_mask

PERIODS = {"year1": ("confirm", "orig_y1", "unknown_y1"), "B": ("ext_b", "orig_b", "unknown_b")}


def coverage(days):
    hit = sum(int(d["methods"]["update"]["cover_active"][d["known"]].sum()) for d in days)
    n = sum(int(d["methods"]["update"]["n_active"][d["known"]].sum()) for d in days)
    return round(hit / n, 4)


def gain(days, mask=None):
    g = stats.relative_gain(days, "update", "last", mask=mask)
    return {k: round(v, 3) if k != "p" else v for k, v in g.items()}


out = {}
for period, (panel_name, orig_name, unknown_name) in PERIODS.items():
    panel = pickle.load(open(f"{V4}/{panel_name}_panel.pkl", "rb"))
    silent, _, _ = silent_mask(panel)
    orig = pickle.load(open(f"{orig_name}.pkl", "rb"))["days"]
    unknown = pickle.load(open(f"{unknown_name}.pkl", "rb"))["days"]
    for d in orig:
        d["not_silent"] = ~silent[d["pos"]]
    scored_silent = sum(int((d["known"] & ~d["not_silent"]).sum()) for d in orig)
    out[period] = {
        "days_orig": len(orig), "days_unknown": len(unknown),
        "silent_runs_scored_in_original": scored_silent,
        "scored_runs_original": sum(int(d["known"].sum()) for d in orig),
        "scored_runs_unknown": sum(int(d["known"].sum()) for d in unknown),
        "original": gain(orig), "score_only_exclusion": gain(orig, "not_silent"), "unknown_everywhere": gain(unknown),
        "cover_active_original": coverage(orig), "cover_active_unknown": coverage(unknown),
    }
    print(period, json.dumps(out[period]))
json.dump(out, open("missing_labels.json", "w"), indent=1)
