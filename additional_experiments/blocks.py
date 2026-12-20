import os
import json, pickle, sys
import numpy as np
sys.path.insert(0, os.path.join(os.environ.get("PROJECT_ROOT", ".."), "experiments/v4"))
import stats
V4 = os.path.join(os.environ.get("PROJECT_ROOT", ".."), "experiments/v4")
out = {}
for period, name in (("year1", "confirm"), ("A", "ext_a"), ("B", "ext_b"), ("C", "ext_c")):
    days = pickle.load(open(f"{V4}/{name}_pair60.pkl", "rb"))
    days = days["days"] if isinstance(days, dict) else days
    row = {}
    for block in (1, 3, 7, 14, 30):
        stats.BLOCK_DAYS = block
        g = stats.relative_gain(days, "update", "last")
        row[block] = [round(g["gain_pct"], 2), round(g["lo_pct"], 2), round(g["hi_pct"], 2), g["p"]]
    out[period] = row
    print(period, len(days), row)
json.dump(out, open("blocks.json", "w"), indent=1)
