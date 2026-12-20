import os
import json, pickle
import numpy as np
V5 = os.path.join(os.environ.get("PROJECT_ROOT", ".."), "experiments/v5")
out = {}
for p in ("year1", "ext_a", "ext_b", "ext_c"):
    days = pickle.load(open(f"{V5}/{p}.pkl", "rb"))["days"]
    c = np.array([d["physics"]["contrast_nodes"] for d in days], float)
    c = c[np.isfinite(c)]
    out[p] = {"days": int(len(c)), "min": round(float(c.min()), 3), "median": round(float(np.median(c)), 3), "max": round(float(c.max()), 3)}
print(json.dumps(out, indent=1)); json.dump(out, open("units_check.json", "w"), indent=1)
