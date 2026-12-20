import pickle, sys
import numpy as np
mine = pickle.load(open(sys.argv[1], "rb"))["days"]
locked = pickle.load(open(sys.argv[2], "rb"))
locked = {d["date"]: d for d in (locked["days"] if isinstance(locked, dict) else locked)}
worst = 0.0
for d in mine:
    L = locked[d["date"]]
    assert np.array_equal(d["pos"], L["pos"]) and np.array_equal(d["known"], L["known"])
    for m in ("update", "last"):
        a, b = d["methods"][m]["score"], L["methods"][m]["score"]
        worst = max(worst, float((np.abs(a - b) / np.maximum(np.abs(b), 1.0)).max()))
print("days", len(mine), "worst relative gap", worst)
assert worst < 1e-9
