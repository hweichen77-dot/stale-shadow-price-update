import pickle
import sys

import numpy as np
import pandas as pd

mine = pickle.load(open(sys.argv[1], "rb"))
locked = {d["date"]: d for d in pickle.load(open("../../experiments/v4/confirm_pair60.pkl", "rb"))}
METHODS = ["last", "update", "unbounded", "raw", "twelve", "stale", "inverse"]
rows = []
for a in mine:
    b = locked[a["date"]]
    for m in METHODS:
        x, y = a["methods"][m], b["methods"][m]
        row = {"date": a["date"], "method": m, "runs": a["n"], "runs_locked": b["n"], "known_locked": int(np.sum(b["known"])), "size": a["size"], "size_locked": b["size"], "nodes": a["nodes"], "nodes_locked": b["nodes"]}
        for k in ["score", "mae", "cover", "width"]:
            u, v = float(np.mean(x[k])), float(np.mean(np.asarray(y[k], float)))
            row[k], row[k + "_locked"], row[k + "_rel"] = u, v, (u - v) / v if v else float(u != v)
        if len(x["score"]) == len(y["score"]):
            row["run_max_abs"] = float(np.abs(np.asarray(x["score"]) - np.asarray(y["score"])).max())
        rows.append(row)
t = pd.DataFrame(rows)
t.to_csv(sys.argv[1].replace(".pkl", "_compare.csv"), index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
d = t.drop_duplicates("date")
print("run/size/node mismatches", int((d.runs != d.runs_locked).sum()), int((d["size"] != d.size_locked).sum()), int((d.nodes != d.nodes_locked).sum()), "of", len(d))
print(d[["date", "runs", "runs_locked", "known_locked", "size", "size_locked", "nodes", "nodes_locked"]][(d.runs != d.runs_locked) | (d["size"] != d.size_locked) | (d.nodes != d.nodes_locked)].to_string())
g = t.groupby("method", sort=False)
print(pd.DataFrame({"score": g.score.mean(), "locked": g.score_locked.mean(), "max|rel score|": g.score_rel.apply(lambda s: s.abs().max()), "med|rel score|": g.score_rel.apply(lambda s: s.abs().median()), "max|rel mae|": g.mae_rel.apply(lambda s: s.abs().max()), "max|d cover|": g.apply(lambda s: (s.cover - s.cover_locked).abs().max()), "max|rel width|": g.width_rel.apply(lambda s: s.abs().max()), "max per-run": g.run_max_abs.max() if "run_max_abs" in t else 0}).to_string())
if len(sys.argv) > 2:
    for m in METHODS:
        print(m)
        print(t[t.method == m][["date", "score", "score_locked", "score_rel", "mae", "mae_locked", "cover", "cover_locked", "width", "width_locked"]].to_string())
