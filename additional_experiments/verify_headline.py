import os
import json, pickle, sys
import numpy as np
V = os.path.join(os.environ.get("PROJECT_ROOT", ".."), "experiments")
sys.path.insert(0, f"{V}/v4")
import stats


def load(path):
    d = pickle.load(open(path, "rb"))
    return d["days"] if isinstance(d, dict) else d


def mean_score(days, m):
    return float(sum(d["methods"][m]["score"][d["known"]].sum() for d in days) / sum(d["known"].sum() for d in days))


def cover(days, m):
    return float(sum(d["methods"][m]["cover_active"][d["known"]].sum() for d in days) / sum(d["methods"][m]["n_active"][d["known"]].sum() for d in days))


out = {}
for period, locked, rerun in (("Y", "v4/confirm_pair60.pkl", "v5/year1.pkl"), ("B", "v4/ext_b_pair60.pkl", "v5/ext_b.pkl")):
    L, R = load(f"{V}/{locked}"), load(f"{V}/{rerun}")
    g = lambda days, m: {k: (round(v, 2) if k != "p" else v) for k, v in stats.relative_gain(days, m, "last").items()}
    out[period] = {"days": len(L), "score_update": round(mean_score(L, "update"), 2), "score_last": round(mean_score(L, "last"), 2),
                   "score_trees": round(mean_score(L, "trees"), 2), "gain_update": g(L, "update"), "gain_trees": g(L, "trees"),
                   "coverage_above_1_update": round(cover(L, "update"), 4), "coverage_above_1_last": round(cover(L, "last"), 4),
                   "crossfit_gain": g(R, "crossfit"), "crossfit_coverage_above_1_report": json.load(open(f"{V}/v5/{rerun.split("/")[1].split(".")[0]}_report.json"))["methods"]["crossfit"]["active"]["cover"]["value"],
                   "rerun_update_score_equals_locked": bool(np.allclose(np.concatenate([d["methods"]["update"]["score"] for d in R]), np.concatenate([d["methods"]["update"]["score"] for d in L]), rtol=1e-9, atol=1e-9))}
    print(period, json.dumps(out[period]))
json.dump(out, open("verify_headline.json", "w"), indent=1)
