import os
import json, pickle, sys
import numpy as np
V5 = os.path.join(os.environ.get("PROJECT_ROOT", ".."), "experiments/v5")
out = {}
for period in ("year1", "ext_a", "ext_b", "ext_c"):
    days = pickle.load(open(f"{V5}/{period}.pkl", "rb"))["days"]
    rec = {}
    for m in ("update", "last"):
        groups = np.sum([d["methods"][m]["groups"] for d in days], axis=0)
        active = np.sum([d["methods"][m]["active"] for d in days], axis=0)
        binding = np.sum([d["methods"][m]["binding"] for d in days], axis=0)
        tp, fp, fn = (int(v) for v in binding)
        prec, rec_ = tp / (tp + fp), tp / (tp + fn)
        rec[m] = {"groups_n_in_below_above": groups.tolist(),
                  "group_cover": [round(g[1] / g[0], 4) if g[0] else None for g in groups],
                  "overall_cover": round(float(groups[:, 1].sum() / groups[:, 0].sum()), 4),
                  "active_cover": round(float(active[1] / active[0]), 4), "active_n": int(active[0]),
                  "tp_fp_fn": [tp, fp, fn], "precision": round(prec, 3), "recall": round(rec_, 3), "f1": round(2 * prec * rec_ / (prec + rec_), 3)}
    out[period] = rec
json.dump(out, open("tallies.json", "w"), indent=1)
for p, r in out.items():
    print(p)
    for m, v in r.items():
        print("  ", m, "groups cover", v["group_cover"], "n", [g[0] for g in v["groups_n_in_below_above"]], "overall", v["overall_cover"], "active", v["active_cover"], "P/R/F1", v["precision"], v["recall"], v["f1"], "TP/FP/FN", v["tp_fp_fn"])
