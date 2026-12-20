import os
import json, pickle, sys
import numpy as np
V4 = os.path.join(os.environ.get("PROJECT_ROOT", ".."), "experiments/v4")
V5 = os.path.join(os.environ.get("PROJECT_ROOT", ".."), "experiments/v5")
DERIVED = os.path.join(os.environ.get("PROJECT_ROOT", ".."), "experiments/v5_paper/derived5.json")
sys.path.insert(0, V4)
import stats
from data import label_matrix

derived = json.load(open(DERIVED))
PERIODS = {"Y": ("confirm", "year1", list(derived["year1"].get("blind_pairs", {}).keys()) or ["HHGTOM_1|BASE CASE"]),
           "B": ("ext_b", "ext_b", list(derived["b"]["blind_pairs"].keys()))}


def rounded(g):
    return {k: (round(v, 3) if k != "p" else v) for k, v in g.items()}


out = {}
for p, (panel_name, v5name, blind) in PERIODS.items():
    panel = pickle.load(open(f"{V4}/{panel_name}_panel.pkl", "rb"))
    names, theta, _ = label_matrix(panel, "pair")
    spread = np.nanmax(panel.prices, axis=1).astype(float) - np.nanmin(panel.prices, axis=1)
    flat_positive = (spread < 0.005) & (theta > 0).any(axis=1)
    days = pickle.load(open(f"{V5}/{v5name}.pkl", "rb"))["days"]
    blind_idx = {int(np.where(names == b)[0][0]) for b in blind if b in names}
    for d in days:
        d["not_flat_positive"] = ~flat_positive[d["pos"]]
    removed_runs = sum(int((d["known"] & ~d["not_flat_positive"]).sum()) for d in days)
    pseudo, pair_days_removed = [], 0
    for d in days:
        keep = np.array([int(k) not in blind_idx for k in d["chosen"]])
        pair_days_removed += int((~keep).sum())
        totals = {m: np.array([d["methods"][m]["pair_score"][keep].sum() / max(keep.sum(), 1)]) for m in ("update", "last")}
        pseudo.append({"known": np.array([True]), "methods": {m: {"score": totals[m]} for m in totals}})
    check = [{"known": np.array([True]), "methods": {m: {"score": np.array([d["methods"][m]["pair_score"].sum() / len(d["chosen"])])} for m in ("update", "last")}} for d in days]
    out[p] = {"blind_pairs": blind, "flat_positive_runs_scored": removed_runs, "blind_pair_days_removed": pair_days_removed,
              "all": rounded(stats.relative_gain(days, "update", "last")),
              "all_from_pair_scores": rounded(stats.relative_gain(check, "update", "last")),
              "without_flat_positive_runs": rounded(stats.relative_gain(days, "update", "last", mask="not_flat_positive")),
              "without_blind_pairs": rounded(stats.relative_gain(pseudo, "update", "last"))}
    print(p, json.dumps(out[p]))
json.dump(out, open("label_sensitivity.json", "w"), indent=1)
