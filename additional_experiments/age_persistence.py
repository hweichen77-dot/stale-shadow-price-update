import os
import json, pickle, sys
import numpy as np
V4 = os.path.join(os.environ.get("PROJECT_ROOT", ".."), "experiments/v4")
V5 = os.path.join(os.environ.get("PROJECT_ROOT", ".."), "experiments/v5")
sys.path.insert(0, V4)
import core
from data import label_matrix
BINS = [0, 20, 30, 40, 50, 60, 70, 10**6]
out = {}
for period, panel_name, v4name, v5name in (("year1", "confirm", "confirm", "year1"), ("B", "ext_b", "ext_b", "ext_b")):
    panel = pickle.load(open(f"{V4}/{panel_name}_panel.pkl", "rb"))
    names, theta, caps = label_matrix(panel, "pair")
    info = core.prepare(panel)
    last = info["last"]
    locked = pickle.load(open(f"{V4}/{v4name}_pair60.pkl", "rb"))
    locked = locked["days"] if isinstance(locked, dict) else locked
    v5days = {d["date"]: d for d in pickle.load(open(f"{V5}/{v5name}.pkl", "rb"))["days"]}
    cov = np.zeros((len(BINS) - 1, 2, 2))
    now_all, anc_all, pair_all, age_all = [], [], [], []
    for d in locked:
        pos, known = d["pos"], d["known"]
        age = (panel.times.asi8[pos] - panel.times.asi8[last[pos]]) / 6e10
        b = np.searchsorted(BINS, age, side="right") - 1
        for k, m in enumerate(("update", "last")):
            ca, na = d["methods"][m]["cover_active"], d["methods"][m]["n_active"]
            for g in range(len(BINS) - 1):
                sel = known & (b == g)
                cov[g, k] += [ca[sel].sum(), na[sel].sum()]
        chosen = v5days[d["date"]]["chosen"]
        p = pos[known]
        now_all.append(theta[np.ix_(p, chosen)].ravel()); anc_all.append(theta[np.ix_(last[p], chosen)].ravel())
        pair_all.append(np.repeat(chosen[None, :], len(p), 0).ravel()); age_all.append(np.repeat(((panel.times.asi8[p] - panel.times.asi8[last[p]]) / 6e10)[:, None], len(chosen), 1).ravel())
    now, anc, pair, age = (np.concatenate(v) for v in (now_all, anc_all, pair_all, age_all))
    rhos, better = [], []
    for k in np.unique(pair):
        s = pair == k
        if s.sum() < 500 or now[s].std() == 0 or anc[s].std() == 0:
            continue
        rhos.append(np.corrcoef(now[s], anc[s])[0, 1])
        better.append(np.mean((now[s] - anc[s]) ** 2) < np.mean((now[s] - now[s].mean()) ** 2))
    rhos = np.array(rhos)
    by_age = {}
    for g in range(len(BINS) - 1):
        s = (age >= BINS[g]) & (age < BINS[g + 1])
        r = []
        for k in np.unique(pair[s]):
            t = s & (pair == k)
            if t.sum() >= 200 and now[t].std() > 0 and anc[t].std() > 0:
                r.append(np.corrcoef(now[t], anc[t])[0, 1])
        by_age[f"{BINS[g]}-{BINS[g+1]}"] = {"median_rho": round(float(np.median(r)), 3) if r else None, "pairs": len(r), "pair_runs": int(s.sum())}
    out[period] = {"coverage_active_by_age": {f"{BINS[g]}-{BINS[g+1]}": {"update": [round(cov[g,0,0]/cov[g,0,1],4) if cov[g,0,1] else None, int(cov[g,0,1])], "last": [round(cov[g,1,0]/cov[g,1,1],4) if cov[g,1,1] else None, int(cov[g,1,1])]} for g in range(len(BINS)-1)},
                   "rho_pairs": len(rhos), "rho_median": round(float(np.median(rhos)), 3), "rho_share_above_half": round(float((rhos > 0.5).mean()), 3),
                   "rho_q10": round(float(np.quantile(rhos, 0.1)), 3), "anchor_beats_in_sample_mean_share": round(float(np.mean(better)), 3), "rho_by_age": by_age}
    print(period, json.dumps(out[period], indent=1))
json.dump(out, open("age_persistence.json", "w"), indent=1)
