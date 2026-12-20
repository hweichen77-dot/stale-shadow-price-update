import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
V4 = HERE.parent / "v4"
sys.dont_write_bytecode = True
sys.path.insert(0, str(V4))

import core
from data import label_matrix

VARIANTS = ("update", "estimate_only", "interval_only", "neither", "no_floor", "w1_no_floor")


def blend_options(truth, anchor, change_rows, change_pos, caps, bounded, weights, floors, allow_anchor=True):
    if allow_anchor:
        best, loss = (anchor[0].copy(), anchor[1].copy()), np.abs(truth - anchor[0]).mean(axis=0)
    else:
        best, loss = (np.zeros_like(anchor[0]), np.zeros_like(anchor[1])), np.full(truth.shape[1], np.inf)
    for weight in weights:
        for floor in floors:
            rows, pos = (a + weight * c for a, c in zip(anchor, (change_rows, change_pos)))
            if bounded:
                rows, pos = np.clip(rows, 0.0, caps), np.clip(pos, 0.0, caps)
                rows, pos = np.where(rows < floor, 0.0, rows), np.where(pos < floor, 0.0, pos)
            trial = np.abs(truth - rows).mean(axis=0)
            better = trial < loss
            best[0][:, better], best[1][:, better] = rows[:, better], pos[:, better]
            loss = np.minimum(loss, trial)
    return best


def day_variants(panel, theta, caps, info, day):
    rows, pos = day.rows, day.pos
    prices, ref, last = panel.prices, info["ref"], info["last"]
    t = theta[:, day.chosen]
    truth, folds = t[rows], panel.local_day[rows]
    anchor = (t[last[rows]], t[last[pos]])
    cols = np.array([c for c in day.cols if c != ref])

    def relative(now, then):
        return core.changes(prices, ref, cols, now, then) - (prices[now, ref].astype(float) - prices[then, ref].astype(float))[:, None]

    model = core.Ridge(relative(rows, last[rows]), truth - anchor[0], folds)
    change = (model.oof, model.predict(relative(pos, last[pos])))
    free = blend_options(truth, anchor, *change, day.caps, False, core.WEIGHTS, (0.0,))
    full = blend_options(truth, anchor, *change, day.caps, True, core.WEIGHTS, core.FLOORS)
    estimates = {"update": (full, True), "estimate_only": (full, False), "interval_only": (free, True), "neither": (free, False),
                 "no_floor": (blend_options(truth, anchor, *change, day.caps, True, core.WEIGHTS, (0.0,)), True),
                 "w1_no_floor": (blend_options(truth, anchor, *change, day.caps, True, (1.0,), (0.0,), allow_anchor=False), True)}
    target = t[pos]
    out = {"date": day.date, "known": panel.known[pos], "methods": {}}
    for name, ((fit_rows, at_pos), cut) in estimates.items():
        q = core.grouped_quantile(np.abs(truth - fit_rows), fit_rows, at_pos, day.caps)
        lo, hi = at_pos - q, at_pos + q
        if cut:
            lo, hi = np.clip(lo, 0.0, day.caps), np.clip(hi, 0.0, day.caps)
        out["methods"][name] = {"score": core.score(lo, hi, target).mean(axis=1), "mae": np.abs(target - at_pos).mean(axis=1)}
    return out


def job(dates):
    with open(V4 / "confirm_panel.pkl", "rb") as handle:
        panel = pickle.load(handle)
    names, theta, caps = label_matrix(panel, "pair")
    info = core.prepare(panel)
    out = []
    for date in dates:
        day = core.day_design(panel, theta, caps, info, np.where(panel.local_day == date)[0], 60)
        out.append(day_variants(panel, theta, caps, info, day))
    return out


def main():
    dates = [d.strftime("%Y-%m-%d") for d in pd.date_range("2024-09-01", "2025-08-31")]
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    with ProcessPoolExecutor(workers) as pool:
        days = sorted((d for part in pool.map(job, [dates[i::workers] for i in range(workers)]) for d in part), key=lambda d: d["date"])
    with open(V4 / "confirm_pair60.pkl", "rb") as handle:
        saved = pickle.load(handle)
    worst = max(float(np.abs(a["methods"]["update"]["score"] - b["methods"]["update"]["score"]).max()) for a, b in zip(days, saved))
    worst_free = max(float(np.abs(a["methods"]["neither"]["score"] - b["methods"]["unbounded"]["score"]).max()) for a, b in zip(days, saved))
    known = np.concatenate([d["known"] for d in days])
    last = np.concatenate([d["methods"]["last"]["score"] for d in saved])[known].mean()
    last_mae = np.concatenate([d["methods"]["last"]["mae"] for d in saved])[known].mean()
    out = {"largest_gap_to_locked_update": worst, "largest_gap_to_locked_unbounded": worst_free, "variants": {}}
    for name in VARIANTS:
        s = np.concatenate([d["methods"][name]["score"] for d in days])[known].mean()
        m = np.concatenate([d["methods"][name]["mae"] for d in days])[known].mean()
        out["variants"][name] = {"score": float(s), "mae": float(m), "gain_vs_last_pct": float(100 * (1 - s / last)), "mae_gain_vs_last_pct": float(100 * (1 - m / last_mae))}
    (HERE / "limits_split.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
