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
import stats
from data import label_matrix


def free_blend(truth, anchor, change_rows, change_pos, floors):
    best, loss = (anchor[0].copy(), anchor[1].copy()), np.abs(truth - anchor[0]).mean(axis=0)
    kept = np.ones(truth.shape[1], bool)
    for weight in core.WEIGHTS:
        for floor in floors:
            rows, pos = (a + weight * c for a, c in zip(anchor, (change_rows, change_pos)))
            rows, pos = np.where(np.abs(rows) < floor, 0.0, rows), np.where(np.abs(pos) < floor, 0.0, pos)
            trial = np.abs(truth - rows).mean(axis=0)
            better = trial < loss
            best[0][:, better], best[1][:, better] = rows[:, better], pos[:, better]
            kept &= ~better
            loss = np.minimum(loss, trial)
    return best, kept


def intervals(truth, fit_rows, at_pos, caps, magnitude, cut):
    errors = np.abs(truth - fit_rows)
    group = (np.abs(fit_rows), np.abs(at_pos)) if magnitude else (fit_rows, at_pos)
    half = core.grouped_quantile(errors, *group, caps)
    lo, hi = at_pos - half, at_pos + half
    if cut:
        lo, hi = np.clip(lo, 0.0, caps), np.clip(hi, 0.0, caps)
    return lo, hi


def job(dates):
    with open(V4 / "confirm_panel.pkl", "rb") as handle:
        panel = pickle.load(handle)
    names, theta, caps = label_matrix(panel, "pair")
    info = core.prepare(panel)
    out = []
    for date in dates:
        day = core.day_design(panel, theta, caps, info, np.where(panel.local_day == date)[0], 60)
        rows, pos, ref, last, prices = day.rows, day.pos, info["ref"], info["last"], panel.prices
        t = theta[:, day.chosen]
        truth, target, folds = t[rows], t[pos], panel.local_day[rows]
        anchor = (t[last[rows]], t[last[pos]])
        cols = np.array([c for c in day.cols if c != ref])
        relative = lambda now, then: core.changes(prices, ref, cols, now, then) - (prices[now, ref].astype(float) - prices[then, ref].astype(float))[:, None]
        model = core.Ridge(relative(rows, last[rows]), truth - anchor[0], folds)
        change = (model.oof, model.predict(relative(pos, last[pos])))
        plain, _ = free_blend(truth, anchor, *change, (0.0,))
        floored, _ = free_blend(truth, anchor, *change, core.FLOORS)
        full = core.blend(truth, anchor, *change, day.caps)
        kept = (np.abs(full[0] - anchor[0]).max(axis=0) == 0) & (np.abs(full[1] - anchor[1]).max(axis=0) == 0)
        steps = {"unbounded": (plain, False, False), "groups": (plain, True, False), "groups_floor": (floored, True, False), "groups_floor_cut": (floored, True, True),
                 "cut": (plain, False, True), "cut_groups": (plain, True, True), "update": (full, False, True)}
        day_out = {"date": date, "known": panel.known[pos], "methods": {}, "edge_low": int((model.choice == 0).sum()), "edge_high": int((model.choice == len(core.PENALTIES) - 1).sum()),
                   "pairs": int(len(model.choice)), "kept": int(kept.sum()), "negative": int((plain[1] < -1).sum()), "cells": int(plain[1].size)}
        for name, ((fit_rows, at_pos), magnitude, cut) in steps.items():
            lo, hi = intervals(truth, fit_rows, at_pos, day.caps, magnitude, cut)
            day_out["methods"][name] = {"score": core.score(lo, hi, target).mean(axis=1), "mae": np.abs(target - at_pos).mean(axis=1)}
        out.append(day_out)
    return out


def main():
    dates = [d.strftime("%Y-%m-%d") for d in pd.date_range("2024-09-01", "2025-08-31")]
    with ProcessPoolExecutor(3) as pool:
        days = sorted((d for part in pool.map(job, [dates[i::3] for i in range(3)]) for d in part), key=lambda d: d["date"])
    with open(V4 / "confirm_pair60.pkl", "rb") as handle:
        saved = pickle.load(handle)
    gaps = {a: max(float(np.abs(x["methods"][a]["score"] - y["methods"][a]["score"]).max()) for x, y in zip(days, saved)) for a in ("update", "unbounded")}
    assert max(gaps.values()) < 1e-9
    total = lambda key: sum(d[key] for d in days)
    out = {"gap_to_locked": gaps, "pair_days": total("pairs"), "edge_low": total("edge_low"), "edge_high": total("edge_high"), "edge_share": (total("edge_low") + total("edge_high")) / total("pairs"),
           "kept_share": total("kept") / total("pairs"), "negative_cells": total("negative"), "cells": total("cells"), "steps": {}}
    for name in ("unbounded", "groups", "groups_floor", "groups_floor_cut", "cut", "cut_groups"):
        out["steps"][name] = {"score_gain": stats.relative_gain(days, "update", name), "mae_gain": stats.relative_gain(days, "update", name, key="mae")}
    (HERE / "limits_steps.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
