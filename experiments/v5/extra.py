import argparse
import hashlib
import json
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
V4 = HERE.parent / "v4"
sys.dont_write_bytecode = True
sys.path.insert(0, str(V4))

import core
from data import label_matrix

LOCKED = {"v4": ("data.py", "core.py", "stats.py", "run_confirm.py", "run_dev.py", "fetch_archive.py", "PROTOCOL.md"), "v5": ("extra.py", "report2.py", "PROTOCOL2.md")}
SCALES = np.array([1e-1, 1e0, 1e1, 1e2, 1e3, 1e4])
CANDIDATES = [(0.0, 0.0)] + [(w, f) for w in core.WEIGHTS for f in core.FLOORS]
CLOCK_RUNS = 12


def hashes():
    return {f"{folder}/{name}": hashlib.sha256((HERE.parent / folder / name).read_bytes()).hexdigest() for folder, names in LOCKED.items() for name in names}


class HeldRidge(core.Ridge):
    def __init__(self, x, y, folds):
        super().__init__(x, y, folds)
        self.held = np.zeros((len(core.PENALTIES),) + y.shape)
        for f in np.unique(folds):
            out = folds == f
            parts = self.decompose(x[~out], y[~out])
            rotated = self.rotate(np.clip(x[out], x[~out].min(axis=0), x[~out].max(axis=0)), parts)
            for i, penalty in enumerate(core.PENALTIES * (~out).sum()):
                self.held[i][out] = rotated @ self.shrink(parts, penalty) + parts["mean"]


def shape(anchor, change, weight, floor, caps):
    if weight == 0:
        return anchor
    value = np.clip(anchor + weight * change, 0.0, caps)
    return np.where(value < floor, 0.0, value)


def cross_fitted(held, truth, anchor, folds, caps):
    out, cols = np.zeros_like(truth), np.arange(truth.shape[1])
    target = truth - anchor
    for f in np.unique(folds):
        rest, inside = folds != f, folds == f
        penalty = ((held[:, rest] - target[rest]) ** 2).sum(axis=1).argmin(axis=0)
        change = held[penalty, :, cols].T
        trials = np.array([shape(anchor, change, w, g, caps) for w, g in CANDIDATES])
        pick = np.abs(trials[:, rest] - truth[rest]).mean(axis=1).argmin(axis=0)
        out[inside] = trials[pick, :, cols].T[inside]
    return out


def free_blend(truth, anchor, change_rows, change_pos):
    best, loss = (anchor[0].copy(), anchor[1].copy()), np.abs(truth - anchor[0]).mean(axis=0)
    for weight in core.WEIGHTS:
        for floor in core.FLOORS:
            rows, pos = (a + weight * c for a, c in zip(anchor, (change_rows, change_pos)))
            rows, pos = np.where(np.abs(rows) < floor, 0.0, rows), np.where(np.abs(pos) < floor, 0.0, pos)
            trial = np.abs(truth - rows).mean(axis=0)
            better = trial < loss
            best[0][:, better], best[1][:, better] = rows[:, better], pos[:, better]
            loss = np.minimum(loss, trial)
    return best


def fit_map(relative, theta):
    design = np.column_stack([theta, np.ones(len(theta))])
    gram = design.T @ design
    jitter = 1e-6 * np.trace(gram) / len(gram) + 1e-9
    coef = np.linalg.solve(gram + jitter * np.eye(len(gram)), design.T @ relative)
    return coef[:-1], coef[-1], np.maximum((relative - design @ coef).std(axis=0), 0.05)


def map_gains(slopes, noise, spread):
    scaled = slopes / noise
    gram, prior = scaled @ scaled.T, np.diag(1.0 / np.maximum(spread, 1e-3) ** 2)
    return [np.linalg.solve(gram + scale * prior, scaled) / noise for scale in SCALES]


def shift_map(level_rows, theta_rows, delta_rows, x_rows, x_pos, target, folds, n_set):
    held = np.zeros((len(SCALES),) + target.shape)
    for f in np.unique(folds):
        out = folds == f
        slopes, _, noise = fit_map(level_rows[~out], theta_rows[~out])
        for i, gain in enumerate(map_gains(slopes, noise, np.sqrt((delta_rows[~out] ** 2).mean(axis=0)))):
            held[i][out] = (x_rows[out] @ gain.T)[:, :n_set]
    choice = ((held - target) ** 2).sum(axis=1).argmin(axis=0)
    slopes, _, noise = fit_map(level_rows, theta_rows)
    change = (np.empty_like(target), np.empty((len(x_pos), n_set)))
    for i, gain in enumerate(map_gains(slopes, noise, np.sqrt((delta_rows ** 2).mean(axis=0)))):
        pick = choice == i
        change[0][:, pick] = held[i][:, pick]
        change[1][:, pick] = (x_pos @ gain.T)[:, :n_set][:, pick]
    return change


def posted_features(theta_set, last, times, hours, at):
    recent = np.stack([theta_set[max(i - CLOCK_RUNS + 1, 0):i + 1].mean(axis=0) for i in last[at]])
    age = (times[at] - times[last[at]]) / 6e10
    angle = 2 * np.pi * hours[at] / 24
    return np.column_stack([theta_set[last[at]], recent, age, np.sin(angle), np.cos(angle), np.sin(2 * angle), np.cos(2 * angle)])


def intervals(truth, fit_rows, at_pos, caps, magnitude=False, cut=True):
    group = (np.abs(fit_rows), np.abs(at_pos)) if magnitude else (fit_rows, at_pos)
    half = core.grouped_quantile(np.abs(truth - fit_rows), *group, caps)
    lo, hi = at_pos - half, at_pos + half
    return (np.clip(lo, 0.0, caps), np.clip(hi, 0.0, caps)) if cut else (lo, hi)


def tally(mask, truth, lo, hi):
    below, above = truth < lo - 1e-9, truth > hi + 1e-9
    return [int(mask.sum()), int((mask & ~below & ~above).sum()), int((mask & below).sum()), int((mask & above).sum())]


def measure(truth, anchor, est, lo, hi, known):
    assert (lo <= hi + 1e-12).all()
    cell = core.score(lo, hi, truth)
    out = {"score": cell.mean(axis=1), "mae": np.abs(truth - est).mean(axis=1), "width": (hi - lo).mean(axis=1)}
    t, a, e, l, h = truth[known], anchor[known], est[known], lo[known], hi[known]
    group = np.searchsorted(core.EDGES, np.abs(e), side="left")
    out["groups"] = [tally(group == g, t, l, h) for g in range(len(core.EDGES) + 1)]
    out["active"], out["positive"], out["common"] = tally(e > core.ACTIVE, t, l, h), tally(t > 0, t, l, h), tally(a > core.ACTIVE, t, l, h)
    call, real = e > core.ACTIVE, t > 0
    out["binding"] = [int((call & real).sum()), int((call & ~real).sum()), int((~call & real).sum())]
    out["starts"] = [int((real & (a == 0)).sum()), int((real & (a == 0) & call).sum()), int((~real & (a == 0) & call).sum())]
    out["releases"] = [int((~real & (a > 0)).sum()), int((~real & (a > 0) & ~call).sum())]
    runs = real.any(axis=1)
    out["top"] = [int(runs.sum()), int((runs & (e.max(axis=1) > 0) & (e.argmax(axis=1) == t.argmax(axis=1))).sum())]
    out["pair_score"], out["pair_abs"] = cell[known].sum(axis=0), np.abs(t - e).sum(axis=0)
    return out


def rank99(block):
    s = np.linalg.svd(block - block.mean(axis=0), compute_uv=False) ** 2
    total = s.sum()
    return int((np.cumsum(s) / total < 0.99).sum() + 1) if total > 0 else 0


def price_map(panel, theta, info, day, level, twelve):
    rows, last = day.rows, info["last"]
    pos = day.pos[panel.known[day.pos]]
    bound = np.where((theta[rows] > 0).any(axis=0))[0]
    th_rows, th_pos = theta[np.ix_(rows, bound)], theta[np.ix_(pos, bound)]
    z_rows, z_pos, z_anchor = level(rows), level(pos), level(last[pos])
    slopes, base, _ = fit_map(z_rows, th_rows)
    miss = (z_pos - th_pos @ slopes - base) ** 2
    change = z_pos - z_anchor
    miss_change = (change - (th_pos - theta[np.ix_(last[pos], bound)]) @ slopes) ** 2
    seen = theta[pos].sum(axis=1) - th_pos.sum(axis=1) < 1e-9
    seen_both = seen & (theta[last[pos]].sum(axis=1) - theta[np.ix_(last[pos], bound)].sum(axis=1) < 1e-9)
    costly = np.argsort(-th_rows.sum(axis=0), kind="stable")[:20]
    zone_slopes, _, _ = fit_map(level(rows, twelve), th_rows)
    x_rows, zone_rows = z_rows - level(last[rows]), level(rows, twelve) - level(last[rows], twelve)
    return {"runs": len(pos), "seen": int(seen.sum()), "seen_both": int(seen_both.sum()), "crowded": int(((theta[pos] > 0).sum(axis=1) > len(twelve)).sum()),
            "level_all": [float(miss.sum()), float((z_pos ** 2).sum())], "level_seen": [float(miss[seen].sum()), float((z_pos[seen] ** 2).sum())],
            "change_all": [float(miss_change.sum()), float((change ** 2).sum())], "change_seen": [float(miss_change[seen_both].sum()), float((change[seen_both] ** 2).sum())],
            "rank_nodes": rank99(x_rows), "rank_twelve": rank99(zone_rows),
            "contrast_nodes": float(np.median(np.abs(slopes[costly]).max(axis=1))) if len(costly) else np.nan, "contrast_twelve": float(np.median(np.abs(zone_slopes[costly]).max(axis=1))) if len(costly) else np.nan}


def estimates(panel, theta, info, day, hours):
    rows, pos, caps = day.rows, day.pos, day.caps
    prices, ref, last = panel.prices, info["ref"], info["last"]
    t = theta[:, day.chosen]
    truth, folds = t[rows], panel.local_day[rows]
    anchor = (t[last[rows]], t[last[pos]])
    cols = np.array([c for c in day.cols if c != ref])
    twelve = np.array([int(np.where(panel.nodes == n)[0][0]) for n in core.TWELVE])

    def relative(now, then):
        return core.changes(prices, ref, cols, now, then) - (prices[now, ref].astype(float) - prices[then, ref].astype(float))[:, None]

    def level(at, columns=cols):
        return core.levels(prices, ref, columns, at) - prices[at, ref].astype(float)[:, None]

    x_rows, x_pos = relative(rows, last[rows]), relative(pos, last[pos])
    ridge = HeldRidge(x_rows, truth - anchor[0], folds)
    change = (ridge.oof, ridge.predict(x_pos))
    out = {"last": (*anchor, False, True), "update": (*core.blend(truth, anchor, *change, caps), False, True)}
    out["unbounded"] = (*core.blend(truth, anchor, *change, caps, False), False, False)
    out["raw"] = (*core.blended_ridge(truth, anchor, core.changes(prices, ref, day.cols, rows, last[rows]), core.changes(prices, ref, day.cols, pos, last[pos]), folds, caps), False, True)
    free = free_blend(truth, anchor, *change)
    out["limits_neither"], out["limits_cut"], out["limits_project"] = (*free, True, False), (*free, True, True), (*out["update"][:2], True, False)
    out["crossfit"] = (cross_fitted(ridge.held, truth, anchor[0], folds, caps), out["update"][1], False, True)
    inverse = core.Ridge(core.levels(prices, ref, day.cols, rows), truth, folds)
    inverse_pos = inverse.predict(core.levels(prices, ref, day.cols, pos))
    out["inverse"] = (np.clip(inverse.oof, 0.0, caps), np.clip(inverse_pos, 0.0, caps), False, True)
    out["inverse_fair"] = (*core.blend(truth, anchor, inverse.oof - anchor[0], inverse_pos - anchor[1], caps), False, True)
    others = np.setdiff1d(np.where((theta[rows] > 0).any(axis=0))[0], day.chosen)
    every = np.concatenate([day.chosen, others])
    th_rows = theta[np.ix_(rows, every)]
    moved = shift_map(level(rows), th_rows, th_rows - theta[np.ix_(last[rows], every)], x_rows, x_pos, truth - anchor[0], folds, len(day.chosen))
    out["shiftmap"] = (*core.blend(truth, anchor, *moved, caps), False, True)
    clock = panel.times.asi8
    out["noprice"] = (*core.blended_ridge(truth, anchor, posted_features(t, last, clock, hours, rows), posted_features(t, last, clock, hours, pos), folds, caps), False, True)
    before = (np.maximum(rows - 1, 0), np.maximum(pos - 1, 0))
    near = (t[before[0]], t[before[1]])
    out["prevrun"] = (*near, False, True)
    out["fast"] = (*core.blended_ridge(truth, near, relative(rows, before[0]), relative(pos, before[1]), folds, caps), False, True)
    return t, anchor[1], out, price_map(panel, theta, info, day, level, twelve)


def evaluate_day(panel, theta, caps, info, hours, day):
    t, anchor, out, physics = estimates(panel, theta, info, day, hours)
    truth, known = t[day.pos], panel.known[day.pos]
    outside = np.ones(theta.shape[1], bool)
    outside[day.chosen] = False
    gap = np.abs(theta[day.pos] - theta[info["last"][day.pos]])
    result = {"date": day.date, "n": len(day.pos), "size": len(day.chosen), "known": known, "pos": day.pos, "chosen": day.chosen, "physics": physics, "outside_abs": gap[:, outside].sum(axis=1),
              "mass_all": theta[day.pos].sum(axis=1), "mass": truth.sum(axis=1), "outside_posted_mass": (theta[day.pos] * (theta[info["last"][day.pos]] > 0))[:, outside].sum(axis=1), "methods": {}}
    for name, (fit_rows, at_pos, magnitude, cut) in out.items():
        lo, hi = intervals(t[day.rows], fit_rows, at_pos, day.caps, magnitude, cut)
        result["methods"][name] = measure(truth, anchor, at_pos, lo, hi, known)
    return result


def job(args):
    cache, dates = args
    with open(cache, "rb") as handle:
        panel = pickle.load(handle)
    names, theta, caps = label_matrix(panel, "pair")
    info = core.prepare(panel)
    local = panel.times.tz_convert("US/Central")
    hours = (local.hour + local.minute / 60).to_numpy()
    out = []
    for date in dates:
        pos = np.where(panel.local_day == date)[0]
        if not len(pos):
            continue
        day = core.day_design(panel, theta, caps, info, pos)
        if len(day.chosen) and len(day.rows) >= 500:
            out.append(evaluate_day(panel, theta, caps, info, hours, day))
    return names, out


def compare(days, saved):
    by_date = {d["date"]: d for d in saved}
    worst = 0.0
    for d in days:
        for mine, theirs in (("last", "last"), ("update", "update"), ("raw", "raw"), ("inverse", "inverse"), ("unbounded", "unbounded"), ("prevrun", "bound5")):
            a, b = d["methods"][mine]["score"], by_date[d["date"]]["methods"][theirs]["score"]
            worst = max(worst, float((np.abs(a - b) / np.maximum(np.abs(b), 1.0)).max()))
    return worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", type=Path, required=True)
    ap.add_argument("--locked", type=Path, required=True)
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--development", action="store_true")
    args = ap.parse_args()
    target = HERE / f"{args.name}.pkl"
    if args.development:
        assert args.end < "2025-09-01"
    else:
        assert json.loads((HERE / "LOCK2.json").read_text())["hashes"] == hashes(), "a locked file changed after the lock"
        assert not target.exists(), "each period is run once"
    dates = [d.strftime("%Y-%m-%d") for d in pd.date_range(args.start, args.end)][::args.step]
    with ProcessPoolExecutor(args.workers) as pool:
        parts = list(pool.map(job, [(args.panel, dates[i::args.workers]) for i in range(args.workers)]))
    days = sorted((d for _, part in parts for d in part), key=lambda d: d["date"])
    with open(args.locked, "rb") as handle:
        worst = compare(days, pickle.load(handle))
    with open(target, "wb") as handle:
        pickle.dump({"names": parts[0][0], "days": days, "worst_gap_to_locked": worst}, handle)
    print(args.name, len(days), "worst gap to locked", worst, flush=True)
    assert worst < 1e-6


if __name__ == "__main__":
    main()
