import os

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "3")

import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from clean_v1 import ALPHA, DAYS, FLOORS, HERE, MISSING, PENALTIES, REFERENCE, TWELVE, WEIGHTS, ZONE, load_labels, load_prices, quantile, summarize

CHOICES = [
    "window_168h_from_first_run",
    "nodes_on_posted_rows_sorted",
    "prefix_availability",
    "fall_back_post_second",
    "string_tie_order",
    "float32_prices",
    "fold_standardize",
    "fold_clip",
    "last_value_not_floored",
    "pooled_under_50_gives_cap",
    "half_width_capped",
    "unbounded_no_floor",
    "signed_bins",
    "stale_anchor_to_anchor",
    "inverse_raw_levels_no_floor",
    "matrix_mean_rounding",
]
NOTES = {}


class Day:
    def __init__(self, date, on):
        self.date = pd.Timestamp(date)
        start = max(self.date - pd.Timedelta(days=9), pd.Timestamp("2024-08-22"))
        stop = self.date + pd.Timedelta(days=1)
        table, utc = load_prices(start, stop)
        rows, posted = load_labels(start, stop)
        if "fall_back_post_second" in on:
            first = pd.to_datetime(rows.post, format="%Y%m%d%H%M%S").dt.tz_localize(ZONE, ambiguous=np.zeros(len(rows), bool)).dt.tz_convert("UTC").dt.tz_localize(None)
            posted = first.groupby(rows.hour).min()
        if "nodes_on_posted_rows_sorted" in on:
            table = table[sorted(table.columns)]
        local_day = np.asarray(table.index.get_level_values(0).normalize())
        raw = table.to_numpy()
        if "float32_prices" in on:
            raw = raw.astype(np.float32).astype(float)
        hour = utc.floor("h")
        post = posted.reindex(hour).to_numpy()
        no_file = pd.isna(post)
        equal = np.nanmax(raw, 1) - np.nanmin(raw, 1) < 0.005
        scheduled = (hour + pd.Timedelta(minutes=65)).to_numpy()
        known = ~no_file | equal
        post = np.where(no_file, scheduled, post)
        t = utc.to_numpy()
        n = len(t)
        here = np.arange(n)
        anchor = np.full(n, -1)
        if "prefix_availability" in on:
            running = np.maximum.accumulate(post)
            count = np.minimum(np.searchsorted(running, t, side="right"), here)
            latest = np.maximum.accumulate(np.where(known, here, -1))
            anchor = np.where(count >= 1, latest[np.maximum(count - 1, 0)], -1)
        else:
            known_idx = np.flatnonzero(known)
            for i in here:
                avail = known_idx[(post[known_idx] <= t[i]) & (known_idx < i)]
                if len(avail):
                    anchor[i] = avail.max()
        stale_to = np.array([np.flatnonzero(t <= post[a]).max() if a >= 0 else -1 for a in anchor])
        test_all = local_day == self.date.to_datetime64()
        test = test_all & known
        self.unknown_test = int((test_all & ~known).sum())
        begin = np.flatnonzero(test_all)[0]
        midnight = self.date.tz_localize(ZONE).tz_convert("UTC").tz_localize(None).to_datetime64()
        in_days = (local_day >= (self.date - pd.Timedelta(days=7)).to_datetime64()) & (local_day < self.date.to_datetime64())
        if "window_168h_from_first_run" in on:
            in_days = (t >= t[begin] - np.timedelta64(7, "D")) & (here < begin)
            released = post <= t[begin]
        else:
            released = post <= midnight
        released = released & (here < begin)
        if "prefix_availability" in on:
            released = here < count[begin]
        window = in_days & released
        fit = window & known & (anchor >= 0)
        position = {v: i for i, v in enumerate(t)}
        rows["run"] = rows.utc.map(lambda v: position.get(np.datetime64(v), -1))
        rows = rows[rows.run >= 0]
        fit_rows = rows[fit[rows.run.to_numpy()]]
        binding = fit_rows[fit_rows.ShadowPrice > 0].groupby("pair").run.nunique()
        binding = binding[binding >= 6]
        tie = (lambda p: f"{p[0]}|{p[1]}") if "string_tie_order" in on else (lambda p: p)
        self.pairs = sorted(binding.index, key=lambda p: (-binding[p], tie(p)))[:60]
        column = {p: j for j, p in enumerate(self.pairs)}
        mine = rows[rows.pair.isin(column)]
        labels = np.zeros((n, len(self.pairs)))
        labels[mine.run.to_numpy(), mine.pair.map(column).to_numpy()] = mine.ShadowPrice.to_numpy()
        caps = fit_rows[fit_rows.pair.isin(column)].groupby("pair").MaxShadowPrice.max()
        self.cap = np.array([float(caps[p]) for p in self.pairs])
        price_rows = window if "nodes_on_posted_rows_sorted" in on else in_days
        block = raw[price_rows]
        names = list(table.columns)
        seen, nodes = set(), []
        for j in np.flatnonzero(~np.isnan(block).any(0)):
            key = block[:, j].tobytes()
            if key not in seen:
                seen.add(key)
                nodes.append(j)
        ref_col = names.index(REFERENCE)
        readded = ref_col not in nodes
        if readded:
            nodes = sorted(nodes + [ref_col])
        self.nodes = np.array(nodes)
        relative_nodes = self.nodes[self.nodes != ref_col]
        ref = raw[:, ref_col]
        self.fit_rows, self.test_rows = np.flatnonzero(fit), np.flatnonzero(test)
        self.y, self.anchor, self.fold = labels, anchor, local_day[self.fit_rows]
        self.local_day, self.raw_prices, self.ref_col, self.ref_readded = local_day, raw, ref_col, readded
        twelve = [names.index(c) for c in TWELVE]

        def change(cols, target, source, relative):
            move = raw[np.ix_(target.clip(0), cols)] - raw[np.ix_(source.clip(0), cols)]
            shift = (ref[target.clip(0)] - ref[source.clip(0)])[:, None]
            move = np.where(np.isnan(move), shift, move)
            return move - shift if relative else move

        if "inverse_raw_levels_no_floor" in on:
            level = raw[:, self.nodes]
            level = np.where(np.isnan(level), ref[:, None], level)
        else:
            level = raw[:, self.nodes] - ref[:, None]
            fill = level[self.fit_rows].mean(0)
            level = np.where(np.isnan(level), fill, level)
        if "stale_anchor_to_anchor" in on:
            older = np.where(anchor >= 0, anchor[anchor.clip(0)], -1)
            older = np.where(older >= 0, older, anchor)
            stale = change(relative_nodes, anchor, older, True)
        else:
            stale = change(relative_nodes, stale_to, anchor, True)
        self.features = {
            "update": change(relative_nodes, here, anchor, True),
            "raw": change(self.nodes, here, anchor, False),
            "twelve": change(twelve, here, anchor, True),
            "stale": stale,
            "inverse": level,
        }
        self.features["unbounded"] = self.features["update"]


def group_of(estimate, on):
    size = estimate if "signed_bins" in on else np.abs(estimate)
    return np.where(size <= 1, 0, np.where(size <= 50, 1, 2))


def intervals(fit_est, fit_y, test_est, cap, bounded, on):
    err = np.abs(fit_y - fit_est)
    g_fit, g_test = group_of(fit_est, on), group_of(test_est, on)
    half = np.zeros_like(test_est)
    for g in range(3):
        values = err[g_fit == g]
        if "pooled_under_50_gives_cap" in on:
            pooled = quantile(values) if len(values) >= 50 else np.inf
        else:
            pooled = quantile(values) if len(values) else quantile(err.ravel())
        for j in range(test_est.shape[1]):
            own = err[g_fit[:, j] == g, j]
            half[g_test[:, j] == g, j] = quantile(own) if len(own) >= 50 else pooled
    if "half_width_capped" in on:
        half = np.minimum(half, cap)
    elif bounded:
        half = np.minimum(half, 1e9)
    lo, hi = test_est - half, test_est + half
    if bounded:
        lo, hi = np.clip(lo, 0, cap), np.clip(hi, 0, cap)
    return lo, hi


def ridge_paths(train, target, apply_to):
    mean, level = train.mean(0), target.mean(0)
    centered = train - mean
    values, vectors = np.linalg.eigh(centered.T @ centered)
    values = np.maximum(values, 0)
    projected = vectors.T @ (centered.T @ (target - level))
    scores = (apply_to - mean) @ vectors
    n = len(train)
    return np.stack([scores @ (projected / (values + lam * n)[:, None]) + level for lam in PENALTIES])


def scale(block):
    mean, sd = block.mean(0), block.std(0)
    return mean, np.where(sd > 1e-9, sd, 1.0)


def shape(anchor, move, w, floor, cap, bounded):
    est = anchor + w * move
    if bounded:
        est = np.clip(est, 0, cap)
    return np.where(np.abs(est) < floor, 0.0, est)


def run_ridge(day, name, on):
    X = day.features[name]
    fit, test = day.fit_rows, day.test_rows
    F = X[fit]
    lo, hi = F.min(0), F.max(0)
    mean, sd = scale(F)
    E = np.clip(X[test], lo, hi)
    bounded = name != "unbounded"
    base = np.zeros_like(day.y) if name == "inverse" else day.y[day.anchor.clip(0)]
    target = (day.y - base)[fit]
    held = np.zeros((len(PENALTIES), len(fit), len(day.pairs)))
    for d in np.unique(day.fold):
        out = day.fold == d
        train, apply_to = F[~out], F[out]
        if "fold_clip" in on:
            apply_to = np.clip(apply_to, train.min(0), train.max(0))
        m, s = scale(train) if "fold_standardize" in on else (mean, sd)
        held[:, out] = ridge_paths((train - m) / s, target[~out], (apply_to - m) / s)
    loss = ((held - target) ** 2).mean(1)
    best = loss.argmin(0)
    cols = np.arange(len(day.pairs))
    move_fit = held[best, :, cols].T
    move_test = ridge_paths((F - mean) / sd, target, (E - mean) / sd)[best, :, cols].T
    y_fit, b_fit, b_test = day.y[fit], base[fit], base[test]
    inverse_plain = name == "inverse" and "inverse_raw_levels_no_floor" in on
    floors = [0.0] if inverse_plain or (not bounded and "unbounded_no_floor" in on) else FLOORS
    weights = [1.0] if name == "inverse" else WEIGHTS
    grid = [(w, f) for w in weights for f in floors if w > 0 or f == 0 or "last_value_not_floored" not in on]
    plain = [w == 0 and "last_value_not_floored" in on for w, f in grid]
    fit_c = [b_fit if z else shape(b_fit, move_fit, w, f, day.cap, bounded) for (w, f), z in zip(grid, plain)]
    test_c = [b_test if z else shape(b_test, move_test, w, f, day.cap, bounded) for (w, f), z in zip(grid, plain)]
    if "matrix_mean_rounding" in on:
        losses = np.array([np.abs(y_fit - e).mean(0) for e in fit_c])
    else:
        losses = np.array([[np.abs(e[:, j] - y_fit[:, j]).mean() for j in cols] for e in fit_c])
    pick = losses.argmin(0)
    est_fit, est_test = np.array(fit_c)[pick, :, cols].T, np.array(test_c)[pick, :, cols].T
    self_notes = {"lambda": PENALTIES[best], "w": np.array([grid[k][0] for k in pick]), "floor": np.array([grid[k][1] for k in pick]), "fit": est_fit, "y_fit": y_fit, "held": held, "base_fit": b_fit}
    NOTES[name] = self_notes
    lo_i, hi_i = intervals(est_fit, y_fit, est_test, day.cap, bounded, on)
    return summarize(day.y[test], est_test, lo_i, hi_i)


def run_day(job):
    date, on = job
    on = set(on)
    day = Day(date, on)
    base = day.y[day.anchor.clip(0)]
    lo, hi = intervals(base[day.fit_rows], day.y[day.fit_rows], base[day.test_rows], day.cap, True, on)
    methods = {"last": summarize(day.y[day.test_rows], base[day.test_rows], lo, hi)}
    for name in ["update", "unbounded", "raw", "twelve", "stale", "inverse"]:
        methods[name] = run_ridge(day, name, on)
    return {"date": str(date)[:10], "n": len(day.test_rows), "nfit": len(day.fit_rows), "size": len(day.pairs), "nodes": len(day.nodes), "pairs": day.pairs, "cap": day.cap, "unknown": day.unknown_test, "y": day.y[day.test_rows], "methods": methods}


def run(on, days=DAYS, pool=None):
    return list(pool.map(run_day, [(d, tuple(on)) for d in days]))


if __name__ == "__main__":
    locked = {d["date"]: d for d in pickle.load(open("../../experiments/v4/confirm_pair60.pkl", "rb"))}
    names = ["last", "update", "unbounded", "raw", "twelve", "stale", "inverse"]
    full = sys.argv[1] == "year"
    days = [str(d.date()) for d in pd.date_range("2024-09-01", "2025-08-31")] if full else DAYS
    keep = []
    with ProcessPoolExecutor(3) as pool:
        for r in pool.map(run_day, [(d, tuple(CHOICES)) for d in days]):
            b = locked[r["date"]]
            known = b["known"]
            row = {"date": r["date"], "runs": r["n"], "runs_locked": int(known.sum()), "size": r["size"], "size_locked": b["size"], "nodes": r["nodes"], "nodes_locked": b["nodes"]}
            for m in names:
                for k in ("score", "mae", "cover", "width"):
                    row[f"{m}_{k}"] = float(np.abs(r["methods"][m][k] - b["methods"][m][k][known]).max())
                row[f"{m}_rel"] = abs(r["methods"][m]["score"].mean() / b["methods"][m]["score"][known].mean() - 1)
                row[f"{m}_relmae"] = abs(r["methods"][m]["mae"].mean() / max(b["methods"][m]["mae"][known].mean(), 1e-12) - 1)
            keep.append(row)
            if not full:
                continue
            print(row["date"], {m: f"{row[m + '_rel']:.1e}" for m in names}, flush=True)
    T = pd.DataFrame(keep)
    T.to_csv(HERE / ("match_year.csv" if full else "match_24.csv"), index=False)
    print("run/size/node mismatches", int((T.runs != T.runs_locked).sum()), int((T["size"] != T.size_locked).sum()), int((T.nodes != T.nodes_locked).sum()), "of", len(T))
    for m in names:
        print(m, "max |rel score|", f"{T[m + '_rel'].max():.2e}", "max |rel mae|", f"{T[m + '_relmae'].max():.2e}", "max per-run score gap", f"{T[m + '_score'].max():.2e}", "max cover gap", f"{T[m + '_cover'].max():.2e}", "days above 1e-6", int((T[m + '_rel'] > 1e-6).sum()))
