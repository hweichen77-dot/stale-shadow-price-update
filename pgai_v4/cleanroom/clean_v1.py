import os

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "3")

import glob
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path("../../pgai_v4/cleanroom")
CACHE = HERE / "cache"
MISSING = np.iinfo(np.int32).min
ZONE = "America/Chicago"
TWELVE = ["HB_HOUSTON", "HB_PAN", "HB_SOUTH", "HB_WEST", "LZ_AEN", "LZ_CPS", "LZ_HOUSTON", "LZ_LCRA", "LZ_NORTH", "LZ_RAYBN", "LZ_SOUTH", "LZ_WEST"]
REFERENCE = "HB_BUSAVG"
PENALTIES = np.logspace(-3, 4, 15)
WEIGHTS = [0.0, 0.25, 0.5, 0.75, 1.0]
FLOORS = [0.0, 1.0, 5.0, 20.0]
ALPHA = 0.1


def to_utc(stamps, flags):
    naive = pd.DatetimeIndex(stamps)
    return naive.tz_localize(ZONE, ambiguous=np.asarray(flags) == "N").tz_convert("UTC").tz_localize(None)


def month_files(kind, start, stop):
    out = []
    for path in sorted(CACHE.glob(f"{kind}_*-??.{'npz' if kind == 'lmp' else 'pkl'}")):
        lo, hi = path.stem.split("_")[1:3]
        if pd.Timestamp(lo) < stop and pd.Timestamp(hi) > start:
            out.append(path)
    return out


def load_prices(start, stop):
    frames = []
    for path in month_files("lmp", start, stop):
        z = np.load(path)
        local = pd.to_datetime(z["stamps"], format="%m/%d/%Y %H:%M:%S")
        keep = (local >= start) & (local < stop)
        cents = z["cents"][keep]
        values = np.where(cents == MISSING, np.nan, cents / 100.0)
        index = pd.MultiIndex.from_arrays([local[keep], z["flags"][keep]], names=["local", "flag"])
        frames.append(pd.DataFrame(values, index=index, columns=z["points"]))
    table = pd.concat(frames)
    utc = to_utc(table.index.get_level_values(0), table.index.get_level_values(1))
    order = np.argsort(utc.values, kind="stable")
    return table.iloc[order], utc[order]


def load_labels(start, stop):
    frames = [pd.read_pickle(p) for p in month_files("shadow", start, stop + pd.Timedelta(days=1))]
    rows = pd.concat(frames, ignore_index=True)
    rows["local"] = pd.to_datetime(rows.SCEDTimeStamp, format="%m/%d/%Y %H:%M:%S")
    rows = rows[(rows.local >= start) & (rows.local < stop)].copy()
    rows["utc"] = to_utc(rows.local, rows.RepeatedHourFlag).values
    rows["hour"] = rows.utc.dt.floor("h")
    head = rows.drop_duplicates("file")[["file", "post", "hour"]].copy()
    naive = pd.to_datetime(head.post, format="%Y%m%d%H%M%S")
    first = naive.dt.tz_localize(ZONE, ambiguous=np.ones(len(head), bool)).dt.tz_convert("UTC").dt.tz_localize(None)
    second = naive.dt.tz_localize(ZONE, ambiguous=np.zeros(len(head), bool)).dt.tz_convert("UTC").dt.tz_localize(None)
    head["posted"] = np.where(first >= head.hour + pd.Timedelta(hours=1), first, second)
    posted = head.groupby("hour").posted.min()
    rows["pair"] = list(zip(rows.ConstraintName, rows.ContingencyName))
    return rows, posted


class Day:
    def __init__(self, date):
        self.date = pd.Timestamp(date)
        start, stop = self.date - pd.Timedelta(days=9), self.date + pd.Timedelta(days=1)
        start = max(start, pd.Timestamp("2024-08-22"))
        table, utc = load_prices(start, stop)
        rows, posted = load_labels(start, stop)
        local_day = table.index.get_level_values(0).normalize()
        raw = table.to_numpy()
        hour = utc.floor("h")
        post = posted.reindex(hour).to_numpy()
        no_file = pd.isna(post)
        equal = np.nanmax(raw, 1) - np.nanmin(raw, 1) == 0
        assumed = (hour + pd.Timedelta(minutes=65)).to_numpy()
        post = np.where(no_file & equal, assumed, post)
        known = ~pd.isna(post)
        self.post = post
        self.known = known
        t = utc.to_numpy()
        midnight = pd.Timestamp(self.date).tz_localize(ZONE).tz_convert("UTC").tz_localize(None).to_datetime64()
        in_days = (local_day >= self.date - pd.Timedelta(days=7)) & (local_day < self.date)
        fit = in_days & known & np.where(known, post <= midnight, False)
        test_all = np.asarray(local_day == self.date)
        test = test_all & known
        self.unknown_test = int((test_all & ~known).sum())
        position = {v: i for i, v in enumerate(t)}
        rows["run"] = rows.utc.map(lambda v: position.get(np.datetime64(v), -1))
        rows = rows[rows.run >= 0]
        fit_rows = rows[fit[rows.run.to_numpy()]]
        binding = fit_rows[fit_rows.ShadowPrice > 0].groupby("pair").run.nunique()
        binding = binding[binding >= 6]
        self.pairs = sorted(binding.index, key=lambda p: (-binding[p], p))[:60]
        column = {p: j for j, p in enumerate(self.pairs)}
        mine = rows[rows.pair.isin(column)]
        labels = np.zeros((len(t), len(self.pairs)))
        labels[mine.run.to_numpy(), mine.pair.map(column).to_numpy()] = mine.ShadowPrice.to_numpy()
        caps = fit_rows[fit_rows.pair.isin(column)].groupby("pair").MaxShadowPrice.max()
        self.cap = np.array([float(caps[p]) for p in self.pairs])
        anchor = np.full(len(t), -1)
        known_idx = np.flatnonzero(known)
        for i in range(len(t)):
            avail = known_idx[post[known_idx] <= t[i]]
            if len(avail):
                anchor[i] = avail.max()
        stale_to = np.full(len(t), -1)
        for i in range(len(t)):
            if anchor[i] >= 0:
                stale_to[i] = np.flatnonzero(t <= post[anchor[i]]).max()
        fit &= anchor >= 0
        window_prices = raw[np.asarray(in_days)]
        complete = ~np.isnan(window_prices).any(0)
        names = table.columns.to_numpy()
        seen, nodes = set(), []
        for j in np.flatnonzero(complete):
            key = window_prices[:, j].tobytes()
            if key not in seen:
                seen.add(key)
                nodes.append(j)
        self.nodes = np.array(nodes)
        ref = raw[:, list(names).index(REFERENCE)]
        self.fit_rows, self.test_rows = np.flatnonzero(fit), np.flatnonzero(test)
        self.y = labels
        self.anchor = anchor
        self.fold = local_day.to_numpy()[self.fit_rows]
        twelve = [list(names).index(n) for n in TWELVE]

        def change(cols, target, relative):
            base = raw[np.ix_(anchor.clip(0), cols)]
            now = raw[np.ix_(target.clip(0), cols)]
            move = now - base
            shift = (ref[target.clip(0)] - ref[anchor.clip(0)])[:, None]
            move = np.where(np.isnan(move), shift, move)
            return move - shift if relative else move

        here = np.arange(len(t))
        level = raw[:, self.nodes] - ref[:, None]
        fill = level[self.fit_rows].mean(0)
        level = np.where(np.isnan(level), fill, level)
        self.features = {
            "update": change(self.nodes, here, True),
            "raw": change(self.nodes, here, False),
            "twelve": change(twelve, here, True),
            "stale": change(self.nodes, stale_to, True),
            "inverse": level,
        }
        self.features["unbounded"] = self.features["update"]


def quantile(errors):
    ordered = np.sort(errors)
    rank = int(np.ceil((len(ordered) + 1) * (1 - ALPHA)))
    return ordered[min(rank, len(ordered)) - 1]


def group_of(estimate):
    size = np.abs(estimate)
    return np.where(size <= 1, 0, np.where(size <= 50, 1, 2))


def intervals(fit_est, fit_y, test_est, cap, bounded):
    err = np.abs(fit_y - fit_est)
    g_fit, g_test = group_of(fit_est), group_of(test_est)
    half = np.zeros_like(test_est)
    pooled = {}
    for g in range(3):
        values = err[g_fit == g]
        pooled[g] = quantile(values) if len(values) else quantile(err.ravel())
    for j in range(test_est.shape[1]):
        for g in range(3):
            own = err[g_fit[:, j] == g, j]
            half[g_test[:, j] == g, j] = quantile(own) if len(own) >= 50 else pooled[g]
    lo, hi = test_est - half, test_est + half
    if bounded:
        lo, hi = np.clip(lo, 0, cap), np.clip(hi, 0, cap)
    return lo, hi


def summarize(y, est, lo, hi):
    score = (hi - lo) + (2 / ALPHA) * np.maximum(lo - y, 0) + (2 / ALPHA) * np.maximum(y - hi, 0)
    return {"score": score.mean(1), "mae": np.abs(y - est).mean(1), "cover": ((y >= lo) & (y <= hi)).mean(1), "width": (hi - lo).mean(1), "est": est, "lo": lo, "hi": hi}


def ridge_paths(train, target, apply_to):
    mean = train.mean(0)
    centered = train - mean
    level = target.mean(0)
    values, vectors = np.linalg.eigh(centered.T @ centered)
    values = np.maximum(values, 0)
    projected = vectors.T @ (centered.T @ (target - level))
    scores = (apply_to - mean) @ vectors
    n = len(train)
    return np.stack([scores @ (projected / (values + lam * n)[:, None]) + level for lam in PENALTIES])


def shape(anchor, move, w, floor, cap, bounded):
    est = anchor + w * move
    if bounded:
        est = np.clip(est, 0, cap)
    return np.where(np.abs(est) < floor, 0.0, est)


def run_ridge(day, name):
    X = day.features[name]
    fit, test = day.fit_rows, day.test_rows
    lo, hi = X[fit].min(0), X[fit].max(0)
    mean, sd = X[fit].mean(0), X[fit].std(0)
    keep = sd > 1e-9
    Z = (np.clip(X, lo, hi)[:, keep] - mean[keep]) / sd[keep]
    bounded = name != "unbounded"
    base = np.zeros_like(day.y) if name == "inverse" else day.y[day.anchor.clip(0)]
    target = (day.y - base)[fit]
    held = np.zeros((len(PENALTIES), len(fit), len(day.pairs)))
    for d in np.unique(day.fold):
        out = day.fold == d
        held[:, out] = ridge_paths(Z[fit][~out], target[~out], Z[fit][out])
    loss = ((held - target) ** 2).mean(1)
    best = loss.argmin(0)
    cols = np.arange(len(day.pairs))
    move_fit = held[best, :, cols].T
    full = ridge_paths(Z[fit], target, Z[test])
    move_test = full[best, :, cols].T
    y_fit, b_fit, b_test = day.y[fit], base[fit], base[test]
    weights = [1.0] if name == "inverse" else WEIGHTS
    est_fit, est_test = np.zeros_like(y_fit), np.zeros((len(test), len(cols)))
    chosen = []
    for j in cols:
        table = []
        for w in weights:
            for f in FLOORS:
                e = shape(b_fit[:, j], move_fit[:, j], w, f, day.cap[j], bounded)
                table.append((np.abs(e - y_fit[:, j]).mean(), w, f))
        k = int(np.argmin([r[0] for r in table]))
        _, w, f = table[k]
        chosen.append((float(PENALTIES[best[j]]), w, f))
        est_fit[:, j] = shape(b_fit[:, j], move_fit[:, j], w, f, day.cap[j], bounded)
        est_test[:, j] = shape(b_test[:, j], move_test[:, j], w, f, day.cap[j], bounded)
    lo_i, hi_i = intervals(est_fit, y_fit, est_test, day.cap, bounded)
    out = summarize(day.y[test], est_test, lo_i, hi_i)
    out["chosen"] = chosen
    out["columns"] = int(keep.sum())
    return out


def run_day(date):
    day = Day(date)
    base = day.y[day.anchor.clip(0)]
    lo, hi = intervals(base[day.fit_rows], day.y[day.fit_rows], base[day.test_rows], day.cap, True)
    methods = {"last": summarize(day.y[day.test_rows], base[day.test_rows], lo, hi)}
    for name in ["update", "unbounded", "raw", "twelve", "stale", "inverse"]:
        methods[name] = run_ridge(day, name)
    return {"date": str(date)[:10], "n": len(day.test_rows), "nfit": len(day.fit_rows), "size": len(day.pairs), "nodes": len(day.nodes), "pairs": day.pairs, "cap": day.cap, "unknown": day.unknown_test, "y": day.y[day.test_rows], "methods": methods}


DAYS = [f"{y}-{m:02d}-{d:02d}" for y, m in [(2024, m) for m in range(9, 13)] + [(2025, m) for m in range(1, 9)] for d in (5, 20)]

if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        results = []
        for r in pool.map(run_day, DAYS):
            results.append(r)
            print(r["date"], r["n"], r["nfit"], r["size"], r["nodes"], {k: round(float(v["score"].mean()), 4) for k, v in r["methods"].items()}, flush=True)
    pickle.dump(results, open(HERE / "clean_v1.pkl", "wb"))
