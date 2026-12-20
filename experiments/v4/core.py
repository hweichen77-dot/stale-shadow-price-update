from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.linalg
from sklearn.ensemble import ExtraTreesRegressor

from data import label_matrix

ALPHA, FIT_DAYS, MIN_BINDING, MAX_SET = 0.10, 7, 6, 60
PENALTIES = np.logspace(-3, 4, 15)
REFERENCE = "HB_BUSAVG"
TWELVE = ("HB_HOUSTON", "HB_PAN", "HB_SOUTH", "HB_WEST", "LZ_AEN", "LZ_CPS", "LZ_HOUSTON", "LZ_LCRA", "LZ_NORTH", "LZ_RAYBN", "LZ_SOUTH", "LZ_WEST")
ACTIVE, MIN_GROUP, EDGES = 1.0, 50, np.array([1.0, 50.0])
WEIGHTS, FLOORS = (0.25, 0.5, 0.75, 1.0), (0.0, 1.0, 5.0, 20.0)


def stable_svd(a):
    try:
        return np.linalg.svd(a, full_matrices=False)
    except np.linalg.LinAlgError:
        return scipy.linalg.svd(a, full_matrices=False, lapack_driver="gesvd")


class Ridge:
    def __init__(self, x, y, folds):
        self.low, self.high = x.min(axis=0), x.max(axis=0)
        self.oof = np.zeros_like(y)
        losses = np.zeros((len(PENALTIES), y.shape[1]))
        held = np.zeros((len(PENALTIES),) + y.shape)
        for f in np.unique(folds):
            out = folds == f
            parts = self.decompose(x[~out], y[~out])
            rotated = self.rotate(np.clip(x[out], x[~out].min(axis=0), x[~out].max(axis=0)), parts)
            for i, penalty in enumerate(PENALTIES * (~out).sum()):
                held[i][out] = rotated @ self.shrink(parts, penalty) + parts["mean"]
                losses[i] += ((y[out] - held[i][out]) ** 2).sum(axis=0)
        self.choice = losses.argmin(axis=0)
        self.parts = self.decompose(x, y)
        self.weights = np.empty((len(self.parts["s"]), y.shape[1]))
        for i, penalty in enumerate(PENALTIES * len(x)):
            pick = self.choice == i
            self.weights[:, pick] = self.shrink(self.parts, penalty)[:, pick]
        for j, i in enumerate(self.choice):
            self.oof[:, j] = held[i][:, j]

    @staticmethod
    def decompose(x, y):
        mu, sd = x.mean(axis=0), x.std(axis=0)
        sd = np.where(sd > 1e-9, sd, 1.0)
        mean = y.mean(axis=0)
        u, s, vt = stable_svd((x - mu) / sd)
        return {"mu": mu, "sd": sd, "mean": mean, "s": s, "vt": vt, "uy": u.T @ (y - mean)}

    @staticmethod
    def shrink(parts, penalty):
        return (parts["s"] / (parts["s"] ** 2 + penalty))[:, None] * parts["uy"]

    @staticmethod
    def rotate(x, parts):
        return ((x - parts["mu"]) / parts["sd"]) @ parts["vt"].T

    def predict(self, x):
        return self.rotate(np.clip(x, self.low, self.high), self.parts) @ self.weights + self.parts["mean"]


def bounded_least_squares(theta, z, query, caps):
    design = np.column_stack([theta, np.ones(len(theta))])
    coef = np.linalg.lstsq(design, z, rcond=None)[0]
    scale = np.maximum((z - design @ coef).std(axis=0), 1e-6)
    g = (coef[:-1] / scale) * caps[:, None]
    h, r = g @ g.T, ((query - coef[-1]) / scale) @ g.T
    step = 1.0 / (np.linalg.eigvalsh(h)[-1] + 1e-9)
    u = np.zeros_like(r)
    v, t = u, 1.0
    for _ in range(300):
        new = np.clip(v - step * (v @ h - r), 0.0, 1.0)
        t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
        v, u, t = new + ((t - 1) / t_new) * (new - u), new, t_new
    return u * caps


def availability(panel):
    posted = np.maximum.accumulate(panel.posted.asi8)
    count = np.searchsorted(posted, panel.times.asi8, side="right")
    count = np.minimum(count, np.arange(len(count)))
    known_before = np.where(panel.known, np.arange(len(count)), -1)
    latest = np.maximum.accumulate(known_before)
    last = np.where(count >= 1, latest[np.maximum(count - 1, 0)], -1)
    return count, last


def prepare(panel):
    count, last = availability(panel)
    ref = int(np.where(panel.nodes == REFERENCE)[0][0])
    missing = np.isnan(panel.prices)
    spread = np.nanmax(panel.prices, axis=1).astype(float) - np.nanmin(panel.prices, axis=1)
    return {"count": count, "last": last, "ref": ref, "missing": missing, "spread": spread}


def changes(prices, ref, cols, now, then):
    delta = prices[np.ix_(now, cols)].astype(float) - prices[np.ix_(then, cols)].astype(float)
    anchor = prices[now, ref].astype(float) - prices[then, ref].astype(float)
    return np.where(np.isnan(delta), anchor[:, None], delta)


def levels(prices, ref, cols, now):
    block = prices[np.ix_(now, cols)].astype(float)
    return np.where(np.isnan(block), prices[now, ref].astype(float)[:, None], block)


@dataclass
class Day:
    date: str
    pos: np.ndarray
    rows: np.ndarray
    cols: np.ndarray
    chosen: np.ndarray
    caps: np.ndarray


def day_design(panel, theta, caps, info, pos, max_set=MAX_SET):
    first = pos[0]
    start = panel.times[first] - pd.Timedelta(days=FIT_DAYS)
    lo = int(panel.times.searchsorted(start))
    rows = np.arange(lo, info["count"][first])
    rows = rows[panel.known[rows] & (info["last"][rows] >= 0)]
    binding = (theta[rows] > 0).sum(axis=0)
    eligible = np.where(binding >= MIN_BINDING)[0]
    chosen = eligible[np.argsort(-binding[eligible], kind="stable")][:max_set]
    window = np.arange(lo, info["count"][first])
    cap = np.nanmax(caps[np.ix_(window, chosen)], axis=0)
    complete = ~info["missing"][window].any(axis=0)
    cols = np.where(complete)[0]
    block = panel.prices[np.ix_(window, cols)]
    _, keep = np.unique(block, axis=1, return_index=True)
    cols = cols[np.sort(keep)]
    if info["ref"] not in cols:
        cols = np.sort(np.append(cols, info["ref"]))
    return Day(panel.local_day[first], pos, rows, cols, chosen, cap)


def blended_ridge(truth, anchor, x_rows, x_pos, folds, caps, bounded=True):
    model = Ridge(x_rows, truth - anchor[0], folds)
    return blend(truth, anchor, model.oof, model.predict(x_pos), caps, bounded)


def estimates(panel, theta, info, day, heavy):
    rows, pos, caps = day.rows, day.pos, day.caps
    prices, ref, last = panel.prices, info["ref"], info["last"]
    t = theta[:, day.chosen]
    truth, folds = t[rows], panel.local_day[rows]
    anchor = (t[last[rows]], t[last[pos]])
    spread_cols = np.array([c for c in day.cols if c != ref])
    twelve = np.array([int(np.where(panel.nodes == n)[0][0]) for n in TWELVE])

    def relative(cols, now, then):
        return changes(prices, ref, cols, now, then) - (prices[now, ref].astype(float) - prices[then, ref].astype(float))[:, None]

    older = last[last]
    stale_rows, stale_pos = np.where(older[rows] >= 0, older[rows], last[rows]), np.where(older[pos] >= 0, older[pos], last[pos])
    x_rows, x_pos = relative(spread_cols, rows, last[rows]), relative(spread_cols, pos, last[pos])
    out = {"last": anchor, "bound5": (t[np.maximum(rows - 1, 0)], t[np.maximum(pos - 1, 0)]),
           "zero": (np.zeros_like(anchor[0]), np.zeros_like(anchor[1]))}
    out["update"] = blended_ridge(truth, anchor, x_rows, x_pos, folds, caps)
    out["unbounded"] = blended_ridge(truth, anchor, x_rows, x_pos, folds, caps, bounded=False)
    out["raw"] = blended_ridge(truth, anchor, changes(prices, ref, day.cols, rows, last[rows]), changes(prices, ref, day.cols, pos, last[pos]), folds, caps)
    out["twelve"] = blended_ridge(truth, anchor, relative(twelve, rows, last[rows]), relative(twelve, pos, last[pos]), folds, caps)
    out["stale"] = blended_ridge(truth, anchor, relative(spread_cols, last[rows], stale_rows), relative(spread_cols, last[pos], stale_pos), folds, caps)
    l_rows, l_pos = levels(prices, ref, day.cols, rows), levels(prices, ref, day.cols, pos)
    inverse = Ridge(l_rows, truth, folds)
    out["inverse"] = (np.clip(inverse.oof, 0.0, caps), np.clip(inverse.predict(l_pos), 0.0, caps))
    if heavy:
        r_rows, r_pos = l_rows - prices[rows, ref].astype(float)[:, None], l_pos - prices[pos, ref].astype(float)[:, None]
        fitted = np.zeros_like(anchor[0])
        for f in np.unique(folds):
            held = folds == f
            fitted[held] = bounded_least_squares(truth[~held], r_rows[~held], r_rows[held], caps)
        out["bounded"] = (fitted, bounded_least_squares(truth, r_rows, r_pos, caps))
        target, forest = truth - anchor[0], np.zeros_like(anchor[0])
        settings = dict(n_estimators=60, min_samples_leaf=2, max_features=0.3, n_jobs=1, random_state=0)
        for f in np.unique(folds):
            held = folds == f
            forest[held] = ExtraTreesRegressor(**settings).fit(x_rows[~held], target[~held]).predict(x_rows[held]).reshape(held.sum(), -1)
        model = ExtraTreesRegressor(**settings).fit(x_rows, target)
        out["trees"] = blend(truth, anchor, forest, model.predict(x_pos).reshape(len(pos), -1), caps)
    return t, out


def blend(truth, anchor, change_rows, change_pos, caps, bounded=True):
    best, loss = (anchor[0].copy(), anchor[1].copy()), np.abs(truth - anchor[0]).mean(axis=0)
    for weight in WEIGHTS:
        for floor in FLOORS if bounded else (0.0,):
            rows, pos = (a + weight * c for a, c in zip(anchor, (change_rows, change_pos)))
            if bounded:
                rows, pos = np.clip(rows, 0.0, caps), np.clip(pos, 0.0, caps)
                rows, pos = np.where(rows < floor, 0.0, rows), np.where(pos < floor, 0.0, pos)
            trial = np.abs(truth - rows).mean(axis=0)
            better = trial < loss
            best[0][:, better], best[1][:, better] = rows[:, better], pos[:, better]
            loss = np.minimum(loss, trial)
    return best


def quantile(errors):
    n = len(errors)
    k = min(int(np.ceil((n + 1) * (1 - ALPHA))), n)
    return np.sort(errors, axis=0)[k - 1]


def grouped_quantile(errors, fit_rows, at_pos, caps):
    out = np.empty_like(at_pos)
    fit_bin, pos_bin = np.searchsorted(EDGES, fit_rows, side="left"), np.searchsorted(EDGES, at_pos, side="left")
    for level in range(len(EDGES) + 1):
        fit_mask, pos_mask = fit_bin == level, pos_bin == level
        shared = errors[fit_mask]
        default = quantile(shared[:, None])[0] if len(shared) >= MIN_GROUP else np.inf
        for j in np.where(pos_mask.any(axis=0))[0]:
            own = errors[fit_mask[:, j], j]
            out[pos_mask[:, j], j] = quantile(own[:, None])[0] if len(own) >= MIN_GROUP else default
    return np.minimum(out, caps)


def score(lo, hi, truth):
    return (hi - lo) + (2 / ALPHA) * np.maximum(lo - truth, 0) + (2 / ALPHA) * np.maximum(truth - hi, 0)


def evaluate_day(panel, theta, caps, info, day, heavy):
    t, out = estimates(panel, theta, info, day, heavy)
    truth = t[day.pos]
    result = {"date": day.date, "n": len(day.pos), "size": len(day.chosen), "nodes": len(day.cols), "pos": day.pos}
    result["binding"] = (truth > 0).any(axis=1)
    result["mass"], result["mass_all"] = truth.sum(axis=1), theta[day.pos].sum(axis=1)
    result["known"], result["spread"] = panel.known[day.pos], info["spread"][day.pos]
    result["above_cap"] = int((truth > day.caps + 1e-9).sum())
    result["missing_cells"] = int(info["missing"][np.ix_(day.pos, day.cols)].sum())
    result["methods"] = {}
    for name, (fit_rows, at_pos) in out.items():
        q = grouped_quantile(np.abs(t[day.rows] - fit_rows), fit_rows, at_pos, day.caps)
        lo, hi = at_pos - q, at_pos + q
        if name != "unbounded":
            lo, hi = np.clip(lo, 0.0, day.caps), np.clip(hi, 0.0, day.caps)
        assert (lo <= hi).all()
        inside = (truth >= lo - 1e-9) & (truth <= hi + 1e-9)
        positive, active = truth > 0, at_pos > ACTIVE
        result["methods"][name] = {"score": score(lo, hi, truth).mean(axis=1), "mae": np.abs(truth - at_pos).mean(axis=1),
                                   "abs": np.abs(truth - at_pos).sum(axis=1), "cover": inside.mean(axis=1), "width": (hi - lo).mean(axis=1),
                                   "cover_binding": (inside & positive).sum(axis=1), "n_positive": positive.sum(axis=1),
                                   "cover_active": (inside & active).sum(axis=1), "n_active": active.sum(axis=1)}
    return result


def evaluate(panel, unit="pair", max_set=MAX_SET, heavy=False, skip_days=FIT_DAYS, only=None, eval_from=None):
    names, theta, caps = label_matrix(panel, unit)
    info = prepare(panel)
    days = []
    for k, date in enumerate(pd.unique(panel.local_day)):
        if k < skip_days or (only is not None and date not in only) or (eval_from is not None and k < eval_from):
            continue
        day = day_design(panel, theta, caps, info, np.where(panel.local_day == date)[0], max_set)
        if len(day.chosen) and len(day.rows) >= 500:
            days.append(evaluate_day(panel, theta, caps, info, day, heavy))
    return days
