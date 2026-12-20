import argparse, json, os, pickle, sys
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
V4 = os.path.join(os.environ.get("PROJECT_ROOT", ".."), "experiments/v4")
sys.path.insert(0, V4)
import core
from data import label_matrix
from silent_runs import silent_mask


def light_day(panel, theta, caps, info, day):
    rows, pos = day.rows, day.pos
    prices, ref, last = panel.prices, info["ref"], info["last"]
    t = theta[:, day.chosen]
    truth, folds = t[rows], panel.local_day[rows]
    anchor = (t[last[rows]], t[last[pos]])
    cols = np.array([c for c in day.cols if c != ref])
    def relative(now, then):
        return core.changes(prices, ref, cols, now, then) - (prices[now, ref].astype(float) - prices[then, ref].astype(float))[:, None]
    out = {"last": anchor, "update": core.blended_ridge(truth, anchor, relative(rows, last[rows]), relative(pos, last[pos]), folds, day.caps)}
    target = t[pos]
    res = {"date": day.date, "pos": pos, "known": panel.known[pos], "methods": {}}
    for name, (fit_rows, at_pos) in out.items():
        q = core.grouped_quantile(np.abs(t[rows] - fit_rows), fit_rows, at_pos, day.caps)
        lo, hi = np.clip(at_pos - q, 0.0, day.caps), np.clip(at_pos + q, 0.0, day.caps)
        inside = (target >= lo - 1e-9) & (target <= hi + 1e-9)
        active = at_pos > core.ACTIVE
        res["methods"][name] = {"score": core.score(lo, hi, target).mean(axis=1), "mae": np.abs(target - at_pos).mean(axis=1),
                                "cover_active": (inside & active).sum(axis=1), "n_active": active.sum(axis=1)}
    return res


def job(args):
    cache, dates, unknown = args
    panel = pickle.load(open(cache, "rb"))
    if unknown:
        silent, _, _ = silent_mask(panel)
        panel.known = panel.known & ~silent
    names, theta, caps = label_matrix(panel, "pair")
    info = core.prepare(panel)
    out = []
    for date in dates:
        pos = np.where(panel.local_day == date)[0]
        if not len(pos):
            continue
        day = core.day_design(panel, theta, caps, info, pos)
        if len(day.chosen) and len(day.rows) >= 500:
            out.append(light_day(panel, theta, caps, info, day))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", required=True)
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--unknown", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    assert not os.path.exists(f"{args.name}.pkl"), "result exists"
    dates = args.only or [d.strftime("%Y-%m-%d") for d in pd.date_range(args.start, args.end)]
    with ProcessPoolExecutor(args.workers) as pool:
        parts = list(pool.map(job, [(args.panel, dates[i::args.workers], args.unknown) for i in range(args.workers)]))
    days = sorted((d for p in parts for d in p), key=lambda d: d["date"])
    pickle.dump({"days": days, "args": vars(args)}, open(f"{args.name}.pkl", "wb"))
    print(args.name, len(days), "days")
