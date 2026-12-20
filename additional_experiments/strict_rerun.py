import glob, json, os, pickle, re, sys
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
V4 = os.path.join(os.environ.get("PROJECT_ROOT", ".."), "experiments/v4")
sys.path.insert(0, V4)
import core, stats
from data import label_matrix

PERIODS = {"Y": "confirm", "A": "ext_a", "B": "ext_b", "C": "ext_c"}


def price_docs():
    docs = {}
    for folder in ("archive_raw", "archive_ext"):
        for j in sorted(glob.glob(f"{V4}/{folder}/lmp_*.json")):
            for d in json.load(open(j)):
                m = re.search(r"_(\d{8})_(\d{6})", d["friendlyName"])
                docs.setdefault(m.group(1) + m.group(2), []).append(pd.Timestamp(d["postDatetime"]))
    return {k: sorted(v) for k, v in docs.items()}


def timing(panel, docs):
    local = panel.times.tz_convert("US/Central").tz_localize(None).floor("s")
    keys = local.strftime("%Y%m%d%H%M%S")
    occurrence = pd.Series(keys).groupby(keys).cumcount().to_numpy()
    delay = np.array([(docs[k][min(o, len(docs[k]) - 1)] - t).total_seconds() for k, o, t in zip(keys, occurrence, local)])
    utc = panel.times.tz_convert("UTC").tz_localize(None).to_numpy()
    price_post = utc + (delay * 1e9).astype("timedelta64[ns]")
    next_run = np.append(utc[1:], np.datetime64("NaT", "ns"))
    return utc, price_post, next_run, delay


def strict_anchor(last, known, price_post):
    out = last.copy()
    for t in np.where((last >= 0) & (price_post[np.maximum(last, 0)] > price_post))[0]:
        s = last[t]
        while s >= 0 and not (known[s] and price_post[s] <= price_post[t]):
            s -= 1
        out[t] = s
    return out


def scored(name, t, rows, pos, fit_rows, at_pos, caps):
    target = t[pos]
    q = core.grouped_quantile(np.abs(t[rows] - fit_rows), fit_rows, at_pos, caps)
    lo, hi = np.clip(at_pos - q, 0.0, caps), np.clip(at_pos + q, 0.0, caps)
    inside = (target >= lo - 1e-9) & (target <= hi + 1e-9)
    active = at_pos > core.ACTIVE
    return {"score": core.score(lo, hi, target).mean(axis=1), "cover_active": (inside & active).sum(axis=1), "n_active": active.sum(axis=1)}


def two_anchor_day(panel, theta, caps, info, day, strict):
    rows, pos = day.rows, day.pos
    prices, ref, last = panel.prices, info["ref"], info["last"]
    t = theta[:, day.chosen]
    truth, folds = t[rows], panel.local_day[rows]
    cols = np.array([c for c in day.cols if c != ref])

    def relative(now, then):
        return core.changes(prices, ref, cols, now, then) - (prices[now, ref].astype(float) - prices[then, ref].astype(float))[:, None]

    model = core.Ridge(relative(rows, last[rows]), truth - t[last[rows]], folds)
    base = scored("last", t, rows, pos, t[last[rows]], t[last[pos]], day.caps)
    out = {}
    for label, anchor_pos in (("original", last[pos]), ("strict", strict[pos])):
        anchor = (t[last[rows]], t[anchor_pos])
        update = core.blend(truth, anchor, model.oof, model.predict(relative(pos, anchor_pos)), day.caps)
        out[label] = {"date": day.date, "pos": pos, "known": panel.known[pos],
                      "methods": {"update": scored("update", t, rows, pos, update[0], update[1], day.caps), "last": base}}
    return out


def job(args):
    cache, dates, strict = args
    panel = pickle.load(open(cache, "rb"))
    names, theta, caps = label_matrix(panel, "pair")
    info = core.prepare(panel)
    out = []
    for date in dates:
        day = core.day_design(panel, theta, caps, info, np.where(panel.local_day == date)[0])
        if len(day.chosen) and len(day.rows) >= 500:
            out.append(two_anchor_day(panel, theta, caps, info, day, strict))
    return out


def run(cache, dates, strict, workers=4):
    if not dates:
        return {}, {}
    workers = min(workers, len(dates))
    with ProcessPoolExecutor(workers) as pool:
        parts = [d for p in pool.map(job, [(cache, dates[i::workers], strict) for i in range(workers)]) for d in p]
    return {d["original"]["date"]: d["original"] for d in parts}, {d["strict"]["date"]: d["strict"] for d in parts}


def rounded(g):
    return {k: (round(v, 3) if k != "p" else v) for k, v in g.items()}


def coverage(days):
    a = sum(d["methods"]["update"]["cover_active"][d["known"]].sum() for d in days)
    n = sum(d["methods"]["update"]["n_active"][d["known"]].sum() for d in days)
    return round(float(a / n), 4)


def mean_score(days, method):
    total = sum(d["methods"][method]["score"][d["known"]].sum() for d in days)
    return round(float(total / sum(d["known"].sum() for d in days)), 3)


def central(x):
    return str(pd.Timestamp(x).tz_localize("UTC").tz_convert("US/Central")) if not pd.isna(x) else ""


if __name__ == "__main__":
    docs = price_docs()
    out, table = {}, []
    for period, name in PERIODS.items():
        cache = f"{V4}/{name}_panel.pkl"
        panel = pickle.load(open(cache, "rb"))
        locked = pickle.load(open(f"{V4}/{name}_pair60.pkl", "rb"))
        locked = locked["days"] if isinstance(locked, dict) else locked
        info = core.prepare(panel)
        last, known = info["last"], panel.known
        utc, price_post, next_run, delay = timing(panel, docs)
        label_post = pd.DatetimeIndex(panel.posted).tz_convert("UTC").tz_localize(None).to_numpy()
        strict = strict_anchor(last, known, price_post)
        anchor_late = (last >= 0) & (price_post[np.maximum(last, 0)] > price_post)
        own_late = price_post > next_run
        is_scored = np.zeros(len(last), bool)
        is_scored[np.concatenate([d["pos"][d["known"]] for d in locked])] = True
        fit_late = 0
        for d in locked:
            first = d["pos"][0]
            lo = int(panel.times.searchsorted(panel.times[first] - pd.Timedelta(days=core.FIT_DAYS)))
            window = np.arange(lo, info["count"][first])
            rows = window[known[window] & (last[window] >= 0)]
            used = np.unique(np.concatenate([rows, last[rows], window]))
            fit_late += int((price_post[used] > price_post[first]).sum() + (label_post[rows] > price_post[first]).sum())
        dates = sorted({d["date"] for d in locked if (anchor_late[d["pos"]] & is_scored[d["pos"]]).any()})
        original, redone = run(cache, dates, strict)
        worst = 0.0
        for d in locked:
            if d["date"] in original:
                for m in ("update", "last"):
                    a, b = original[d["date"]]["methods"][m]["score"], d["methods"][m]["score"]
                    worst = max(worst, float((np.abs(a - b) / np.maximum(np.abs(b), 1.0)).max()))
        assert worst < 1e-9, worst
        merged = [redone.get(d["date"], d) for d in locked]
        for d in merged:
            d["on_time"] = ~own_late[d["pos"]]
        out[period] = {"scored_runs": int(is_scored.sum()),
                       "anchor_late_scored": int((anchor_late & is_scored).sum()),
                       "own_late_scored": int((own_late & is_scored).sum()),
                       "either_late_scored": int(((anchor_late | own_late) & is_scored).sum()),
                       "days_rerun": len(dates), "identity_worst_relative_gap": worst,
                       "fit_inputs_posted_after_first_estimate": fit_late,
                       "negative_price_delays": int((delay < 0).sum()),
                       "strict_anchor_runs_back": [int(x) for x in (last - strict)[anchor_late & is_scored]],
                       "locked": rounded(stats.relative_gain(locked, "update", "last")),
                       "strict_anchor": rounded(stats.relative_gain(merged, "update", "last")),
                       "strict_anchor_and_on_time_only": rounded(stats.relative_gain(merged, "update", "last", mask="on_time")),
                       "score_update_locked": mean_score(locked, "update"), "score_update_strict": mean_score(merged, "update"),
                       "score_last": mean_score(locked, "last"),
                       "coverage_above_1_locked": coverage(locked), "coverage_above_1_strict": coverage(merged)}
        print(period, json.dumps(out[period]), flush=True)
        for t in np.where((anchor_late | own_late) & is_scored)[0]:
            a, s = last[t], strict[t]
            table.append({"period": period, "run": central(utc[t]), "run_prices_posted": central(price_post[t]), "next_run": central(next_run[t]),
                          "anchor_run": central(utc[a]), "anchor_label_posted": central(label_post[a]), "anchor_prices_posted": central(price_post[a]),
                          "anchor_late": bool(anchor_late[t]), "own_late": bool(own_late[t]),
                          "strict_anchor_run": central(utc[s]) if s >= 0 else "", "strict_anchor_prices_posted": central(price_post[s]) if s >= 0 else ""})
    json.dump(out, open("strict_rerun.json", "w"), indent=1)
    pd.DataFrame(table).to_csv("late_runs.csv", index=False)
    print(len(table), "late scored runs listed")
