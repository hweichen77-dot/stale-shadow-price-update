import glob, json, os, pickle, re, sys, zipfile
import numpy as np
import pandas as pd
V4 = os.path.join(os.environ.get("PROJECT_ROOT", ".."), "experiments/v4")
sys.path.insert(0, V4)
import core

PERIODS = {"Y": ("confirm", "archive_raw"), "A": ("ext_a", "archive_ext"), "B": ("ext_b", "archive_ext"), "C": ("ext_c", "archive_ext")}
out = {"shadow_files": {}, "periods": {}}

for folder in ("archive_raw", "archive_ext"):
    files, mismatched, worst = 0, 0, 0.0
    for j in sorted(glob.glob(f"{V4}/{folder}/shadow_*.json")):
        posted = sorted(pd.Timestamp(d["postDatetime"]) for d in json.load(open(j)))
        stamps = sorted(pd.to_datetime(n.split(".")[3] + n.split(".")[4], format="%Y%m%d%H%M%S") for n in zipfile.ZipFile(j[:-5] + ".zip").namelist())
        files += len(stamps)
        if len(posted) != len(stamps):
            mismatched += abs(len(posted) - len(stamps))
            continue
        gaps = np.array([(a - b).total_seconds() for a, b in zip(posted, stamps)])
        mismatched += int((np.abs(gaps) > 0).sum())
        worst = max(worst, float(np.abs(gaps).max()))
    out["shadow_files"][folder] = {"files": files, "stamp_not_equal_postDatetime": mismatched, "largest_gap_seconds": worst}

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from strict_rerun import price_docs, timing
docs = price_docs()

for p, (name, folder) in PERIODS.items():
    panel = pickle.load(open(f"{V4}/{name}_panel.pkl", "rb"))
    days = pickle.load(open(f"{V4}/{name}_pair60.pkl", "rb"))
    days = days["days"] if isinstance(days, dict) else days
    info = core.prepare(panel)
    count, last = info["count"], info["last"]
    utc, pp, next_run, delay = timing(panel, docs)
    scored, anchor_late, missing_post = 0, 0, 0
    fit_days, fit_days_late, rows_late, window_late = 0, 0, 0, 0
    for d in days:
        pos = d["pos"][d["known"]]
        scored += len(pos)
        a = last[pos]
        ok = ~np.isnat(pp[pos]) & ~np.isnat(pp[a])
        missing_post += int((~ok).sum())
        anchor_late += int((pp[a][ok] > pp[pos][ok]).sum())
        first = d["pos"][0]
        lo = int(panel.times.searchsorted(panel.times[first] - pd.Timedelta(days=core.FIT_DAYS)))
        window = np.arange(lo, count[first])
        rows = window[panel.known[window] & (last[window] >= 0)]
        used = np.unique(np.concatenate([rows, last[rows]]))
        fit_time = pp[first]
        fit_days += 1
        late_rows = int((pp[used] > fit_time).sum())
        late_window = int((pp[window] > fit_time).sum())
        rows_late += late_rows
        window_late += late_window
        fit_days_late += int(late_rows > 0 or late_window > 0)
    label_lag = (panel.posted.asi8 - panel.times.asi8) / 6e10
    out["periods"][p] = {"scored_runs": scored, "runs_without_price_post_time": missing_post,
                         "anchor_price_posted_after_run_price": anchor_late,
                         "fit_days": fit_days, "fit_days_using_price_posted_after_fit": fit_days_late,
                         "training_or_anchor_rows_price_posted_after_fit": rows_late, "window_runs_price_posted_after_fit": window_late,
                         "price_delay_seconds_median": float(np.nanmedian(delay)), "price_delay_seconds_p99": float(np.nanpercentile(delay, 99)),
                         "price_delay_over_300s": int(np.nansum(delay > 300)),
                         "label_lag_minutes_median": float(np.median(label_lag)), "label_lag_minutes_min": float(label_lag.min())}
    print(p, json.dumps(out["periods"][p]))
print(json.dumps(out["shadow_files"]))
json.dump(out, open("timing_audit.json", "w"), indent=1)
