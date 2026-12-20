import glob, json, os, pickle, sys, zipfile
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from strict_rerun import V4, PERIODS, price_docs, timing, strict_anchor
import core


def label_stamp_check():
    files = mismatched = 0
    for folder in ("archive_raw", "archive_ext"):
        for bundle in sorted(glob.glob(f"{V4}/{folder}/shadow_*.zip")):
            posts = sorted(d["postDatetime"][:19].replace("-", "").replace("T", "").replace(":", "") for d in json.load(open(bundle[:-4] + ".json")))
            with zipfile.ZipFile(bundle) as z:
                stamps = sorted(n.split(".")[3] + n.split(".")[4] for n in z.namelist())
            files += len(stamps)
            mismatched += sum(a != b for a, b in zip(stamps, posts)) + abs(len(stamps) - len(posts))
    return files, mismatched


def period_sets(name, docs):
    panel = pickle.load(open(f"{V4}/{name}_panel.pkl", "rb"))
    locked = pickle.load(open(f"{V4}/{name}_pair60.pkl", "rb"))
    locked = locked["days"] if isinstance(locked, dict) else locked
    info = core.prepare(panel)
    count, last, known = info["count"], info["last"], panel.known
    utc, price_post, next_run, delay = timing(panel, docs)
    label_post = pd.DatetimeIndex(panel.posted).tz_convert("UTC").tz_localize(None).to_numpy()
    strict = strict_anchor(last, known, price_post)
    scored = np.zeros(len(last), bool)
    scored[np.concatenate([d["pos"][d["known"]] for d in locked])] = True
    own = price_post > next_run
    anchor = (last >= 0) & (price_post[np.maximum(last, 0)] > price_post)
    ready = np.full(len(last), np.datetime64("NaT", "ns"))
    first_of = np.full(len(last), -1)
    labels_after_first_dispatch = prices_after_first_estimate = 0
    for d in locked:
        first = d["pos"][0]
        lo = int(panel.times.searchsorted(panel.times[first] - pd.Timedelta(days=core.FIT_DAYS)))
        window = np.arange(lo, count[first])
        rows = window[known[window] & (last[window] >= 0)]
        price_inputs = np.unique(np.concatenate([window, last[rows]]))
        label_inputs = np.unique(np.concatenate([window[known[window]], last[rows]]))
        labels_after_first_dispatch += int((label_post[label_inputs] > utc[first]).sum())
        prices_after_first_estimate += int((price_post[price_inputs] > price_post[first]).sum())
        ready[d["pos"]] = max(price_post[price_inputs].max(), label_post[label_inputs].max())
        first_of[d["pos"]] = first
    kept = scored & ~own
    moved = scored & anchor
    anchor_of_moved = last[moved]
    s = strict[moved]
    return {
        "scored_runs": int(scored.sum()),
        "A_own_prices_after_next_run_scored": int((own & scored).sum()),
        "A_own_prices_after_next_run_all_runs": int(own.sum()),
        "A_and_posted_after_own_label": int((own & scored & (price_post > label_post)).sum()),
        "B_anchor_prices_after_own_prices_scored": int(moved.sum()),
        "B_anchor_prices_after_own_prices_all_runs": int(anchor.sum()),
        "A_and_B_scored": int((own & anchor & scored).sum()),
        "A_or_B_scored": int(((own | anchor) & scored).sum()),
        "B_runs_whose_anchor_is_an_A_run": int(own[anchor_of_moved].sum()),
        "B_days": sorted({str(panel.local_day[i]) for i in np.where(moved)[0]}),
        "original_anchor_label_after_dispatch_scored": int((label_post[last[scored]] > utc[scored]).sum()),
        "strict_anchor_label_after_dispatch": int((label_post[s] > utc[moved]).sum()),
        "strict_anchor_prices_after_own_prices": int((price_post[s] > price_post[moved]).sum()),
        "strict_anchor_unknown_or_missing": int((~known[s] | (s < 0)).sum()),
        "fit_labels_after_first_dispatch": labels_after_first_dispatch,
        "fit_prices_after_first_estimate": prices_after_first_estimate,
        "scored_runs_estimated_before_fit_inputs_posted": int((ready[scored] > price_post[scored]).sum()),
        "sensitivity_runs_estimated_before_fit_inputs_posted": int((ready[kept] > price_post[kept]).sum()),
        "scored_runs_before_first_estimate_of_day": int((price_post[scored] < price_post[first_of[scored]]).sum()),
        "negative_price_delays": int((delay < 0).sum()),
        "sensitivity_scored_runs": int(kept.sum()),
        "sensitivity_reanchored_runs": int((kept & anchor).sum()),
    }


if __name__ == "__main__":
    files, mismatched = label_stamp_check()
    docs = price_docs()
    out = {"label_files": files, "label_file_stamp_vs_archive_postDatetime_mismatches": mismatched}
    for period, name in PERIODS.items():
        out[period] = period_sets(name, docs)
        print(period, json.dumps(out[period]), flush=True)
    json.dump(out, open("timing_sets.json", "w"), indent=1)
    print(files, "label files,", mismatched, "stamp mismatches")
