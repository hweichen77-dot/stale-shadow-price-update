import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.dont_write_bytecode = True
sys.path[:0] = [str(ROOT / "v5"), str(ROOT / "v4_paper"), str(ROOT / "v4")]

import core
import derive
import extra
import stats
from data import label_matrix

PERIODS = {"year1": ("confirm", "2024-09-01", "2025-08-31"), "a": ("ext_a", "2025-09-02", "2025-12-04"), "b": ("ext_b", "2025-12-05", "2026-08-27"), "c": ("ext_c", "2026-08-28", "2026-10-31")}
SETS = derive.SETS


def window(start, end):
    return pd.Timestamp(start, tz="US/Central"), pd.Timestamp(end, tz="US/Central") + pd.Timedelta(days=1)


def concentration(days):
    out = {}
    for name in ("last", "update"):
        x = np.sort(np.concatenate([d["methods"][name]["score"][d["known"]] for d in days]))[::-1]
        out[name] = {"top10pct_runs_share": float(x[: len(x) // 10].sum() / x.sum())}
    width = np.concatenate([d["methods"]["update"]["width"][d["known"]] for d in days]).mean()
    score = np.concatenate([d["methods"]["update"]["score"][d["known"]] for d in days]).mean()
    out["update_miss_penalty_share"] = float(1 - width / score)
    return out


def blind_pair(panel):
    names, theta, caps = label_matrix(panel, "pair")
    info = core.prepare(panel)
    target = int(np.where(names == "HHGTOM_1|BASE CASE")[0][0])
    spread = np.nanmax(panel.prices, axis=1).astype(float) - np.nanmin(panel.prices, axis=1)
    flat = np.where((spread < 0.005) & (theta[:, target] > 0) & (panel.local_day >= "2024-09-01") & (panel.local_day <= "2025-08-31"))[0]
    date = panel.local_day[flat[0]]
    day = core.day_design(panel, theta, caps, info, np.where(panel.local_day == date)[0])
    window_rows = np.arange(day.rows[0], day.pos[-1] + 1)
    window_rows = window_rows[panel.known[window_rows]]
    cols = np.array([c for c in day.cols if c != info["ref"]])
    level = core.levels(panel.prices, info["ref"], cols, window_rows) - panel.prices[window_rows, info["ref"]].astype(float)[:, None]
    bound = np.where((theta[window_rows] > 0).any(axis=0))[0]
    slopes, _, _ = extra.fit_map(level, theta[np.ix_(window_rows, bound)])
    k = int(np.where(bound == target)[0][0])
    return {"date": str(date), "flat_runs": int(len(flat)), "only_positive_pair": bool(((theta[flat] > 0).sum(axis=1) == 1).all()), "price_min": float(theta[flat, target].min()), "price_max": float(theta[flat, target].max()),
            "binding_runs_in_window": int((theta[window_rows, target] > 0).sum()), "largest_shift_factor": float(np.abs(slopes[k]).max()), "median_largest_all_pairs": float(np.median(np.abs(slopes).max(axis=1)))}


def blind_pairs(panel, start, end):
    names, theta, caps = label_matrix(panel, "pair")
    info = core.prepare(panel)
    spread = np.nanmax(panel.prices, axis=1).astype(float) - np.nanmin(panel.prices, axis=1)
    inside = (panel.local_day >= start) & (panel.local_day <= end)
    flat = (spread < 0.005) & inside
    out = {}
    for target in np.where((theta[flat] > 1).any(axis=0))[0]:
        runs = np.where(flat & (theta[:, target] > 0))[0]
        date = panel.local_day[runs[0]]
        day = core.day_design(panel, theta, caps, info, np.where(panel.local_day == date)[0])
        window_rows = np.arange(day.rows[0], day.pos[-1] + 1)
        window_rows = window_rows[panel.known[window_rows]]
        cols = np.array([c for c in day.cols if c != info["ref"]])
        level = core.levels(panel.prices, info["ref"], cols, window_rows) - panel.prices[window_rows, info["ref"]].astype(float)[:, None]
        bound = np.where((theta[window_rows] > 0).any(axis=0))[0]
        slopes, _, _ = extra.fit_map(level, theta[np.ix_(window_rows, bound)])
        k = int(np.where(bound == target)[0][0])
        out[str(names[target])] = {"flat_runs": int(len(runs)), "first_date": str(date), "last_date": str(panel.local_day[runs[-1]]), "price_min": float(theta[runs, target].min()), "price_max": float(theta[runs, target].max()),
                                   "largest_shift_factor": float(np.abs(slopes[k]).max()), "median_largest_all_pairs": float(np.median(np.abs(slopes).max(axis=1)))}
    return out


def event(panel):
    local = panel.times.tz_convert("US/Central").strftime("%Y-%m-%d %H:%M")
    i = int(np.where(local == "2025-02-19 06:55")[0][0])
    names, theta, caps = label_matrix(panel, "pair")
    info = core.prepare(panel)
    rows = np.where(panel.local_day == "2025-02-19")[0]
    test = (panel.local_day >= "2024-09-01") & (panel.local_day <= "2025-08-31")
    day = core.day_design(panel, theta, caps, info, rows)
    return {"max_price": float(np.nanmax(panel.prices[i])), "binding_pairs": int((theta[i] > 0).sum()), "day_mass_share": float(theta[rows].sum() / theta[test].sum()), "day_monitored_share": float(theta[np.ix_(rows, day.chosen)].sum() / theta[rows].sum())}


def main(keys):
    target = HERE / "derived5.json"
    out = json.loads(target.read_text()) if target.exists() else {}
    for key in keys:
        prefix, start, end = PERIODS[key]
        derive.TEST_START, derive.TEST_END = window(start, end)
        with open(ROOT / "v4" / f"{prefix}_panel.pkl", "rb") as handle:
            panel = pickle.load(handle)
        age, facts = derive.ages(panel)
        block = {"ages": facts, "equal_price": derive.equal_price_check(panel), "labels": derive.label_facts(panel), "runs": derive.run_facts(panel), "means": {}, "age_curve": {}}
        if key == "year1":
            block["blind_pair"], block["event"] = blind_pair(panel), event(panel)
        if key == "b":
            block["blind_pairs"] = blind_pairs(panel, start, end)
        del panel
        for name in SETS:
            with open(ROOT / "v4" / f"{prefix}_{name}.pkl", "rb") as handle:
                days = pickle.load(handle)
            block["means"][name] = derive.known_means(days)
            block["age_curve"][name] = derive.age_curve(days, age)
            if name == "pair60":
                block["robustness"] = derive.robustness(days)
                block["concentration"] = concentration(days)
        out[key] = block
    target.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
