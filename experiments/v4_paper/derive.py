import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
V4 = HERE.parent / "v4"
sys.dont_write_bytecode = True
sys.path.insert(0, str(V4))

import stats
from core import availability

SETS = ("pair60", "pair20", "element60", "element20")
TEST_START, TEST_END = pd.Timestamp("2024-09-01", tz="US/Central"), pd.Timestamp("2025-09-01", tz="US/Central")
AGE_EDGES = np.array([0, 20, 30, 40, 50, 60, 70])


def load_days(name):
    with open(V4 / f"confirm_{name}.pkl", "rb") as handle:
        return pickle.load(handle)


def known_means(days):
    known = np.concatenate([d["known"] for d in days])
    out = {"runs_known": int(known.sum()), "runs_all": int(len(known)), "methods": {}}
    for name in days[0]["methods"]:
        get = lambda key: np.concatenate([d["methods"][name][key] for d in days])[known]
        out["methods"][name] = {"score": float(get("score").mean()), "mae": float(get("mae").mean()), "width": float(get("width").mean()),
                                "cover": float(get("cover").mean()),
                                "cover_positive": float(get("cover_binding").sum() / get("n_positive").sum()),
                                "cover_active": float(get("cover_active").sum() / max(1, get("n_active").sum())),
                                "share_active": float(get("n_active").sum() / sum(d["size"] * d["known"].sum() for d in days))}
    last = out["methods"]["last"]
    for row in out["methods"].values():
        row["gain_pct"] = 100 * (1 - row["score"] / last["score"])
        row["mae_gain_pct"] = 100 * (1 - row["mae"] / last["mae"])
    positive = np.concatenate([d["methods"]["last"]["n_positive"] for d in days])[known]
    pairs = sum(d["size"] * d["known"].sum() for d in days)
    out["share_zero_labels"] = float(1 - positive.sum() / pairs)
    out["share_positive_labels"] = float(positive.sum() / pairs)
    out["pair_runs"] = int(pairs)
    out["mean_set"] = float(np.mean([d["size"] for d in days]))
    out["days_at_full_set"] = int(sum(d["size"] == 60 for d in days))
    out["min_set"] = int(min(d["size"] for d in days))
    out["nodes_min"], out["nodes_max"], out["nodes_mean"] = int(min(d["nodes"] for d in days)), int(max(d["nodes"] for d in days)), float(np.mean([d["nodes"] for d in days]))
    binding = np.concatenate([d["binding"] for d in days])[known]
    out["binding_share"] = float(binding.mean())
    out["mass_share"] = float(sum(d["mass"][d["known"]].sum() for d in days) / sum(d["mass_all"][d["known"]].sum() for d in days))
    out["unmonitored_mass_share"] = 1 - out["mass_share"]
    out["missing_cell_share"] = float(sum(d["missing_cells"] for d in days) / sum(d["n"] * d["nodes"] for d in days))
    return out


def gain_with_blocks(days, block, method="update", base="last"):
    saved = stats.BLOCK_DAYS
    stats.BLOCK_DAYS = block
    try:
        return stats.relative_gain(days, method, base)
    finally:
        stats.BLOCK_DAYS = saved


def robustness(days):
    update, _ = stats.daily_totals(days, "update")
    last, _ = stats.daily_totals(days, "last")
    order = np.argsort(-(last - update))
    keep = set(range(len(days))) - set(order[:10].tolist())
    out = {f"block{b}": gain_with_blocks(days, b) for b in (1, 14, 30)}
    out["without_10_best_days"] = stats.relative_gain([days[i] for i in sorted(keep)], "update", "last")
    out["without_august"] = stats.relative_gain([d for d in days if d["date"][:7] != "2025-08"], "update", "last")
    flagged = {f"2024-09-{k:02d}" for k in range(1, 12)} | {"2024-11-01", "2025-03-28", "2025-03-29"}
    out["without_flagged_days"] = stats.relative_gain([d for d in days if d["date"] not in flagged], "update", "last")
    out["flagged_days"] = int(sum(d["date"] in flagged for d in days))
    out["share_days_better"] = float((update < last).mean())
    out["days_better"] = int((update < last).sum())
    quiet = last <= 0
    ratio = np.where(quiet, np.nan, 1 - update / np.where(quiet, 1.0, last))
    worst, loss = int(np.nanargmin(ratio)), update - last
    largest = int(np.argmax(loss))
    out["days_last_scores_zero"] = int(quiet.sum())
    out["worst_day_relative"] = {"date": days[worst]["date"], "gain_pct": float(100 * ratio[worst]), "last": float(last[worst] / len(days[worst]["pos"])), "update": float(update[worst] / len(days[worst]["pos"]))}
    out["worst_day_absolute"] = {"date": days[largest]["date"], "last": float(last[largest] / len(days[largest]["pos"])), "update": float(update[largest] / len(days[largest]["pos"]))}
    out["median_day_gain_pct"] = float(100 * np.nanmedian(ratio))
    inverse, _ = stats.daily_totals(days, "inverse")
    bound5, _ = stats.daily_totals(days, "bound5")
    out["update_vs_inverse_pct"] = float(100 * (1 - update.sum() / inverse.sum()))
    out["share_of_bound5_gain"] = float((last.sum() - update.sum()) / (last.sum() - bound5.sum()))
    months = sorted({d["date"][:7] for d in days})
    out["months_update_beats_bound5"] = [m for m in months if stats.monthly(days, "update", "bound5")[m] > 0]
    out["days_update_beats_bound5"] = int((update < bound5).sum())
    return out


def ages(panel):
    _, last = availability(panel)
    t = panel.times.asi8
    local = panel.times.tz_convert("US/Central")
    test = (local >= TEST_START) & (local < TEST_END)
    age = (t - t[last]) / 6e10
    delay = (panel.posted.asi8 - t) / 6e10
    a, d = age[test], delay[test & panel.known]
    q = lambda x, p: float(np.percentile(x, p))
    out = {"age_min": float(a.min()), "age_p1": q(a, 1), "age_p10": q(a, 10), "age_median": q(a, 50), "age_mean": float(a.mean()), "age_p90": q(a, 90), "age_p99": q(a, 99), "age_max": float(a.max()),
           "share_age_9p5_to_65p5": float(((a >= 9.5) & (a <= 65.5)).mean()), "runs_age_above_65p5": int((a > 65.5).sum()), "runs_age_below_9p5": int((a < 9.5).sum()),
           "delay_median": q(d, 50), "delay_min": float(d.min()), "delay_p99": q(d, 99), "delay_max": float(d.max()),
           "unknown_runs_test": int((~panel.known & test).sum()), "unknown_run_local": [str(x) for x in local[~panel.known & test]]}
    return age, out


def age_curve(days, age):
    pos = np.concatenate([d["pos"] for d in days])
    known = np.concatenate([d["known"] for d in days])
    run_age = age[pos]
    out = []
    for lo, hi in zip(AGE_EDGES[:-1], AGE_EDGES[1:]):
        mask = known & (run_age >= lo) & (run_age < hi)
        row = {"from": int(lo), "to": int(hi), "runs": int(mask.sum())}
        for name in ("last", "update", "bound5", "inverse", "trees", "raw"):
            if name in days[0]["methods"]:
                row[name] = float(np.concatenate([d["methods"][name]["score"] for d in days])[mask].mean())
                row[f"{name}_mae"] = float(np.concatenate([d["methods"][name]["mae"] for d in days])[mask].mean())
        row["gain_pct"] = 100 * (1 - row["update"] / row["last"])
        out.append(row)
    leftover = int((known & (run_age >= AGE_EDGES[-1])).sum())
    return {"bins": out, "runs_older_than_bins": leftover}


def equal_price_check(panel):
    local = panel.times.tz_convert("US/Central")
    test = np.asarray((local >= TEST_START) & (local < TEST_END))
    spread = np.nanmax(panel.prices, axis=1).astype(float) - np.nanmin(panel.prices, axis=1)
    flat = spread < 0.005
    labels = panel.labels
    has_row, has_positive = np.zeros(len(flat), bool), np.zeros(len(flat), bool)
    has_row[panel.times.get_indexer(pd.DatetimeIndex(labels["time"]))] = True
    has_positive[panel.times.get_indexer(pd.DatetimeIndex(labels.loc[labels["price"] > 0, "time"]))] = True
    k = panel.known
    out = {"runs": int(test.sum()), "flat_runs": int((test & flat).sum()), "flat_with_rows": int((test & flat & has_row).sum()),
           "flat_without_rows": int((test & flat & ~has_row).sum()), "flat_with_positive": int((test & flat & has_positive).sum()),
           "spread_runs_known": int((test & ~flat & k).sum()), "spread_known_with_positive": int((test & ~flat & k & has_positive).sum()),
           "spread_unknown": int((test & ~flat & ~k).sum()), "runs_with_positive": int((test & has_positive).sum()),
           "runs_known_without_rows": int((test & k & ~has_row).sum())}
    mass = np.zeros(len(flat))
    np.add.at(mass, panel.times.get_indexer(pd.DatetimeIndex(labels["time"])), labels["price"].to_numpy())
    out["flat_positive_max_total"] = float(mass[test & flat].max())
    out["flat_positive_median_total"] = float(np.median(mass[test & flat & has_positive]))
    out["flat_positive_spread_max"] = float(spread[test & flat & has_positive].max())
    return out


def label_facts(panel):
    labels = panel.labels
    time = pd.DatetimeIndex(labels["time"])
    sub = labels[(time >= TEST_START) & (time < TEST_END)]
    positive = sub[sub["price"] > 0]
    per_element = positive.groupby("element")["contingency"].nunique()
    per_run = positive.groupby("time").size()
    per_pair = positive.groupby("pair")["price"].sum().sort_values(ascending=False)
    caps = sub["cap"].value_counts()
    return {"rows": int(len(sub)), "positive_rows": int(len(positive)), "pairs_positive": int(positive["pair"].nunique()), "elements_positive": int(positive["element"].nunique()),
            "elements_multi_contingency_share": float((per_element > 1).mean()), "max_contingencies": int(per_element.max()),
            "binding_pairs_per_binding_run_mean": float(per_run.mean()), "binding_pairs_per_binding_run_median": float(per_run.median()), "binding_pairs_per_binding_run_max": int(per_run.max()),
            "price_median": float(positive["price"].median()), "price_p99": float(positive["price"].quantile(0.99)), "price_max": float(positive["price"].max()),
            "share_at_cap": float((positive["price"] >= positive["cap"] - 0.01).mean()), "above_cap": int((positive["price"] > positive["cap"] + 0.01).sum()), "negative": int((sub["price"] < 0).sum()),
            "caps": {str(int(k)): int(v) for k, v in caps.items()}, "cap_19751_elements": sorted(sub.loc[sub["cap"] == 19751, "element"].unique().tolist()),
            "cap_19751_mass_share": float(positive.loc[positive["cap"] == 19751, "price"].sum() / positive["price"].sum()),
            "top10_pair_mass_share": float(per_pair.head(10).sum() / per_pair.sum()), "settlement_points": int(len(panel.nodes))}


def run_facts(panel):
    local = panel.times.tz_convert("US/Central")
    test = np.asarray((local >= TEST_START) & (local < TEST_END))
    per_day = pd.Series(local[test].strftime("%Y-%m-%d")).value_counts()
    gaps = np.diff(panel.times.asi8[test]) / 6e10
    return {"runs": int(test.sum()), "days": int(len(per_day)), "per_day_mean": float(per_day.mean()), "per_day_min": int(per_day.min()), "per_day_max": int(per_day.max()),
            "gap_median_minutes": float(np.median(gaps)), "gap_max_minutes": float(gaps.max())}


def check(results, derived):
    locked = results["pair60"]
    days60 = derived["means"]["pair60"]["methods"]
    assert derived["means"]["pair60"]["runs_all"] == 107158 and derived["means"]["pair60"]["runs_known"] == 107157
    for name, row in locked["tests"]["descriptive"]["others"].items():
        assert abs(row["gain_pct"] - days60[name]["gain_pct"]) < 1e-9, name
    assert abs(locked["tests"]["primary"]["gain_pct"] - days60["update"]["gain_pct"]) < 1e-9
    for name in SETS:
        assert results[name]["tests"]["descriptive"]["months_positive"] == 12
        assert abs(results[name]["tests"]["primary"]["gain_pct"] - derived["means"][name]["methods"]["update"]["gain_pct"]) < 1e-9
        assert all(results[name]["tests"]["secondary"][k]["p_holm"] < 0.05 and results[name]["tests"]["secondary"][k]["lo_pct"] > 0 for k in ("update_vs_unbounded", "update_vs_twelve", "update_vs_stale"))
    raw = locked["tests"]["secondary"]["update_vs_raw"]
    assert raw["gain_pct"] < 0 and raw["lo_pct"] < 0 < raw["hi_pct"] and raw["p_holm"] > 0.05
    assert derived["equal_price"]["spread_known_with_positive"] == derived["equal_price"]["spread_runs_known"]
    assert derived["labels"]["negative"] == 0 and derived["labels"]["above_cap"] == 0
    scores = {k: v["score"] for k, v in days60.items()}
    assert min(scores, key=scores.get) == "bound5"
    assert min({k: v for k, v in scores.items() if k != "bound5"}, key=scores.get) == "raw"
    assert days60["update"]["cover_active"] < days60["last"]["cover_active"] < 0.90
    assert days60["last"]["cover_positive"] < days60["update"]["cover_positive"] < 0.90
    assert results["element20"]["tests"]["primary"]["gain_pct"] > results["element20"]["tests"]["descriptive"]["bound5"]["gain_pct"]
    assert derived["robustness"]["pair60"]["months_update_beats_bound5"] == ["2025-08"]


def main():
    results = json.loads((V4 / "confirm_results.json").read_text())
    with open(V4 / "confirm_panel.pkl", "rb") as handle:
        panel = pickle.load(handle)
    age, age_facts = ages(panel)
    derived = {"ages": age_facts, "equal_price": equal_price_check(panel), "labels": label_facts(panel), "runs": run_facts(panel), "means": {}, "robustness": {}, "age_curve": {}}
    del panel
    for name in SETS:
        days = load_days(name)
        derived["means"][name] = known_means(days)
        derived["robustness"][name] = robustness(days)
        derived["age_curve"][name] = age_curve(days, age)
    dev = json.loads((V4 / "dev_results.json").read_text())
    gains = {k.split("|")[0]: 100 * (1 - v["methods"]["update"]["score_all"] / v["methods"]["last"]["score_all"]) for k, v in dev.items() if "|pair|60" in k}
    derived["development"] = {"monthly": gains, "min": min(gains.values()), "max": max(gains.values()), "mean": float(np.mean(list(gains.values())))}
    (HERE / "derived.json").write_text(json.dumps(derived, indent=1))
    check(results, derived)
    print("all assertions pass")


if __name__ == "__main__":
    main()
