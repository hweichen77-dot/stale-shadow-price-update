import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
V4 = HERE.parent / "v4"
sys.dont_write_bytecode = True
sys.path.insert(0, str(V4))

import stats

SECONDARY = ("noprice", "inverse_fair", "shiftmap", "limits_neither", "raw")
MIN_PAIR_RUNS = 500


def totals(days, method, key):
    return np.array([d["methods"][method][key] for d in days], dtype=float)


def draws(n):
    return stats.block_indices(n, np.random.default_rng(stats.SEED))


def ratio(top, bottom, index):
    value = top.sum() / bottom.sum() if bottom.sum() else np.nan
    with np.errstate(invalid="ignore", divide="ignore"):
        sample = top[index].sum(axis=1) / bottom[index].sum(axis=1)
    return {"value": float(value), "lo": float(np.nanpercentile(sample, 2.5)), "hi": float(np.nanpercentile(sample, 97.5)), "top": float(top.sum()), "bottom": float(bottom.sum())}


def f1(counts, index):
    score = lambda c: 2 * c[..., 0] / (2 * c[..., 0] + c[..., 1] + c[..., 2])
    sample = score(counts[index].sum(axis=1))
    return {"value": float(score(counts.sum(axis=0))), "lo": float(np.percentile(sample, 2.5)), "hi": float(np.percentile(sample, 97.5))}


def coverage(counts, index):
    n, inside, below, above = counts.T
    return {"n": int(n.sum()), "cover": ratio(inside, n, index), "below": ratio(below, n, index), "above": ratio(above, n, index)}


def method_block(days, name, index, cells):
    block = {"groups": [coverage(np.array([d["methods"][name]["groups"][g] for d in days], dtype=float), index) for g in range(3)]}
    for key in ("active", "positive", "common"):
        block[key] = coverage(totals(days, name, key), index)
        block[key]["share_of_cells"] = block[key]["n"] / cells
    calls, starts, releases, top = (totals(days, name, k) for k in ("binding", "starts", "releases", "top"))
    block["precision"], block["recall"] = ratio(calls[:, 0], calls[:, 0] + calls[:, 1], index), ratio(calls[:, 0], calls[:, 0] + calls[:, 2], index)
    block["f1"] = f1(calls, index)
    block["starts_found"], block["start_calls_true"] = ratio(starts[:, 1], starts[:, 0], index), ratio(starts[:, 1], starts[:, 1] + starts[:, 2], index)
    block["releases_found"], block["top1"] = ratio(releases[:, 1], releases[:, 0], index), ratio(top[:, 1], top[:, 0], index)
    known = np.concatenate([d["known"] for d in days])
    for key in ("score", "mae", "width"):
        block[key] = float(np.concatenate([d["methods"][name][key] for d in days])[known].mean())
    return block


def market(days):
    out = {}
    for name in ("last", "update", "shiftmap"):
        inside = np.array([(d["methods"][name]["mae"] * d["size"])[d["known"]].sum() for d in days])
        out[name] = inside + np.array([d["outside_abs"][d["known"]].sum() for d in days])
    index = draws(len(days))
    result = {name: 100 * (1 - out[name].sum() / out["last"].sum()) for name in ("update", "shiftmap")}
    sample = 1 - out["update"][index].sum(axis=1) / out["last"][index].sum(axis=1)
    mass = sum(d["mass_all"][d["known"]].sum() for d in days)
    inside = sum(d["mass"][d["known"]].sum() for d in days)
    posted = sum(d["outside_posted_mass"][d["known"]].sum() for d in days)
    return {"update_gain_pct": result["update"], "lo_pct": float(100 * np.percentile(sample, 2.5)), "hi_pct": float(100 * np.percentile(sample, 97.5)), "shiftmap_gain_pct": result["shiftmap"],
            "mass_share": inside / mass, "outside_posted_share": posted / mass}


def by_pair(days):
    table = {}
    for d in days:
        n = int(d["known"].sum())
        for j, k in enumerate(d["chosen"]):
            row = table.setdefault(int(k), np.zeros(3))
            row += (d["methods"]["last"]["pair_score"][j], d["methods"]["update"]["pair_score"][j], n)
    rows = np.array(list(table.values()))
    use = rows[(rows[:, 2] >= MIN_PAIR_RUNS) & (rows[:, 0] > 0)]
    gains = 1 - use[:, 1] / use[:, 0]
    order = np.argsort(-(rows[:, 0] - rows[:, 1]))
    rest = rows[order[10:]]
    return {"pairs": len(rows), "pairs_used": len(use), "median_gain_pct": float(100 * np.median(gains)), "share_improved": float((gains > 0).mean()),
            "pooled_pct": float(100 * (1 - rows[:, 1].sum() / rows[:, 0].sum())), "without_ten_pct": float(100 * (1 - rest[:, 1].sum() / rest[:, 0].sum()))}


def physics(days):
    p = [d["physics"] for d in days]
    add = lambda key: np.array([x[key] for x in p], dtype=float)
    out = {"runs": int(add("runs").sum()), "seen_share": float(add("seen").sum() / add("runs").sum()), "crowded_share": float(add("crowded").sum() / add("runs").sum())}
    for key in ("level_all", "level_seen", "change_all", "change_seen"):
        miss, total = add(key).T
        use = total > 0
        daily = 1 - miss[use] / total[use]
        out[key] = {"pooled": float(1 - miss.sum() / total.sum()), "median_day": float(np.median(daily)), "q25": float(np.percentile(daily, 25)), "days": int(use.sum())}
    for key in ("rank_nodes", "rank_twelve", "contrast_nodes", "contrast_twelve"):
        out[key] = float(np.nanmedian(add(key)))
    return out


def summarize(days):
    index = draws(len(days))
    cells = sum(d["size"] * int(d["known"].sum()) for d in days)
    out = {"days": len(days), "first": days[0]["date"], "last": days[-1]["date"], "runs": int(sum(d["n"] for d in days)), "runs_known": int(sum(d["known"].sum() for d in days)), "cells": cells,
           "mean_set": float(np.mean([d["size"] for d in days])), "methods": {name: method_block(days, name, index, cells) for name in days[0]["methods"]}}
    gain = {name: stats.relative_gain(days, name, "last") for name in days[0]["methods"] if name != "last"}
    mae = {name: stats.relative_gain(days, name, "last", key="mae") for name in days[0]["methods"] if name != "last"}
    out["gain_vs_last"], out["mae_gain_vs_last"] = gain, mae
    out["secondary"] = {name: stats.relative_gain(days, "update", name) for name in SECONDARY}
    for value, adjusted in zip(out["secondary"].values(), stats.holm([v["p"] for v in out["secondary"].values()])):
        value["p_holm"] = adjusted
    pairs = {"update_vs_limits_cut": ("update", "limits_cut"), "update_vs_limits_project": ("update", "limits_project"), "cut_vs_neither": ("limits_cut", "limits_neither"), "project_vs_neither": ("limits_project", "limits_neither"),
             "fast_vs_prevrun": ("fast", "prevrun"), "crossfit_vs_update": ("crossfit", "update"), "update_vs_inverse": ("update", "inverse"), "update_vs_prevrun": ("update", "prevrun"), "update_vs_unbounded": ("update", "unbounded")}
    out["contrasts"] = {name: {"score": stats.relative_gain(days, a, b), "mae": stats.relative_gain(days, a, b, key="mae")} for name, (a, b) in pairs.items()}
    out["neither_mae"] = stats.relative_gain(days, "update", "limits_neither", key="mae")
    daily = {name: stats.daily_totals(days, name)[0] for name in ("last", "update", "prevrun", "fast")}
    out["share_of_prevrun"] = ratio(daily["last"] - daily["update"], daily["last"] - daily["prevrun"], index)
    out["share_of_fast"] = ratio(daily["last"] - daily["update"], daily["last"] - daily["fast"], index)
    out["days_better"] = int((daily["update"] < daily["last"]).sum())
    calls = {name: totals(days, name, "binding") for name in ("last", "update")}
    score = lambda c: 2 * c[..., 0] / (2 * c[..., 0] + c[..., 1] + c[..., 2])
    gap = score(calls["update"][index].sum(axis=1)) - score(calls["last"][index].sum(axis=1))
    out["f1_update_minus_last"] = {"lo": float(np.percentile(gap, 2.5)), "hi": float(np.percentile(gap, 97.5))}
    out["market"], out["by_pair"], out["physics"] = market(days), by_pair(days), physics(days)
    out["monthly"] = stats.monthly(days, "update", "last")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    args = ap.parse_args()
    with open(HERE / f"{args.name}.pkl", "rb") as handle:
        data = pickle.load(handle)
    out = summarize(data["days"])
    out["worst_gap_to_locked"] = data["worst_gap_to_locked"]
    (HERE / f"{args.name}_report.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({"secondary": out["secondary"], "gain": {k: round(v["gain_pct"], 2) for k, v in out["gain_vs_last"].items()}}, indent=1))


if __name__ == "__main__":
    main()
