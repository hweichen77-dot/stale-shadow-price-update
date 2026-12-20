import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import clean_v2 as c
from clean_v1 import DAYS, HERE, PENALTIES, quantile, summarize

ON = frozenset(c.CHOICES)


def coverage_by_group(fit_est, y_fit, test_est, y_test, cap, on, bounded=True):
    lo_f, hi_f = c.intervals(fit_est, y_fit, fit_est, cap, bounded, on)
    lo_t, hi_t = c.intervals(fit_est, y_fit, test_est, cap, bounded, on)
    out = {}
    for tag, est, y, lo, hi in (("fit", fit_est, y_fit, lo_f, hi_f), ("test", test_est, y_test, lo_t, hi_t)):
        g = c.group_of(est, on)
        inside = (y >= lo - 1e-9) & (y <= hi + 1e-9)
        for k in range(3):
            out[f"{tag}{k}_in"], out[f"{tag}{k}_n"] = int(inside[g == k].sum()), int((g == k).sum())
    return out


def source_counts(fit_est, test_est, on):
    g_fit, g_test = c.group_of(fit_est, on), c.group_of(test_est, on)
    out = {}
    for k in range(3):
        own_ok = (g_fit == k).sum(0) >= 50
        cells = g_test == k
        pool_ok = (g_fit == k).sum() >= 50
        out[f"own{k}"] = int(cells[:, own_ok].sum())
        out[f"pool{k}"] = int(cells[:, ~own_ok].sum()) if pool_ok else 0
        out[f"cap{k}"] = 0 if pool_ok else int(cells[:, ~own_ok].sum())
    return out


def select(held, b_fit, y_fit, cap, rows):
    target = y_fit - b_fit
    best = ((held[:, rows] - target[rows]) ** 2).sum(1).argmin(0)
    cols = np.arange(y_fit.shape[1])
    move = held[best, :, cols].T
    grid = [(0.0, 0.0)] + [(w, f) for w in c.WEIGHTS if w > 0 for f in c.FLOORS]
    cand = [b_fit if w == 0 else c.shape(b_fit, move, w, f, cap, True) for w, f in grid]
    pick = np.array([np.abs(y_fit[rows] - e[rows]).mean(0) for e in cand]).argmin(0)
    return np.array(cand)[pick, :, cols].T


def purged_held(day):
    X = day.features["update"]
    fit = day.fit_rows
    F = X[fit]
    base = day.y[day.anchor.clip(0)]
    target = (day.y - base)[fit]
    anchor_fold = day.local_of_anchor[fit]
    held = np.zeros((len(PENALTIES), len(fit), len(day.pairs)))
    dropped = 0
    for d in np.unique(day.fold):
        out = day.fold == d
        keep = ~out & (anchor_fold != d)
        dropped += int((~out).sum() - keep.sum())
        train, at = F[keep], F[out]
        at = np.clip(at, train.min(0), train.max(0))
        m, s = c.scale(train)
        held[:, out] = c.ridge_paths((train - m) / s, target[keep], (at - m) / s)
    return held, dropped


def unbounded_variant(day, est_fit, est_test, bins, cut, cap_half):
    on = set(ON)
    if bins == "abs":
        on.discard("signed_bins")
    if not cap_half:
        on.discard("half_width_capped")
    lo, hi = c.intervals(est_fit, day.y[day.fit_rows], est_test, day.cap, False, on)
    if cut:
        lo, hi = np.clip(lo, 0, day.cap), np.clip(hi, 0, day.cap)
    return summarize(day.y[day.test_rows], est_test, lo, hi)["score"].mean()


def one(date):
    day = c.Day(date, ON)
    fit, test = day.fit_rows, day.test_rows
    y_fit, y_test = day.y[fit], day.y[test]
    base = day.y[day.anchor.clip(0)]
    out = {"date": date, "runs": len(test), "size": len(day.pairs), "nodes": len(day.nodes), "cols_update": day.features["update"].shape[1], "cols_raw": day.features["raw"].shape[1], "cols_inverse": day.features["inverse"].shape[1]}
    results = {m: c.run_ridge(day, m, ON) for m in ("update", "unbounded", "raw", "stale")}
    notes = dict(c.NOTES)
    out["scores"] = {m: float(r["score"].mean()) for m, r in results.items()}
    lo, hi = c.intervals(base[fit], y_fit, base[test], day.cap, True, ON)
    out["scores"]["last"] = float(summarize(y_test, base[test], lo, hi)["score"].mean())
    for m in ("update", "raw", "unbounded"):
        n = notes[m]
        out[f"{m}_lambda_low"], out[f"{m}_lambda_high"], out[f"{m}_w0"] = int((n["lambda"] == PENALTIES[0]).sum()), int((n["lambda"] == PENALTIES[-1]).sum()), int((n["w"] == 0).sum())
        out[f"{m}_pairs"] = len(n["w"])
    out["update_w1"] = int((notes["update"]["w"] == 1).sum())
    out["update_floor_pos"] = int(((notes["update"]["floor"] > 0) & (notes["update"]["w"] > 0)).sum())
    out["cov_update"] = coverage_by_group(notes["update"]["fit"], y_fit, results["update"]["est"], y_test, day.cap, ON)
    out["cov_last"] = coverage_by_group(base[fit], y_fit, base[test], y_test, day.cap, ON)
    out["src_update"] = source_counts(notes["update"]["fit"], results["update"]["est"], ON)
    out["src_last"] = source_counts(base[fit], base[test], ON)
    u_fit, u_test = notes["unbounded"]["fit"], results["unbounded"]["est"]
    out["unb_negative_below_-1"] = int((u_test < -1).sum())
    out["unb_negative_below_-50"] = int((u_test < -50).sum())
    out["unb_above_cap"] = int((u_test > day.cap).sum())
    out["unb_cells"] = int(u_test.size)
    out["unb_locked"] = unbounded_variant(day, u_fit, u_test, "signed", False, True)
    out["unb_absbins"] = unbounded_variant(day, u_fit, u_test, "abs", False, True)
    out["unb_absbins_nocaphalf"] = unbounded_variant(day, u_fit, u_test, "abs", False, False)
    out["unb_signed_cut"] = unbounded_variant(day, u_fit, u_test, "signed", True, True)
    out["unb_abs_cut"] = unbounded_variant(day, u_fit, u_test, "abs", True, True)
    on_floor = set(ON) - {"unbounded_no_floor", "signed_bins"}
    rf = c.run_ridge(day, "unbounded", on_floor)
    out["unb_abs_floor"] = float(rf["score"].mean())
    nf = c.NOTES["unbounded"]
    out["unb_abs_floor_cut"] = unbounded_variant(day, nf["fit"], rf["est"], "abs", True, True)
    clip_fit, clip_test = np.clip(u_fit, 0, day.cap), np.clip(u_test, 0, day.cap)
    lo, hi = c.intervals(clip_fit, y_fit, clip_test, day.cap, True, ON)
    out["unb_clipped_no_floor"] = float(summarize(y_test, clip_test, lo, hi)["score"].mean())
    held = notes["update"]["held"]
    b_fit = base[fit]
    cf = np.zeros_like(y_fit)
    for d in np.unique(day.fold):
        rows = day.fold != d
        cf[~rows] = select(held, b_fit, y_fit, day.cap, rows)[~rows]
    lo, hi = c.intervals(cf, y_fit, results["update"]["est"], day.cap, True, ON)
    s = summarize(y_test, results["update"]["est"], lo, hi)
    out["scores"]["update_crossfit_calibration"] = float(s["score"].mean())
    act = results["update"]["est"] > 1
    ins = (y_test >= lo - 1e-9) & (y_test <= hi + 1e-9)
    out["cf_active_in"], out["cf_active_n"] = int(ins[act].sum()), int(act.sum())
    out["cf_pos_in"], out["cf_pos_n"] = int(ins[y_test > 0].sum()), int((y_test > 0).sum())
    lo0, hi0 = results["update"]["lo"], results["update"]["hi"]
    ins0 = (y_test >= lo0 - 1e-9) & (y_test <= hi0 + 1e-9)
    out["locked_active_in"] = int(ins0[act].sum())
    out["locked_pos_in"] = int(ins0[y_test > 0].sum())
    out["oof_mae_locked"], out["oof_mae_cf"], out["test_mae"] = float(np.abs(notes["update"]["fit"] - y_fit).mean()), float(np.abs(cf - y_fit).mean()), float(np.abs(results["update"]["est"] - y_test).mean())
    out["oof_mae_last"], out["test_mae_last"] = float(np.abs(b_fit - y_fit).mean()), float(np.abs(base[test] - y_test).mean())
    day.local_of_anchor = day.local_day[day.anchor.clip(0)]
    ph, dropped = purged_held(day)
    out["purged_rows"] = dropped
    target = y_fit - b_fit
    pe = select(ph, b_fit, y_fit, day.cap, np.ones(len(fit), bool))
    out["purged_oof_mae"] = float(np.abs(pe - y_fit).mean())
    lo, hi = c.intervals(pe, y_fit, results["update"]["est"], day.cap, True, ON)
    out["scores"]["update_purged_calibration"] = float(summarize(y_test, results["update"]["est"], lo, hi)["score"].mean())
    raw_no_ref = np.delete(day.features["raw"], np.flatnonzero(day.nodes == day.ref_col), axis=1)
    day.features["raw"], keep = raw_no_ref, day.features["raw"]
    out["scores"]["raw_without_reference_column"] = float(c.run_ridge(day, "raw", ON)["score"].mean())
    day.features["update"] = np.column_stack([day.features["update"], keep[:, np.flatnonzero(day.nodes == day.ref_col)]])
    out["scores"]["update_plus_reference_column"] = float(c.run_ridge(day, "update", ON)["score"].mean())
    other = c.Day(date, ON - {"stale_anchor_to_anchor"})
    out["scores"]["stale_to_posting_time"] = float(c.run_ridge(other, "stale", ON - {"stale_anchor_to_anchor"})["score"].mean())
    missing_now = np.isnan(day.raw_prices[np.ix_(test, day.nodes)]).sum()
    missing_anchor = np.isnan(day.raw_prices[np.ix_(day.anchor[test], day.nodes)]).sum()
    missing_fit_anchor = np.isnan(day.raw_prices[np.ix_(day.anchor[fit], day.nodes)]).sum()
    out["ref_readded"] = int(day.ref_readded)
    out["missing_now"], out["missing_anchor"], out["missing_fit_anchor"] = int(missing_now), int(missing_anchor), int(missing_fit_anchor)
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        year = len(sys.argv) > 1
        days = [str(d.date()) for d in pd.date_range("2024-09-01", "2025-08-31")] if year else DAYS
        res = list(pool.map(one, days))
    pickle.dump(res, open(HERE / ("diag_year.pkl" if year else "diag.pkl"), "wb"))
    s = pd.DataFrame([r["scores"] for r in res])
    w = np.array([r["runs"] for r in res])
    pooled = (s.T * w).T.sum() / w.sum()
    print("run-weighted mean score over the evaluated days")
    print(pooled.round(3).to_string())
    last = pooled["last"]
    print("gain of update vs last", 100 * (1 - pooled["update"] / last))
    f = pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, dict)} for r in res])
    unb = {k: float((f[k] * w).sum() / w.sum()) for k in f.columns if k.startswith("unb_") and f[k].dtype == float}
    print("unbounded variants (mean score), update", round(pooled["update"], 3))
    for k, v in unb.items():
        print("  ", k, round(v, 3), "gain of update over it %", round(100 * (1 - pooled["update"] / v), 2))
    print({k: int(f[k].sum()) for k in ["unb_negative_below_-1", "unb_negative_below_-50", "unb_above_cap", "unb_cells"]})
    for m in ("update", "raw", "unbounded"):
        print(m, "pairs", int(f[f"{m}_pairs"].sum()), "lambda at lowest", int(f[f"{m}_lambda_low"].sum()), "at highest", int(f[f"{m}_lambda_high"].sum()), "w=0", int(f[f"{m}_w0"].sum()))
    print("update w=1", int(f.update_w1.sum()), "floor>0", int(f.update_floor_pos.sum()))
    for key in ("cov_update", "cov_last"):
        t = pd.DataFrame([r[key] for r in res]).sum()
        print(key, {f"{tag}{k}": (round(t[f"{tag}{k}_in"] / t[f"{tag}{k}_n"], 4), int(t[f"{tag}{k}_n"])) for tag in ("fit", "test") for k in range(3)})
    for key in ("src_update", "src_last"):
        print(key, pd.DataFrame([r[key] for r in res]).sum().to_dict())
    print("active coverage locked", f.locked_active_in.sum() / f.cf_active_n.sum(), "with cross-fitted selection", f.cf_active_in.sum() / f.cf_active_n.sum(), "binding locked", f.locked_pos_in.sum() / f.cf_pos_n.sum(), "cross-fitted", f.cf_pos_in.sum() / f.cf_pos_n.sum())
    print("held-out mae selected", f.oof_mae_locked.mean(), "cross-fitted", f.oof_mae_cf.mean(), "purged", f.purged_oof_mae.mean(), "test", f.test_mae.mean(), "| last in window", f.oof_mae_last.mean(), "last test", f.test_mae_last.mean())
    print("columns update/raw/inverse", sorted(set(zip(f.cols_raw - f.cols_update, f.cols_inverse - f.cols_update))), "purged training rows per day", f.purged_rows.mean())
    print("days where the reference was a duplicate and added back", int(f.ref_readded.sum()))
    print("missing price cells: test now", int(f.missing_now.sum()), "test anchor", int(f.missing_anchor.sum()), "fit anchor", int(f.missing_fit_anchor.sum()))
