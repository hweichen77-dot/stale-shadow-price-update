import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
V4 = HERE.parent / "v4"
sys.dont_write_bytecode = True
sys.path.insert(0, str(V4))

import core
import stats
from data import label_matrix

TIMED = ("2024-09-15", "2024-12-01", "2025-02-15", "2025-05-01", "2025-07-15")


def update_day(panel, theta, caps, info, date):
    day = core.day_design(panel, theta, caps, info, np.where(panel.local_day == date)[0], 60)
    rows, pos, ref, last, prices = day.rows, day.pos, info["ref"], info["last"], panel.prices
    t = theta[:, day.chosen]
    truth, folds = t[rows], panel.local_day[rows]
    anchor = (t[last[rows]], t[last[pos]])
    cols = np.array([c for c in day.cols if c != ref])
    relative = lambda now, then: core.changes(prices, ref, cols, now, then) - (prices[now, ref].astype(float) - prices[then, ref].astype(float))[:, None]
    x_rows, x_pos = relative(rows, last[rows]), relative(pos, last[pos])
    start = time.perf_counter()
    model = core.Ridge(x_rows, truth - anchor[0], folds)
    fit_seconds = time.perf_counter() - start
    start = time.perf_counter()
    for i in range(len(pos)):
        model.predict(x_pos[i:i + 1])
    run_ms = 1000 * (time.perf_counter() - start) / len(pos)
    fit_rows, at_pos = core.blend(truth, anchor, model.oof, model.predict(x_pos), day.caps)
    half = core.grouped_quantile(np.abs(truth - fit_rows), fit_rows, at_pos, day.caps)
    lo, hi = np.clip(at_pos - half, 0.0, day.caps), np.clip(at_pos + half, 0.0, day.caps)
    return day, t[pos], anchor[1], at_pos, lo, hi, {"fit_seconds": fit_seconds, "run_ms": run_ms, "rows": len(rows), "features": int(x_rows.shape[1]), "pairs": int(len(day.chosen))}


def main():
    with open(V4 / "confirm_pair60.pkl", "rb") as handle:
        days = pickle.load(handle)
    update, _ = stats.daily_totals(days, "update")
    last, _ = stats.daily_totals(days, "last")
    gain = 1 - update / last
    middle = int(np.argsort(gain)[len(gain) // 2])
    date = days[middle]["date"]
    with open(V4 / "confirm_panel.pkl", "rb") as handle:
        panel = pickle.load(handle)
    names, theta, caps = label_matrix(panel, "pair")
    info = core.prepare(panel)
    day, truth, anchor, estimate, lo, hi, _ = update_day(panel, theta, caps, info, date)
    k = int(truth.sum(axis=0).argmax())
    saved = days[middle]["methods"]["update"]["score"]
    gap = float(np.abs(core.score(lo, hi, truth).mean(axis=1) - saved).max())
    local = panel.times[day.pos].tz_convert("US/Central")
    record = {"date": date, "gain_pct": float(100 * gain[middle]), "pair": str(names[day.chosen[k]]), "cap": float(day.caps[k]), "gap_to_locked": gap,
              "mae_last": float(np.abs(truth[:, k] - anchor[:, k]).mean()), "mae_update": float(np.abs(truth[:, k] - estimate[:, k]).mean()),
              "coverage": float(((truth[:, k] >= lo[:, k] - 1e-9) & (truth[:, k] <= hi[:, k] + 1e-9)).mean()),
              "hours": (local.hour + local.minute / 60 + local.second / 3600).tolist(), "truth": truth[:, k].tolist(), "anchor": anchor[:, k].tolist(),
              "estimate": estimate[:, k].tolist(), "lo": lo[:, k].tolist(), "hi": hi[:, k].tolist()}
    (HERE / "example_day.json").write_text(json.dumps(record))
    print({a: b for a, b in record.items() if not isinstance(b, list)})
    if "--timing" in sys.argv:
        rows = [update_day(panel, theta, caps, info, d)[-1] | {"date": d} for d in TIMED]
        out = {"days": rows, "fit_seconds_mean": float(np.mean([r["fit_seconds"] for r in rows])), "fit_seconds_max": float(max(r["fit_seconds"] for r in rows)),
               "run_ms_mean": float(np.mean([r["run_ms"] for r in rows])), "run_ms_max": float(max(r["run_ms"] for r in rows))}
        (HERE / "timing.json").write_text(json.dumps(out, indent=1))
        print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
