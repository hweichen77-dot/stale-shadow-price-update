import pickle
import sys

import numpy as np

from extra import V4, core, cross_fitted, estimates, label_matrix
from data import Panel

DAYS = ("2024-11-03", "2025-02-19", "2025-03-09", "2025-06-20", "2025-08-12")


def main():
    with open(V4 / "confirm_panel.pkl", "rb") as handle:
        panel = pickle.load(handle)
    names, theta, caps = label_matrix(panel, "pair")
    info = core.prepare(panel)
    local = panel.times.tz_convert("US/Central")
    hours = (local.hour + local.minute / 60).to_numpy()
    power = 0.0
    for date in DAYS:
        pos = np.where(panel.local_day == date)[0]
        day = core.day_design(panel, theta, caps, info, pos)
        _, _, base, _ = estimates(panel, theta, info, day, hours)
        for share in (0.25, 0.6, 0.9):
            cut = pos[int(len(pos) * share)]
            hidden = np.maximum.accumulate(panel.posted.asi8) > panel.times.asi8[cut]
            bad = theta.copy()
            bad[hidden] = bad[hidden] * 3 + 777.0
            prices = panel.prices.copy()
            prices[cut + 1:] = prices[cut + 1:] * -3.0 + 11.0
            other = Panel(panel.times, prices, panel.nodes, panel.labels, panel.posted, panel.known)
            info2 = core.prepare(other)
            day2 = core.day_design(other, bad, caps, info2, pos)
            assert (day2.chosen == day.chosen).all() and (day2.rows == day.rows).all()
            _, _, again, _ = estimates(other, bad, info2, day2, hours)
            upto = pos <= cut
            for name in base:
                if name in ("prevrun", "fast"):
                    continue
                for part in (0, 1):
                    a, b = base[name][part], again[name][part]
                    a, b = (a[upto], b[upto]) if part else (a, b)
                    assert np.abs(a - b).max() < 1e-9, (date, share, name, part)
                power = max(power, float(np.abs(base[name][1][~upto] - again[name][1][~upto]).max()))
    assert power > 1
    print("no estimate or held-out error changed before the cut, later ones moved by up to", round(power, 1))
    rng = np.random.default_rng(0)
    truth, anchor, folds = rng.gamma(1, 20, (70, 3)), rng.gamma(1, 20, (70, 3)), np.repeat(np.arange(7), 10)
    held = rng.normal(0, 5, (len(core.PENALTIES), 70, 3))
    before = cross_fitted(held, truth, anchor, folds, np.full(3, 500.0))
    changed = truth.copy()
    changed[folds == 2] += 300
    after = cross_fitted(held, changed, anchor, folds, np.full(3, 500.0))
    assert np.allclose(before[folds == 2], after[folds == 2])
    print("cross-fitted choices for a day do not use that day's labels")


if __name__ == "__main__":
    main()
