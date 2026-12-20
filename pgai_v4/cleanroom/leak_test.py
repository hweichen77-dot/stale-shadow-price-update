import sys

import numpy as np

from locked_bridge import core, data, panel_for

for date in sys.argv[1:]:
    panel = panel_for(date)
    names, theta, caps = data.label_matrix(panel, "pair")
    info = core.prepare(panel)
    pos = np.where(panel.local_day == date)[0]
    day = core.day_design(panel, theta, caps, info, pos)
    t0, base = core.estimates(panel, theta, info, day, False)
    rng = np.random.default_rng(0)
    worst = {}
    for frac in (0.0, 0.2, 0.5, 0.8):
        cut = pos[int(frac * (len(pos) - 1))]
        hidden = panel.posted.asi8 > panel.times.asi8[cut]
        theta2, caps2 = theta.copy(), caps.copy()
        theta2[hidden] = rng.gamma(1.0, 400.0, theta2[hidden].shape) * (rng.random(theta2[hidden].shape) < 0.5)
        caps2[hidden] = 99999.0
        prices = panel.prices.copy()
        prices[cut + 1:] = rng.normal(0, 500, prices[cut + 1:].shape)
        other = data.Panel(panel.times, prices, panel.nodes, panel.labels, panel.posted, panel.known)
        info2 = core.prepare(other)
        info2["missing"] = info["missing"].copy()
        info2["missing"][cut + 1:] = True
        day2 = core.day_design(other, theta2, caps2, info2, pos)
        assert (day2.chosen == day.chosen).all() and (day2.rows == day.rows).all() and (day2.cols == day.cols).all() and (day2.caps == day.caps).all()
        t2, again = core.estimates(other, theta2, info2, day2, False)
        upto = pos <= cut
        for m in base:
            if m == "bound5":
                continue
            q1 = core.grouped_quantile(np.abs(t0[day.rows] - base[m][0]), base[m][0], base[m][1], day.caps)
            q2 = core.grouped_quantile(np.abs(t2[day.rows] - again[m][0]), again[m][0], again[m][1], day.caps)
            gap = max(np.abs(base[m][1][upto] - again[m][1][upto]).max(), np.abs(q1[upto] - q2[upto]).max())
            worst[m] = max(worst.get(m, 0.0), float(gap))
    print(date, "runs", len(pos), "unknown", int((~panel.known[pos]).sum()), worst, flush=True)
