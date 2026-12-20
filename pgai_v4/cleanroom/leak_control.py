import numpy as np

from locked_bridge import core, data, panel_for

date = "2025-06-20"
panel = panel_for(date)
names, theta, caps = data.label_matrix(panel, "pair")
info = core.prepare(panel)
pos = np.where(panel.local_day == date)[0]
day = core.day_design(panel, theta, caps, info, pos)
_, base = core.estimates(panel, theta, info, day, False)
cut = pos[len(pos) // 2]
hidden = panel.posted.asi8 > panel.times.asi8[cut]
theta2 = theta.copy()
theta2[hidden] += 777.0
_, again = core.estimates(panel, theta2, info, day, False)
after = pos > cut
print({m: (float(np.abs(base[m][1][~after] - again[m][1][~after]).max()), float(np.abs(base[m][1][after] - again[m][1][after]).max())) for m in base if m != "bound5"})
print("bound5 uses unposted labels by design", float(np.abs(base["bound5"][1] - again["bound5"][1]).max()))
