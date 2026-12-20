import sys

import numpy as np

from core import availability
from data import load_archive, load_dev, scheduled_post

panel, dev = load_archive(sys.argv[1]), load_dev("2024-08")
shared = panel.times.intersection(dev.times)
inside = (panel.times >= shared.min()) & (panel.times <= shared.max())
print("runs archive", inside.sum(), "shared", len(shared), "dev in span", int(((dev.times >= shared.min()) & (dev.times <= shared.max())).sum()))
nodes = np.intersect1d(panel.nodes, dev.nodes)
a = panel.prices[np.ix_(panel.times.get_indexer(shared), [list(panel.nodes).index(n) for n in nodes])]
b = dev.prices[np.ix_(dev.times.get_indexer(shared), [list(dev.nodes).index(n) for n in nodes])]
both = ~np.isnan(a) & ~np.isnan(b)
print("nodes archive", len(panel.nodes), "dev", len(dev.nodes), "shared", len(nodes), "largest price gap", float(np.abs(a - b)[both].max()))
key = ["time", "pair"]
last_label = shared.max() - np.timedelta64(2, "h")
window = lambda f: f[(f["time"] >= shared.min()) & (f["time"] <= last_label) & f["time"].isin(shared)].groupby(key)[["price", "cap"]].max()
x, y = window(panel.labels), window(dev.labels)
joined = x.join(y, how="outer", lsuffix="_a", rsuffix="_d")
print("label rows archive", len(x), "dev", len(y), "unmatched", int(joined.isna().any(axis=1).sum()), "largest label gap", float((joined["price_a"] - joined["price_d"]).abs().max()))
lag = (panel.posted.asi8 - panel.times.asi8)[panel.known] / 6e10
print("known", round(float(panel.known.mean()), 4), "lag min median max", lag.min().round(1), np.median(lag).round(1), lag.max().round(1))
gap = np.abs(panel.posted.asi8 - scheduled_post(panel.times).asi8)[panel.known] / 6e10
print("gap from H+1:05 schedule, minutes, max", gap.max().round(2), "share over 1 min", float((gap > 1).mean()))
count, last = availability(panel)
