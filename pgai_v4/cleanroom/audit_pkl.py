import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

V4 = Path("../../experiments/v4")
D = pickle.load(open(V4 / "confirm_pair60.pkl", "rb"))
print("days", len(D), "runs", sum(d["n"] for d in D), "known false", sum(int((~d["known"]).sum()) for d in D), [d["date"] for d in D if (~d["known"]).any()])


def gain(a, b, days=D, weight="run"):
    num = den = 0.0
    for d in days:
        k = d["known"]
        w = d["size"] if weight == "pair" else 1.0
        num += w * d["methods"][a]["score"][k].sum()
        den += w * d["methods"][b]["score"][k].sum()
    return 100 * (1 - num / den)


for a, b in (("update", "last"), ("update", "unbounded"), ("update", "twelve"), ("update", "stale"), ("update", "raw")):
    print(a, b, "run weighted", round(gain(a, b), 4), "pair weighted", round(gain(a, b, weight="pair"), 4))
sizes = np.array([d["size"] for d in D])
print("set size: days at 60", int((sizes == 60).sum()), "below 20", int((sizes < 20).sum()), "min", sizes.min())
dst = {str(x.date()) for x in pd.date_range("2024-11-03", "2024-11-10")} | {str(x.date()) for x in pd.date_range("2025-03-09", "2025-03-16")} | {str(x.date()) for x in pd.date_range("2025-02-06", "2025-02-13")}
keep = [d for d in D if d["date"] not in dst]
print("primary gain without DST weeks and Feb 6-13", round(gain("update", "last", keep), 4), "days", len(keep))
run_gain = np.array([1 - d["methods"]["update"]["score"].sum() / max(d["methods"]["last"]["score"].sum(), 1e-9) for d in D])
print("days where update beats last", int((run_gain > 0).sum()))
for m in ("last", "update", "unbounded", "raw", "twelve", "stale", "inverse"):
    cov = np.concatenate([d["methods"][m]["cover"] for d in D]).mean()
    pos = sum(d["methods"][m]["cover_binding"].sum() for d in D) / sum(d["methods"][m]["n_positive"].sum() for d in D)
    act = sum(d["methods"][m]["cover_active"].sum() for d in D) / max(1, sum(d["methods"][m]["n_active"].sum() for d in D))
    print(m, "cover all", round(cov, 4), "binding labels", round(pos, 4), "estimate > 1", round(act, 4))
pos = sum(d["methods"]["update"]["n_positive"].sum() for d in D)
cells = sum(d["n"] * d["size"] for d in D)
print("cells", cells, "binding cells", int(pos), "share", round(pos / cells, 4), "active cells", int(sum(d["methods"]["update"]["n_active"].sum() for d in D)))
print("mass share", sum(d["mass"].sum() for d in D) / sum(d["mass_all"].sum() for d in D), "missing cells", sum(d["missing_cells"] for d in D), "above cap", sum(d["above_cap"] for d in D))
tot = {m: np.array([d["methods"][m]["score"][d["known"]].sum() for d in D]) for m in ("update", "last", "unbounded", "raw")}
rng = np.random.default_rng(4242)
idx = ((rng.integers(0, 365, size=(20000, 53))[:, :, None] + np.arange(7)) % 365).reshape(20000, -1)[:, :365]
draws = 1 - tot["update"][idx].sum(1) / tot["last"][idx].sum(1)
print("primary rebuilt", 100 * (1 - tot["update"].sum() / tot["last"].sum()), 100 * np.percentile(draws, [2.5, 97.5]))
for block in (14, 28):
    k = int(np.ceil(365 / block))
    idx = ((np.random.default_rng(4242).integers(0, 365, size=(20000, k))[:, :, None] + np.arange(block)) % 365).reshape(20000, -1)[:, :365]
    draws = 1 - tot["update"][idx].sum(1) / tot["last"][idx].sum(1)
    print("block", block, 100 * np.percentile(draws, [2.5, 97.5]))
import zipfile
bad = 0
for z in sorted((V4 / "archive_raw").glob("shadow_*.zip")):
    man = sorted(pd.to_datetime(d["postDatetime"]) for d in json.loads(z.with_suffix(".json").read_text()))
    names = sorted(pd.to_datetime("".join(n.split(".")[3:5])[:14], format="%Y%m%d%H%M%S") for n in zipfile.ZipFile(z).namelist())
    gap = [abs((a - b).total_seconds()) for a, b in zip(man, names)]
    if len(man) != len(names) or max(gap) > 1:
        bad += 1
        print("manifest vs file name", z.name, len(man), len(names), max(gap), sum(g > 1 for g in gap))
print("shadow bundles with manifest mismatch", bad)
