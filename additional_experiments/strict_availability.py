import glob, json, os, pickle, re, sys
import numpy as np
import pandas as pd
V4 = os.path.join(os.environ.get("PROJECT_ROOT", ".."), "experiments/v4")
sys.path.insert(0, V4)
import core, stats

PERIODS = {"Y": "confirm", "A": "ext_a", "B": "ext_b", "C": "ext_c"}
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from strict_rerun import price_docs, timing
docs = price_docs()


def rounded(g):
    return {k: (round(v, 3) if k != "p" else v) for k, v in g.items()}


out = {}
for p, name in PERIODS.items():
    panel = pickle.load(open(f"{V4}/{name}_panel.pkl", "rb"))
    days = pickle.load(open(f"{V4}/{name}_pair60.pkl", "rb"))
    days = days["days"] if isinstance(days, dict) else days
    last = core.prepare(panel)["last"]
    utc, pp, next_run, delay = timing(panel, docs)
    own_late = pp > next_run
    anchor_late = np.zeros(len(pp), bool)
    ok = last >= 0
    anchor_late[ok] = pp[last[ok]] > pp[ok]
    for d in days:
        d["strict_anchor"] = ~anchor_late[d["pos"]]
        d["strict_both"] = ~(anchor_late[d["pos"]] | own_late[d["pos"]])
    count = lambda key: sum(int((d["known"] & ~d[key]).sum()) for d in days)
    out[p] = {"runs_removed_anchor_rule": count("strict_anchor"), "runs_removed_both_rules": count("strict_both"),
              "all": rounded(stats.relative_gain(days, "update", "last")),
              "without_anchor_late": rounded(stats.relative_gain(days, "update", "last", mask="strict_anchor")),
              "without_anchor_or_own_late": rounded(stats.relative_gain(days, "update", "last", mask="strict_both"))}
    print(p, json.dumps(out[p]))
json.dump(out, open("strict_availability.json", "w"), indent=1)
