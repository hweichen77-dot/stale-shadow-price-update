import pickle
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import clean_v2 as c
from clean_v1 import DAYS, HERE

NAMES = ["last", "update", "unbounded", "raw", "twelve", "stale", "inverse"]


def pooled(results):
    w = np.array([r["n"] for r in results], float)
    return {m: float(sum(r["methods"][m]["score"].sum() for r in results) / w.sum()) for m in NAMES}


def line(tag, s):
    g = lambda b: round(100 * (1 - s["update"] / s[b]), 2)
    return {"choice": tag, **{m: round(v, 3) for m, v in s.items()}, "gain_last": g("last"), "gain_unbounded": g("unbounded"), "gain_twelve": g("twelve"), "gain_stale": g("stale"), "gain_raw": g("raw")}


if __name__ == "__main__":
    locked = {d["date"]: d for d in pickle.load(open("../../experiments/v4/confirm_pair60.pkl", "rb"))}
    sub = [{"n": locked[d]["n"], "methods": locked[d]["methods"]} for d in DAYS]
    table = [line("locked run", pooled(sub)), line("protocol-only reading (clean_v1)", pooled(pickle.load(open(HERE / "clean_v1.pkl", "rb"))))]
    with ProcessPoolExecutor(3) as pool:
        table.append(line("all choices matched", pooled(c.run(c.CHOICES, pool=pool))))
        for x in c.CHOICES:
            table.append(line("without " + x, pooled(c.run([y for y in c.CHOICES if y != x], pool=pool))))
            print(table[-1], flush=True)
    T = pd.DataFrame(table)
    T.to_csv(HERE / "drops.csv", index=False)
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 30)
    print(T.to_string())
