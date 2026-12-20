import os
import pickle, sys, json
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.join(os.environ.get("PROJECT_ROOT", ".."), "experiments/v4"))
import data

def silent_mask(panel):
    spread = np.nanmax(panel.prices, axis=1).astype(float) - np.nanmin(panel.prices, axis=1)
    flat = spread < 0.005
    label_times = pd.DatetimeIndex(panel.labels["time"].unique())
    covered = set(label_times.floor("h").asi8)
    hour = panel.times.floor("h").asi8
    has_hour = np.array([h in covered for h in hour])
    exact = panel.times.isin(label_times)
    return flat & ~has_hour & ~exact & panel.known, flat, ~has_hour & ~exact

if __name__ == "__main__":
    for name, start, end in (("confirm", "2024-09-01", "2025-08-31"), ("ext_b", "2025-12-05", "2026-08-27")):
        panel = pickle.load(open(os.path.join(os.environ.get("PROJECT_ROOT", ".."), f"experiments/v4/{name}_panel.pkl"), "rb"))
        silent, flat, nofile = silent_mask(panel)
        day = panel.local_day
        inside = (day >= start) & (day <= end)
        print(name, "runs in period", int(inside.sum()), "flat", int((flat & inside).sum()), "no file", int((nofile & inside).sum()),
              "silent (zero-imputed)", int((silent & inside).sum()), "left out (known False)", int((~panel.known & inside).sum()),
              "posted==scheduled among silent", bool((panel.posted[silent] == data.scheduled_post(panel.times[silent])).all()))
