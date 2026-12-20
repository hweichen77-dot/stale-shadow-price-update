import json
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from core import evaluate
from data import DEV_MONTHS, load_dev

HERE = Path(__file__).resolve().parent
JOBS = [(m, unit, size, heavy) for m in DEV_MONTHS for unit, size, heavy in (("pair", 60, True), ("pair", 20, False), ("element", 60, False), ("element", 20, False))]


def summarize(days):
    out = {"days": len(days), "runs": int(sum(d["n"] for d in days)), "mean_set": float(np.mean([d["size"] for d in days])),
           "mean_nodes": float(np.mean([d["nodes"] for d in days])), "binding_share": float(np.concatenate([d["binding"] for d in days]).mean()),
           "mass_share": float(sum(d["mass"].sum() for d in days) / sum(d["mass_all"].sum() for d in days)),
           "above_cap": sum(d["above_cap"] for d in days), "missing_cells": sum(d["missing_cells"] for d in days), "methods": {}}
    spread = np.concatenate([d["spread"] for d in days])
    mass = np.concatenate([d["mass_all"] for d in days])
    flat = spread < 0.005
    out["flat_share"], out["binding_when_flat"] = float(flat.mean()), float((mass[flat] > 0).mean())
    out["quiet_when_spread"] = float((mass[~flat] == 0).mean())
    binding = np.concatenate([d["binding"] for d in days])
    for name in days[0]["methods"]:
        get = lambda key: np.concatenate([d["methods"][name][key] for d in days])
        out["methods"][name] = {"score_all": float(get("score").mean()), "score_binding": float(get("score")[binding].mean()), "mae_all": float(get("mae").mean()),
                                "nmae": float(get("abs").sum() / sum(d["mass"].sum() for d in days)), "cover": float(get("cover").mean()),
                                "cover_binding_runs": float(get("cover")[binding].mean()),
                                "cover_positive": float(get("cover_binding").sum() / get("n_positive").sum()), "cover_active": float(get("cover_active").sum() / max(1, get("n_active").sum())), "width": float(get("width").mean())}
    return out


def job(args):
    month, unit, size, heavy = args
    start = time.time()
    days = evaluate(load_dev(month), unit=unit, max_set=size, heavy=heavy, eval_from=9)
    with open(HERE / f"dev_{month}_{unit}{size}.pkl", "wb") as handle:
        pickle.dump(days, handle)
    return f"{month}|{unit}|{size}", summarize(days) | {"seconds": time.time() - start}


def main():
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 5) as pool:
        results = {}
        for key, value in pool.map(job, JOBS):
            results[key] = value
            print(key, round(value["seconds"]), flush=True)
    (HERE / "dev_results.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
