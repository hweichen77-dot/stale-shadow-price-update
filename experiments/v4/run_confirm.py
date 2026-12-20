import argparse
import hashlib
import json
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from core import evaluate
from data import load_archive
from run_dev import summarize
from stats import report

HERE = Path(__file__).resolve().parent
LOCKED = ("data.py", "core.py", "stats.py", "run_confirm.py", "PROTOCOL.md")


def locked_hashes():
    return {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest() for name in LOCKED}


def job(args):
    cache, unit, size, heavy, dates = args
    with open(cache, "rb") as handle:
        panel = pickle.load(handle)
    return evaluate(panel, unit=unit, max_set=size, heavy=heavy, only=set(dates))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", type=Path, default=HERE / "archive_raw")
    ap.add_argument("--start", default="2024-09-01")
    ap.add_argument("--end", default="2025-08-31")
    ap.add_argument("--name", default="confirm")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    lock = json.loads((HERE / "LOCK.json").read_text())
    assert lock["hashes"] == locked_hashes(), "a locked file changed after the lock"
    target = HERE / f"{args.name}_results.json"
    assert not target.exists(), "the confirmation run is made once"
    dates = [d.strftime("%Y-%m-%d") for d in pd.date_range(args.start, args.end)]
    chunks = [dates[i::args.workers] for i in range(args.workers)]
    cache = HERE / f"{args.name}_panel.pkl"
    with open(cache, "wb") as handle:
        pickle.dump(load_archive(args.folder), handle, protocol=5)
    out = {"lock": lock}
    for unit, size, heavy in (("pair", 60, True), ("pair", 20, False), ("element", 60, False), ("element", 20, False)):
        with ProcessPoolExecutor(args.workers) as pool:
            parts = pool.map(job, [(cache, unit, size, heavy, c) for c in chunks])
        days = sorted((d for part in parts for d in part), key=lambda d: d["date"])
        with open(HERE / f"{args.name}_{unit}{size}.pkl", "wb") as handle:
            pickle.dump(days, handle)
        out[f"{unit}{size}"] = {"summary": summarize(days), "tests": report(days), "evaluated_dates": [d["date"] for d in days]}
        print(unit, size, len(days), flush=True)
    target.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
