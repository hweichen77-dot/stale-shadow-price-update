import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RAW = HERE.parent / "v4" / "archive_raw"


def lmp_delays():
    seconds, skipped = [], 0
    for path in sorted(RAW.glob("lmp_*.json")):
        for doc in json.loads(path.read_text()):
            match = re.search(r"_(\d{8})_(\d{6})", doc["friendlyName"])
            assert match, doc
            run = pd.to_datetime(match.group(1) + match.group(2), format="%Y%m%d%H%M%S")
            if not (pd.Timestamp("2024-09-01") <= run < pd.Timestamp("2025-09-01")):
                continue
            if run.strftime("%Y%m%d") == "20241103" and run.hour in (1, 2):
                skipped += 1
                continue
            seconds.append((pd.Timestamp(doc["postDatetime"]) - run).total_seconds())
    return np.array(seconds), skipped


def shadow_minutes():
    minute, hours = [], 0
    for path in sorted(RAW.glob("shadow_*.json")):
        for doc in json.loads(path.read_text()):
            stamp = pd.Timestamp(doc["postDatetime"])
            if pd.Timestamp("2024-09-01") <= stamp < pd.Timestamp("2025-09-01"):
                minute.append(stamp.minute + stamp.second / 60)
    return np.array(minute)


def main():
    lmp, skipped = lmp_delays()
    shadow = shadow_minutes()
    out = {"lmp_files": int(len(lmp)), "lmp_skipped_repeated_hour": skipped, "lmp_seconds_median": float(np.median(lmp)), "lmp_seconds_p90": float(np.percentile(lmp, 90)),
           "lmp_seconds_p99": float(np.percentile(lmp, 99)), "lmp_seconds_max": float(lmp.max()), "lmp_seconds_min": float(lmp.min()), "lmp_later_than_60s": int((lmp > 60).sum()), "lmp_share_within_60s": float((lmp <= 60).mean()),
           "shadow_files": int(len(shadow)), "shadow_share_posted_between_0500_and_0600": float(((shadow >= 5) & (shadow < 6)).mean()), "shadow_minute_median": float(np.median(shadow)),
           "shadow_minute_min": float(shadow.min()), "shadow_minute_max": float(shadow.max()), "shadow_outside": int(((shadow < 5) | (shadow >= 6)).sum())}
    (HERE / "posting.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
