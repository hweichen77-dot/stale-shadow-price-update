import json
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from core import availability
from data import load_archive, scheduled_post

LIVE = Path(__file__).resolve().parent.parent / "ercot_live_raw"


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for kind in ("lmp", "shadow"):
            manifest = []
            with zipfile.ZipFile(tmp / f"{kind}_live.zip", "w") as bundle:
                for source in sorted((LIVE / kind).glob("*.zip")):
                    with zipfile.ZipFile(source) as z:
                        for name in z.namelist():
                            bundle.writestr(name, z.read(name))
                    manifest.append({"docId": 0, "friendlyName": source.stem, "postDatetime": ""})
            (tmp / f"{kind}_live.json").write_text(json.dumps(manifest))
        panel = load_archive(tmp)
    count, last = availability(panel)
    minutes = (panel.posted.asi8 - panel.times.asi8)[panel.known] / 6e10
    assert panel.times.is_monotonic_increasing and panel.times.is_unique
    print("lag percentiles", np.percentile(minutes, [0, 0.1, 1, 50, 99, 99.9, 100]).round(1), "unit", panel.times.unit, panel.posted.unit)
    assert minutes.min() > 5 and np.percentile(minutes, 99) < 70
    late = np.abs(panel.posted.asi8 - scheduled_post(panel.times).asi8)[panel.known] / 6e10
    use = last >= 0
    assert (last[use] < np.arange(len(last))[use]).all()
    print("runs", len(panel.times), "nodes", len(panel.nodes), "labels known", round(panel.known.mean(), 4))
    print("posting lag minutes min/median/max", round(minutes.min(), 1), round(float(np.median(minutes)), 1), round(minutes.max(), 1))
    print("largest gap from the hourly schedule, minutes", round(late.max(), 2))


if __name__ == "__main__":
    main()
