import json
import zipfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RAW = HERE.parent / "v4" / "archive_raw"


def main():
    parts = []
    for path in sorted(RAW.glob("shadow_*.zip")):
        with zipfile.ZipFile(path) as bundle:
            for name in bundle.namelist():
                with bundle.open(name) as handle:
                    frame = pd.read_csv(handle, usecols=["SCEDTimeStamp", "ConstraintName", "ContingencyName", "ShadowPrice", "FromStation", "ToStation"], keep_default_na=False)
                parts.append(frame[pd.to_numeric(frame["ShadowPrice"]) > 0])
    rows = pd.concat(parts, ignore_index=True)
    day = pd.to_datetime(rows["SCEDTimeStamp"], format="%m/%d/%Y %H:%M:%S")
    rows = rows[(day >= "2024-09-01") & (day < "2025-09-01")]
    rows = rows.assign(pair=rows["ConstraintName"] + "|" + rows["ContingencyName"])
    seen = {}
    for pair, a, b, count in rows.groupby(["pair", "FromStation", "ToStation"]).size().reset_index().itertuples(index=False):
        seen.setdefault(pair, {})[(a, b)] = int(count)
    both = {p: min(v[k], v[k[::-1]]) for p, v in seen.items() for k in v if k[0] < k[1] and k[::-1] in v}
    out = {"positive_rows": int(len(rows)), "pairs_both_directions": len(both), "minority_rows": int(sum(both.values()))}
    (HERE / "directions.json").write_text(json.dumps(out, indent=1))
    print(out)


if __name__ == "__main__":
    main()
