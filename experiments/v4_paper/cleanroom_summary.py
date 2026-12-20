import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOM = HERE.parent.parent / "pgai_v4" / "cleanroom"


def main():
    first = pd.read_csv(ROOM / "clean_v1_compare.csv")
    pooled = lambda column: first.assign(w=first[column] * first["runs"]).groupby("method")["w"].sum() / first.groupby("method")["runs"].sum()
    mine, locked = pooled("score"), pooled("score_locked")
    year = pd.read_csv(ROOM / "match_year.csv")
    worst = max(float(year[f"{m}_rel"].abs().max()) for m in ("last", "update", "unbounded", "raw", "twelve", "stale", "inverse"))
    assert (year["runs"] == year["runs_locked"]).all() and (year["size"] == year["size_locked"]).all() and (year["nodes"] == year["nodes_locked"]).all() and len(year) == 365
    drops = pd.read_csv(ROOM / "drops.csv", index_col="choice")
    gain = lambda row, base: float(100 * (1 - row["update"] / row[base]))
    out = {"days_text_only": int(first["date"].nunique()), "gain_text_only": float(100 * (1 - mine["update"] / mine["last"])), "gain_locked_same_days": float(100 * (1 - locked["update"] / locked["last"])),
           "raw_text_only": float(100 * (1 - mine["update"] / mine["raw"])), "raw_locked_same_days": float(100 * (1 - locked["update"] / locked["raw"])),
           "no_clip_gain": gain(drops.loc["without fold_clip"], "last"), "raw_without_fold_standardizing": gain(drops.loc["without fold_standardize"], "raw"), "choices": int(drops.index.str.startswith("without ").sum()), "days_matched": int(len(year)), "worst_relative_gap": worst}
    assert worst < 1e-9
    (HERE / "cleanroom_summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
