import io
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("../../experiments/v4/archive_raw")
OUT = Path("../../pgai_v4/cleanroom/cache")
MISSING = np.iinfo(np.int32).min


def post_time(name):
    part = name.split("/")[-1].split(".")
    return part[3], part[4]


def parse_lmp(path):
    archive = zipfile.ZipFile(path)
    stamps, flags, posts, names, series, notes = [], [], [], [], [], []
    order, index = [], {}
    for name in archive.namelist():
        frame = pd.read_csv(io.BytesIO(archive.read(name)), dtype={"SettlementPoint": str, "RepeatedHourFlag": str}, keep_default_na=False, na_values={"LMP": ["", "NaN"]})
        keys = frame[["SCEDTimestamp", "RepeatedHourFlag"]].drop_duplicates()
        if len(keys) != 1:
            notes.append((name, "stamps", len(keys)))
        dup = int(frame.SettlementPoint.duplicated().sum())
        if dup:
            notes.append((name, "dup_points", dup))
        if frame.LMP.isna().any():
            notes.append((name, "nan_lmp", int(frame.LMP.isna().sum())))
        for point in frame.SettlementPoint:
            if point not in index:
                index[point] = len(order)
                order.append(point)
        cents = np.where(frame.LMP.isna(), MISSING, np.rint(frame.LMP.fillna(0).to_numpy() * 100)).astype(np.int64)
        off = np.abs(frame.LMP.fillna(0).to_numpy() * 100 - np.rint(frame.LMP.fillna(0).to_numpy() * 100)).max()
        if off > 1e-6:
            notes.append((name, "subcent", float(off)))
        stamps.append(keys.SCEDTimestamp.iloc[0])
        flags.append(keys.RepeatedHourFlag.iloc[0])
        posts.append("".join(post_time(name)))
        names.append(name)
        series.append((frame.SettlementPoint.map(index).to_numpy(), cents.astype(np.int32)))
    matrix = np.full((len(series), len(order)), MISSING, dtype=np.int32)
    for row, (cols, vals) in enumerate(series):
        matrix[row, cols[::-1]] = vals[::-1]
    out = OUT / (path.stem + ".npz")
    np.savez_compressed(out, stamps=np.array(stamps), flags=np.array(flags), posts=np.array(posts), names=np.array(names), points=np.array(order), cents=matrix)
    return path.name, len(stamps), len(order), notes[:5], len(notes)


def parse_shadow(path):
    archive = zipfile.ZipFile(path)
    frames, files = [], []
    for k, name in enumerate(archive.namelist()):
        frame = pd.read_csv(io.BytesIO(archive.read(name)), dtype={c: str for c in ["SCEDTimeStamp", "RepeatedHourFlag", "ConstraintID", "ConstraintName", "ContingencyName", "FromStation", "ToStation", "CCTStatus"]}, keep_default_na=False, na_values={c: ["", "NaN"] for c in ["ShadowPrice", "MaxShadowPrice", "Limit", "Value", "ViolatedMW", "FromStationkV", "ToStationkV"]})
        day, clock = post_time(name)
        frame["post"] = day + clock
        frame["file"] = name
        frame["row"] = np.arange(len(frame))
        files.append((name, day + clock, len(frame)))
        frames.append(frame)
    pd.concat(frames, ignore_index=True).to_pickle(OUT / (path.stem + ".pkl"))
    pd.DataFrame(files, columns=["file", "post", "rows"]).to_pickle(OUT / (path.stem + "_files.pkl"))
    return path.name, len(files), sum(f[2] for f in files)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(3) as pool:
        for r in pool.map(parse_shadow, sorted(RAW.glob("shadow_*.zip"))):
            print(r, flush=True)
        for r in pool.map(parse_lmp, sorted(RAW.glob("lmp_*.zip"))):
            print(r, flush=True)
