import json
import os
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

TZ = "US/Central"
DEV_DIR = Path(os.environ.get("ERCOT_DEV_DATA", "ercot_data"))
DEV_MONTHS = {"2024-01": ("2024-01-01", "2024-02-01"), "2024-04": ("2024-04-01", "2024-05-01"),
              "2024-06": ("2024-06-01", "2024-07-01"), "2024-08": ("2024-08-01", "2024-09-01")}


@dataclass
class Panel:
    times: pd.DatetimeIndex
    prices: np.ndarray
    nodes: np.ndarray
    labels: pd.DataFrame
    posted: pd.DatetimeIndex
    known: np.ndarray

    def __post_init__(self):
        self.times = self.times.as_unit("ns")
        self.posted = self.posted.as_unit("ns")
        self.labels = self.labels.assign(time=pd.DatetimeIndex(self.labels["time"]).as_unit("ns"))
        assert str(self.times.tz) == "UTC" and str(self.posted.tz) == "UTC"
        assert len(self.times) == len(self.posted) == len(self.known) == len(self.prices)

    @property
    def local_day(self):
        return self.times.tz_convert(TZ).strftime("%Y-%m-%d").to_numpy()


def scheduled_post(times):
    local = times.tz_convert(TZ)
    utc_hour = local.tz_convert("UTC").floor("h")
    return utc_hour + pd.Timedelta(minutes=65)


def finish_labels(frame):
    frame = frame.copy()
    frame["pair"] = frame["element"].astype(str) + "|" + frame["contingency"].astype(str)
    return frame[["time", "element", "contingency", "pair", "price", "cap"]].reset_index(drop=True)


def load_dev(tag):
    start, end = DEV_MONTHS[tag]
    lmp = pd.read_parquet(DEV_DIR / f"lmps_{start}_{end}.parquet", columns=["SCED Timestamp", "Location", "LMP"])
    wide = lmp.pivot_table(index="SCED Timestamp", columns="Location", values="LMP", aggfunc="mean", observed=True).sort_index()
    times = wide.index.tz_convert("UTC")
    raw = pd.read_parquet(DEV_DIR / f"shadow_prices_{start}_{end}.parquet")
    labels = pd.DataFrame({"time": raw["SCED Timestamp"].dt.tz_convert("UTC"), "element": raw["Constraint Name"].astype(str),
                           "contingency": raw["Contingency Name"].astype(str), "price": raw["Shadow Price"].fillna(0.0).astype(float),
                           "cap": raw["Max Shadow Price"].astype(float)})
    labels = finish_labels(labels[labels["time"].isin(times)])
    return Panel(times, wide.to_numpy(float), wide.columns.to_numpy(str), labels, scheduled_post(times), np.ones(len(times), bool))


def local_times(stamps, repeated):
    naive = pd.to_datetime(pd.Series(stamps), format="%m/%d/%Y %H:%M:%S")
    second = pd.Series(repeated).astype(str).str.upper().str.startswith("Y").to_numpy()
    return pd.DatetimeIndex(naive).tz_localize(TZ, ambiguous=~second, nonexistent="raise").tz_convert("UTC")


def parse_lmp(content):
    frame = pd.read_csv(content)
    time = local_times(frame["SCEDTimestamp"].iloc[:1], frame["RepeatedHourFlag"].iloc[:1])[0]
    return time, frame["SettlementPoint"].to_numpy(str), frame["LMP"].to_numpy(float)


def parse_shadow(content):
    frame = pd.read_csv(content)
    return pd.DataFrame({"time": local_times(frame["SCEDTimeStamp"], frame["RepeatedHourFlag"]), "element": frame["ConstraintName"].astype(str),
                         "contingency": frame["ContingencyName"].astype(str), "price": frame["ShadowPrice"].fillna(0.0).astype(float),
                         "cap": frame["MaxShadowPrice"].astype(float)})


def post_times(values):
    naive = pd.to_datetime(pd.Series(values)).dt.tz_localize(None)
    out = []
    for stamp in naive:
        out.append(pd.Timestamp(stamp).tz_localize(TZ, ambiguous=False, nonexistent="shift_forward").tz_convert("UTC"))
    return pd.DatetimeIndex(out)


def load_archive(folder):
    folder = Path(folder)
    rows, layouts = {}, {}
    for bundle in sorted(folder.glob("lmp_*.zip")):
        with zipfile.ZipFile(bundle) as z:
            for name in z.namelist():
                with z.open(name) as handle:
                    time, nodes, values = parse_lmp(handle)
                rows[time] = (layouts.setdefault(tuple(nodes), len(layouts)), values.astype(np.float32))
    times = pd.DatetimeIndex(sorted(rows))
    nodes = np.array(sorted({n for layout in layouts for n in layout}))
    position = {n: i for i, n in enumerate(nodes)}
    columns = {k: np.array([position[n] for n in layout]) for layout, k in layouts.items()}
    prices = np.full((len(times), len(nodes)), np.nan, dtype=np.float32)
    for i, time in enumerate(times):
        layout, values = rows.pop(time)
        prices[i, columns[layout]] = values
    parts, covered = [], []
    for bundle in sorted(folder.glob("shadow_*.zip")):
        posted = {d["friendlyName"]: d["postDatetime"] for d in json.loads(bundle.with_suffix(".json").read_text())}
        ordered = sorted(posted.values())
        with zipfile.ZipFile(bundle) as z:
            for name in z.namelist():
                with z.open(name) as handle:
                    part = parse_shadow(handle)
                if part.empty:
                    continue
                stamp = name.split(".")[3] + name.split(".")[4]
                part["posted"] = post_times([pd.to_datetime(stamp[:14], format="%Y%m%d%H%M%S")])[0]
                parts.append(part)
                covered.append((part["time"].min().floor("h"), part["posted"].iloc[0]))
        assert ordered
    labels = pd.concat(parts, ignore_index=True)
    first_post = labels.groupby("time")["posted"].min()
    labels = labels.sort_values("posted").drop_duplicates(["time", "element", "contingency"], keep="first")
    hours = pd.DataFrame(covered, columns=["hour", "posted"]).groupby("hour")["posted"].min()
    hour = times.floor("h")
    posted = pd.Series(hours.reindex(hour).to_numpy(), index=times)
    exact = first_post.reindex(times)
    posted = exact.where(exact.notna(), posted.reindex(times))
    posted = pd.Series(pd.DatetimeIndex(posted), index=times)
    flat = np.nanmax(prices, axis=1) - np.nanmin(prices, axis=1) < 0.005
    silent = posted.isna().to_numpy() & flat
    posted = posted.where(~silent, pd.Series(scheduled_post(times), index=times))
    known = posted.notna().to_numpy()
    posted = posted.where(known, pd.Series(scheduled_post(times), index=times))
    labels = finish_labels(labels[labels["time"].isin(times)])
    return Panel(times, prices, nodes, labels, pd.DatetimeIndex(posted.to_numpy()), known)


def label_matrix(panel, unit):
    key = "pair" if unit == "pair" else "element"
    rows = panel.labels
    names = np.array(sorted(rows.loc[rows["price"] > 0, key].unique()))
    column = {n: i for i, n in enumerate(names)}
    sub = rows[rows[key].isin(column)]
    r = panel.times.get_indexer(sub["time"])
    c = sub[key].map(column).to_numpy()
    theta = np.zeros((len(panel.times), len(names)))
    caps = np.full((len(panel.times), len(names)), np.nan)
    np.maximum.at(theta, (r, c), sub["price"].to_numpy())
    np.fmax.at(caps, (r, c), sub["cap"].to_numpy())
    return names, theta, caps
