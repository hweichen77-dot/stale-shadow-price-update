import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "3")
sys.dont_write_bytecode = True
sys.path.insert(0, "../../experiments/v4")

import numpy as np
import pandas as pd

import core
import data
from clean_v1 import ZONE, load_labels, load_prices


def panel_for(date, back=9):
    date = pd.Timestamp(date)
    start = max(date - pd.Timedelta(days=back), pd.Timestamp("2024-08-22"))
    stop = date + pd.Timedelta(days=1)
    table, utc = load_prices(start, stop)
    table = table[sorted(table.columns)]
    times = pd.DatetimeIndex(utc).tz_localize("UTC")
    rows, _ = load_labels(start, stop)
    stamp = pd.DatetimeIndex(pd.to_datetime(rows.post, format="%Y%m%d%H%M%S")).tz_localize(ZONE, ambiguous=np.zeros(len(rows), bool)).tz_convert("UTC")
    labels = pd.DataFrame({"time": pd.DatetimeIndex(rows.utc).tz_localize("UTC"), "element": rows.ConstraintName.to_numpy(), "contingency": rows.ContingencyName.to_numpy(), "price": rows.ShadowPrice.to_numpy(float), "cap": rows.MaxShadowPrice.to_numpy(float)})
    hours = pd.Series(stamp, index=pd.DatetimeIndex(rows.hour).tz_localize("UTC")).groupby(level=0).min()
    posted = pd.Series(hours.reindex(times.floor("h")).to_numpy(), index=times)
    prices = table.to_numpy().astype(np.float32)
    flat = np.nanmax(prices, 1) - np.nanmin(prices, 1) < 0.005
    silent = posted.isna().to_numpy() & flat
    sched = pd.Series(data.scheduled_post(times), index=times)
    posted = posted.where(~silent, sched)
    known = posted.notna().to_numpy()
    posted = posted.where(known, sched)
    labels = data.finish_labels(labels[labels["time"].isin(times)])
    return data.Panel(times, prices, table.columns.to_numpy(str), labels, pd.DatetimeIndex(posted.to_numpy()).tz_localize("UTC") if pd.DatetimeIndex(posted.to_numpy()).tz is None else pd.DatetimeIndex(posted.to_numpy()), known)


def day_for(date):
    panel = panel_for(date)
    names, theta, caps = data.label_matrix(panel, "pair")
    info = core.prepare(panel)
    pos = np.where(panel.local_day == str(date)[:10])[0]
    day = core.day_design(panel, theta, caps, info, pos)
    return panel, names, theta, caps, info, day
