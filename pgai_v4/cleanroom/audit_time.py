import pickle

import numpy as np
import pandas as pd

from clean_v1 import CACHE, MISSING, ZONE, to_utc

L = []
for f in sorted(CACHE.glob("lmp_*.npz")):
    z = np.load(f)
    c = z["cents"].astype(np.int64)
    spread = np.where(c == MISSING, -10**12, c).max(1) - np.where(c == MISSING, 10**12, c).min(1)
    L.append(pd.DataFrame({"local": pd.to_datetime(z["stamps"], format="%m/%d/%Y %H:%M:%S"), "flag": z["flags"], "spread": spread, "lmp_post": z["posts"]}))
L = pd.concat(L, ignore_index=True)
L["utc"] = to_utc(L.local, L.flag)
L = L.sort_values("utc").reset_index(drop=True)
S = pd.concat([pd.read_pickle(p) for p in sorted(CACHE.glob("shadow_*-??.pkl"))], ignore_index=True)
head = S.drop_duplicates("file").copy()
head["local"] = pd.to_datetime(head.SCEDTimeStamp, format="%m/%d/%Y %H:%M:%S")
head["hour"] = to_utc(head.local, head.RepeatedHourFlag).floor("h")
naive = pd.to_datetime(head.post, format="%Y%m%d%H%M%S")
late = naive.dt.tz_localize(ZONE, ambiguous=np.zeros(len(head), bool)).dt.tz_convert("UTC").dt.tz_localize(None)
early = naive.dt.tz_localize(ZONE, ambiguous=np.ones(len(head), bool)).dt.tz_convert("UTC").dt.tz_localize(None)
head["true_post"] = np.where(early >= head.hour + pd.Timedelta(hours=1), early, late)
head["locked_post"] = late
print("files where locked posting differs from true posting", int((head.true_post != head.locked_post).sum()), head[head.true_post != head.locked_post][["file", "true_post", "locked_post"]].values.tolist())
print("any locked posting earlier than true", bool((head.locked_post < head.true_post).any()))
hour = L.utc.dt.floor("h")
true = head.set_index("hour").true_post.reindex(hour).to_numpy()
lock = head.set_index("hour").locked_post.reindex(hour).to_numpy()
sched = (hour + pd.Timedelta(minutes=65)).to_numpy()
nofile = np.isnat(true)
equal = (L.spread == 0).to_numpy()
known = ~nofile | equal
true, lock = np.where(nofile, sched, true), np.where(nofile, sched, lock)
t = L.utc.to_numpy()
n = len(t)
here = np.arange(n)


def locked_last(post):
    running = np.maximum.accumulate(post)
    count = np.minimum(np.searchsorted(running, t, side="right"), here)
    latest = np.maximum.accumulate(np.where(known, here, -1))
    return count, np.where(count >= 1, latest[np.maximum(count - 1, 0)], -1)


def strict_last(post):
    out = np.full(n, -1)
    for i in range(n):
        lo = max(0, i - 400)
        k = np.flatnonzero(known[lo:i] & (post[lo:i] <= t[i]))
        if len(k):
            out[i] = lo + k[-1]
    return out


count, last = locked_last(lock)
ideal = strict_last(true)
ok = last >= 0
year = ((L.local >= "2024-09-01") & (L.local < "2025-09-01")).to_numpy()
print("runs in year", int(year.sum()), "unknown", int((year & ~known).sum()), L[year & ~known][["local", "spread"]].values.tolist(), "no-file equal-price runs", int((year & nofile & equal).sum()))
print("LEAK runs whose locked anchor was not truly posted", int((true[last[ok]] > t[ok]).sum()), "anchors later than run", int((last[ok] >= here[ok]).sum()))
diff = year & (last != ideal)
print("runs whose locked anchor is older than the truly last posted label", int((year & (last < ideal)).sum()), "newer", int((year & (last > ideal)).sum()))
print(L[diff].groupby(L.local.dt.date).size().to_dict())
age = (t - t[np.maximum(last, 0)]) / np.timedelta64(1, "m")
print("anchor age minutes quantiles over test runs", np.round(np.quantile(age[year], [0, .05, .25, .5, .75, .95, 1]), 1), "mean", age[year].mean().round(1))
ties = (np.maximum.accumulate(lock)[last[year]] == t[year]).sum()
print("test runs with posting time exactly equal to run time", int(ties))
day = L.local.dt.strftime("%Y-%m-%d").to_numpy()
days = pd.unique(day[year])
out = []
for d in days:
    p = np.flatnonzero(day == d)
    first = p[0]
    lo = int(np.searchsorted(t, t[first] - np.timedelta64(7, "D")))
    rows = np.arange(lo, count[first])
    rows = rows[known[rows] & (last[rows] >= 0)]
    prior = (pd.Timestamp(d) - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
    cal = np.flatnonzero(day == prior)[0]
    folds, sizes = np.unique(day[rows], return_counts=True)
    out.append({"date": d, "runs": len(p), "window_rows": len(rows), "skipped_at_start": max(0, lo - cal), "extra_at_start": max(0, cal - lo), "folds": len(folds), "min_fold": int(sizes.min()), "anchor_before_window": int((last[rows] < lo).sum()), "unknown_in_window": int((~known[np.arange(lo, count[first])]).sum()), "minutes_unposted_at_start": float((t[first] - t[count[first] - 1]) / np.timedelta64(1, "m"))})
W = pd.DataFrame(out)
W.to_csv("audit_windows.csv", index=False)
print(W.describe().T[["mean", "min", "max"]].to_string())
print("days where the 168 h window start drops runs of local day D-7", int((W.skipped_at_start > 0).sum()), "rows", int(W.skipped_at_start.sum()))
print("excluding DST weeks, max dropped", int(W[~W.date.between("2024-11-04", "2024-11-10")].skipped_at_start.max()))
print(W[(W.folds != 7) | (W.skipped_at_start > 3)][["date", "window_rows", "folds", "min_fold", "skipped_at_start", "extra_at_start"]].to_string())
print("DST days", W[W.date.isin(["2024-11-03", "2025-03-09"])].to_string())
lp = pd.to_datetime(L.lmp_post, format="%Y%m%d%H%M%S")
lag = (lp - L.local).dt.total_seconds()
amb = lag.abs() > 3500
print("LMP posted more than 60 s after the run", int((year & (lag > 60) & ~amb).sum()), ">300 s", int((year & (lag > 300) & ~amb).sum()), "max", float(lag[year & ~amb.to_numpy()].max()))
lag_true = lag.clip(lower=0)
gap = np.diff(t) / np.timedelta64(1, "s")
print("SCED spacing s: median", np.median(gap), "share under 200 s", float((gap < 200).mean()), "over 600 s", int((gap > 600).sum()), "max", gap.max())
import collections
fr = L.local.dt.date.value_counts()
print("run counts per local day min/median/max", int(fr.min()), float(fr.median()), int(fr.max()))
bound = np.maximum(here - 1, 0)
b = (t - t[bound]) / np.timedelta64(1, "m")
print("bound5 label age minutes: median", np.median(b[year]), "min", b[year].min(), "max", b[year].max(), "previous run unknown", int((~known[bound[year]]).sum()))
T = S.copy()
T["local"] = pd.to_datetime(T.SCEDTimeStamp, format="%m/%d/%Y %H:%M:%S")
T = T[(T.local >= "2024-09-01") & (T.local < "2025-09-01")]
T["pair"] = T.ConstraintName + "|" + T.ContingencyName
T["dir"] = T.FromStation + ">" + T.ToStation
B = T[T.ShadowPrice > 0]
nd = B.groupby("pair").dir.nunique()
two = nd[nd > 1].index
print("pairs binding in two station orders over the year", len(two), "of", len(nd))
m = B[B.pair.isin(two)].groupby(["pair", "dir"]).size().reset_index(name="n").sort_values("n", ascending=False)
minor = m.groupby("pair").n.apply(lambda s: s.sort_values(ascending=False).iloc[1:].sum())
print("binding rows in the minority order", int(minor.sum()), "of", len(B), "top", minor.sort_values(ascending=False).head(8).to_dict())
w = B[B.pair.isin(two)].copy()
w["day"] = w.local.dt.normalize()
hits = 0
for p, g in w.groupby("pair"):
    for d in pd.date_range("2024-09-01", "2025-08-31"):
        s = g[(g.day >= d - pd.Timedelta(days=7)) & (g.day <= d)]
        if len(s) >= 6 and s.dir.nunique() > 1:
            hits += 1
print("pair-days with both station orders binding in the trailing week or the day", hits)
