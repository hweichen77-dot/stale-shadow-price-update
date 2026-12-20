import io
import re
import zipfile

import numpy as np
import pandas as pd

from clean_v1 import CACHE, MISSING, ZONE, to_utc

frames = [pd.read_pickle(p) for p in sorted(CACHE.glob("shadow_*-??.pkl"))]
S = pd.concat(frames, ignore_index=True)
S["local"] = pd.to_datetime(S.SCEDTimeStamp, format="%m/%d/%Y %H:%M:%S")
S["pair"] = S.ConstraintName + "|" + S.ContingencyName
T = S[(S.local >= "2024-09-01") & (S.local < "2025-09-01")].copy()
print("test-year rows", len(T), "binding", int((T.ShadowPrice > 0).sum()), "nan shadow", int(T.ShadowPrice.isna().sum()), "nan cap", int(T.MaxShadowPrice.isna().sum()), "negative", int((T.ShadowPrice < 0).sum()))
print("dups (time,flag,constraint,contingency) all files", int(T.duplicated(["SCEDTimeStamp", "RepeatedHourFlag", "ConstraintName", "ContingencyName"]).sum()))
print("dups (time,flag,constraint) = same constraint several contingencies", int(T.duplicated(["SCEDTimeStamp", "RepeatedHourFlag", "ConstraintName"]).sum()))
print("separator collisions of name|contingency", int((T.groupby("pair")[["ConstraintName", "ContingencyName"]].nunique().max(axis=1) > 1).sum()))
g = T.groupby("ConstraintName")
st = g.apply(lambda f: f[["FromStation", "ToStation", "FromStationkV", "ToStationkV"]].drop_duplicates().shape[0], include_groups=False)
multi = st[st > 1]
print("constraint names", len(st), "with more than one station/kV tuple", len(multi), "rows", int(T.ConstraintName.isin(multi.index).sum()), "binding rows", int((T.ConstraintName.isin(multi.index) & (T.ShadowPrice > 0)).sum()))
gp = T.groupby("pair")
sp = gp.apply(lambda f: f[["FromStation", "ToStation", "FromStationkV", "ToStationkV"]].drop_duplicates().shape[0], include_groups=False)
print("pairs", len(sp), "pairs with more than one station/kV tuple", int((sp > 1).sum()), sp[sp > 1].head(10).to_dict())
for name in list(multi.index[:8]):
    f = T[T.ConstraintName == name]
    print("   ", name, f.groupby(["FromStation", "ToStation", "FromStationkV", "ToStationkV"]).agg(rows=("pair", "size"), first=("local", "min"), last=("local", "max")).reset_index().values.tolist())
mx = gp.MaxShadowPrice.nunique()
print("pairs with more than one MaxShadowPrice", int((mx > 1).sum()), "of", len(mx), "values", T.MaxShadowPrice.value_counts().to_dict())
print("rows shadow > max", int((T.ShadowPrice > T.MaxShadowPrice + 1e-9).sum()), "shadow == max", int((np.abs(T.ShadowPrice - T.MaxShadowPrice) < 1e-6).sum()), "rows with violated>0", int((T.ViolatedMW > 0).sum()))
print(T[T.ShadowPrice > T.MaxShadowPrice + 1e-9].groupby("pair").agg(n=("pair", "size"), top=("ShadowPrice", "max"), cap=("MaxShadowPrice", "max")).sort_values("n", ascending=False).head(8).to_string())
num = [x for x in T.ConstraintName.unique() if re.fullmatch(r"[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?", x) or x.lower() in {"nan", "na", "null", "none", "inf", "n/a", ""}]
cnum = [x for x in T.ContingencyName.unique() if re.fullmatch(r"[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?", x) or x.lower() in {"nan", "na", "null", "none", "inf", "n/a", ""}]
print("names that default read_csv could mangle: constraint", num[:20], "contingency", cnum[:20])
bad = 0
for n in num:
    bad += int((T.ConstraintName == n).sum())
print("rows", bad)
files = T.groupby("file").agg(n=("pair", "size"), allnum=("ConstraintName", lambda s: all(x in set(num) for x in s)))
print("files where every constraint name is numeric-like", int(files.allnum.sum()), "of", len(files))
print("whitespace in names", int((T.ConstraintName != T.ConstraintName.str.strip()).sum()), int((T.ContingencyName != T.ContingencyName.str.strip()).sum()))
post = pd.to_datetime(S.post, format="%Y%m%d%H%M%S")
head = S.drop_duplicates("file").copy()
head["posted"] = pd.to_datetime(head.post, format="%Y%m%d%H%M%S")
head["hour"] = head.local.dt.floor("h")
print("hours covered by several files", int(head.duplicated(["hour", "RepeatedHourFlag"]).sum()))
d = head[(head.local >= "2024-09-01") & (head.local < "2025-09-01")]
lag = (d.posted - d.hour).dt.total_seconds() / 60
print("post lag minutes from hour start: min", lag.min(), "median", lag.median(), "share >65.5", float((lag > 65.5).mean()), "n >66", int((lag > 66).sum()))
