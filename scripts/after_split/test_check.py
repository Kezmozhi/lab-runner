import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_after_split import world, days
import check as C

a, s, eff = world(3.0); r = C.check(a, s, 100)
assert r["old_splits"]["rows_begin"] == "2024-04-01" and r["price_scale"]["like_a_scale_fault"] == 0 and r["share_count"]["outside_half_to_double"] == 0 and r["share_count"]["pairs"] > 60, r
assert r["all"] == r["without"] and sum(r["first_10_of_touches"].values()) == r["price_scale"]["touches"] == r["first_10_of_touches"]["later_that_day"], r
b = a.copy(); e = b["stock"].str[1:].astype(int).map(eff); one = b["date"] == pd.Series([days[int(x)] if x == x else pd.NaT for x in e], index=b.index)       # session 1 left on the old price scale
b.loc[one, "touch30"], b.loc[one, "best_move"], b.loc[one, "first_10"] = 1.0, 19.0, b.loc[one, "date"] + pd.Timedelta("9h30min"); r = C.check(b, s, 100)
assert r["price_scale"]["like_a_scale_fault"] == 1 and r["all"]["times"] > 5 and r["without"]["rows"] == 0 and r["first_10_of_touches"]["9_25_to_9_35"] == r["price_scale"]["touches"], r
b = a.copy(); e = b["stock"].str[1:].astype(int).map(eff); two = b["date"] == pd.Series([days[int(x) + 1] if x == x else pd.NaT for x in e], index=b.index); b.loc[two, "mcap"] *= 20                                       # the old share count on session 2
r = C.check(b, s, 100); assert r["share_count"]["outside_half_to_double"] == 1 and r["share_count"]["above_double"] == r["share_count"]["pairs"], r
print("ok")
