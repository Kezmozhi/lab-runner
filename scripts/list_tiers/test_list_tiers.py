import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import list_tiers as T

g, rows = np.random.default_rng(1), []
for d in pd.bdate_range("2024-06-27", periods=30):
    for i in range(300):
        p = i / 300; hit = g.random() < 0.02 + 0.4 * (p > .93); rows.append(dict(stock=i, date=d, own="above" if i % 2 else "below", fresh=i % 10 != 0, touch30=float(hit), any30=float(hit), first_10=d + pd.Timedelta(hours=8 if i % 4 == 0 else 11) if hit else pd.NaT, V1=p, V4=g.random(), mcap=5e7 if i % 3 else 9e7))
s = pd.DataFrame(rows); r = T.table(s.drop(columns="mcap"), s[["stock", "date", "mcap"]], 565)
a, b = r["V1"], r["V4"]
x = s[(s.date >= "2024-07-01") & s.fresh]; assert a["days"] == 28 and abs(a["all_fresh"]["touch30"] - x.touch30.mean()) < 1e-12
assert a["tiers"]["1-20"]["names"] == 560 and a["tiers"]["51-100"]["names"] == 1400 and a["tiers"]["1-20"]["stays"] and not a["tiers"]["51-100"]["stays"] and not b["tiers"]["1-20"]["stays"]
top = x.sort_values(["date", "V1"], ascending=[True, False]).groupby("date").head(18); assert a["tiers"]["1-20"]["touch30"] > .3 and top.touch30.mean() > .3
assert 0 < a["tiers"]["1-20"]["named_before_10"] < a["tiers"]["1-20"]["touch30"]
print("ok")
