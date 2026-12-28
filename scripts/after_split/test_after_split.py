import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import after_split as T

g, days = np.random.default_rng(3), pd.bdate_range("2024-04-01", "2025-06-30")


def world(lift, few=True):
    S, sp = 400, []; n = len(days); eff = {i: int(g.integers(70, n - 25)) for i in range(0, S, 4)}
    d = pd.DataFrame({"i": np.repeat(np.arange(S), n), "t": np.tile(np.arange(n), S)}); d["stock"] = ["S%03d" % i for i in d["i"]]
    d["date"], d["night"] = days[d["t"]], days[d["t"]] - pd.offsets.BDay(1); e = d["i"].map(eff); k = d["t"] - e + 1; fresh_split = k.between(1, 20)
    base = 0.1; hit = g.random(len(d)) < np.where(fresh_split, base * lift, base)
    after = (d["night"] >= days[e.fillna(0).astype(int)]) & e.notna(); shares = np.where(after, 1e6 if few else 5e6, 2e7 if few else 1e8)      # 20 old for one new
    d["close"] = 1.0; d["mcap"] = shares * d["close"]; d["touch30"], d["touch100"], d["best_move"], d["crosses_a_split"], d["fresh"], d["why"], d["vol20"] = hit.astype(float), 0.0, 0.1, 0.0, True, "ranked", g.random(len(d))
    d["first_10"] = np.where(hit, d["date"] + pd.Timedelta(hours=11), pd.NaT); d["first_10"] = pd.to_datetime(d["first_10"])
    sp = pd.DataFrame([("S%03d" % i, days[x], 20.0) for i, x in eff.items()], columns=["stock", "eff", "ratio"])
    return d.drop(columns=["i", "t"]), sp, eff


a, s, eff = world(3.0); r = T.table(a, s, 200)
assert r["stays"] and 2.4 < r["main"]["times"] < 3.6, r["main"]
assert not T.table(*world(1.0)[:2], 200)["stays"]
few = T.table(*world(3.0, False)[:2], 200); assert few["main"]["rows"] == 0 and not few["stays"] and few["by_shares"]["3M-10M"]["rows"] > 0                       # 5 million left: not the group
cal = pd.DatetimeIndex(np.sort(a["date"].unique())); m = T.mark(a, s, cal); i = min(eff); x = m[m["stock"] == "S%03d" % i].set_index("date"); d1 = days[eff[i]]
assert x.loc[d1, "k"] == 1 and x.loc[days[eff[i] + 19], "k"] == 20 and np.isnan(x.loc[days[eff[i] - 1], "k"])
assert x.loc[d1, "shares"] == 1e6 and x.loc[days[eff[i] + 1], "shares"] == 1e6                                                                             # the night before the split still holds the old count
two = pd.concat([s, pd.DataFrame([("S%03d" % i, days[eff[i] + 1], 20.0)], columns=s.columns)]); assert T.mark(a, two, cal)["k"].equals(m["k"])                       # one split told twice, a day apart
odd = pd.concat([s, pd.DataFrame([("S%03d" % i, days[eff[i] + 1], 15.0)], columns=s.columns)]); y = T.mark(a, odd, cal); y = y[y["stock"] == "S%03d" % i]; assert y["doubtful"].sum() == 20 and y["k"].isna().all()
fwd = s.assign(ratio=0.05); assert T.mark(a, fwd, cal)["k"].isna().all()                                                                                   # a forward split is none
late = a.copy(); late.loc[late["date"] < "2024-07-01", "touch30"] = 1.0; assert T.table(late, s, 50)["main"] == r["main"]                                       # nothing before July is read
print("ok")
