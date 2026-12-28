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
    d["close"] = 1.0; d["mcap"] = shares * d["close"]; d["touch30"], d["touch100"], d["best_move"], d["crosses_a_split"], d["sessions_not_covered"], d["fresh"], d["why"], d["vol20"] = hit.astype(float), 0.0, 0.1, 0.0, 0.0, True, "ranked", g.random(len(d))
    d["first_10"] = np.where(hit, d["date"] + pd.Timedelta(hours=11), pd.NaT); d["first_10"] = pd.to_datetime(d["first_10"])
    sp = pd.DataFrame([("S%03d" % i, days[x], 20.0) for i, x in eff.items()], columns=["stock", "eff", "ratio"])
    return d.drop(columns=["i", "t"]), sp, eff


a, s, eff = world(3.0); r = T.table(a, s, 200)
assert r["stays"] and 2.4 < r["main"]["times"] < 3.6, r["main"]                                                                                     # a stock 21 sessions and more after its split is one of the few shares without a split
assert not T.table(*world(1.0)[:2], 200)["stays"]
few = T.table(*world(3.0, False)[:2], 200); assert few["main"]["rows"] == 0 and not few["stays"] and few["by_shares"]["3M-10M"]["rows"] > 0                       # 5 million left: not the group
cal = pd.DatetimeIndex(np.sort(a["date"].unique())); m = T.mark(a, s, cal); i = min(eff); x = m[m["stock"] == "S%03d" % i].set_index("date"); d1 = days[eff[i]]
assert x.loc[d1, "k"] == 1 and x.loc[days[eff[i] + 19], "k"] == 20 and np.isnan(x.loc[days[eff[i] - 1], "k"])
assert x.loc[d1, "shares"] == 1e6 and x.loc[days[eff[i] + 1], "shares"] == 1e6                                                                             # the night before the split still holds the old count
two = pd.concat([s, pd.DataFrame([("S%03d" % i, days[eff[i] + 1], 20.0)], columns=s.columns)]); assert T.mark(a, two, cal)["k"].equals(m["k"])                       # one split told twice, a day apart
odd = pd.concat([s, pd.DataFrame([("S%03d" % i, days[eff[i] + 1], 15.0)], columns=s.columns)]); y = T.mark(a, odd, cal); y = y[y["stock"] == "S%03d" % i]; assert y["doubtful"].sum() == 20 and y["k"].isna().all()
fwd = s.assign(ratio=0.05); assert T.mark(a, fwd, cal)["k"].isna().all()                                                                                   # a forward split is none
late = a.copy(); late.loc[late["date"] < "2024-07-01", "touch30"] = 1.0; assert T.table(late, s, 50)["main"] == r["main"]                                       # nothing before July is read
import json, tempfile
with tempfile.TemporaryDirectory() as f:                                                                                                                     # the whole program on files as the archive writes them: split_ratio = new shares for one old
    x = lambda p: os.path.join(f, os.path.basename(p)); a.drop(columns="vol20").to_parquet(x("day_all_rows.parquet")); a[["stock", "date", "vol20"]].to_parquet(x("day_scores.parquet"))
    a[["stock", "date"]].assign(sid=a["stock"]).rename(columns={"stock": "stock_id"}).to_parquet(x("universe_daily.parquet")); s.rename(columns={"stock": "sid"}).assign(split_ratio=1 / s["ratio"]).drop(columns="ratio").to_parquet(x("splits.parquet"))
    T.main(x, x("r.json")); z = json.load(open(x("r.json"))); assert z["rules"]["1"] and z["main"]["rows"] == r["main"]["rows"]
gone = a.copy(); one = T.mark(a, s, cal)["k"].to_numpy() == 1; gone.loc[one, "vol20"] = np.nan; gone.loc[one, "why"] = "fresh_split"
y = T.table(gone, s, 50); assert y["by_session"]["1"]["rows"] >= 0.95 * r["by_session"]["1"]["rows"] and y["counts"]["group"]["fresh_split"] > 0                  # the split day keeps its place
hole = a.copy(); hole["sessions_not_covered"] = (g.random(len(a)) < 0.5) * 1.0; hole.loc[(hole["sessions_not_covered"] > 0) & (hole["touch30"] == 0), "touch30"] = np.nan
assert abs(T.table(hole, s, 50)["main"]["touch30"] - r["main"]["touch30"]) < 0.04                                                                        # a touch on half-covered days does not lift the rate


def with_few(lift_split, lift_few):
    a, s, eff = world(1.0); i = a["stock"].str[1:].astype(int); few = (i % 4 == 1).to_numpy(); a.loc[few, "mcap"] = 2e6                                       # a quarter of the stocks has 2 million shares and never splits
    k = T.mark(a, s, cal)["k"].between(1, 20).to_numpy(); a.loc[~few & ~k, "mcap"] = 2.5e6; a["close"] = np.where(~few & ~k, 0.1, 1.0)                                # all in one band of market value
    a.loc[k, "mcap"] = 2e6; p = np.where(k, 0.1 * lift_split, np.where(few, 0.1 * lift_few, 0.1)); hit = g.random(len(a)) < p
    a["touch30"] = hit.astype(float); a["first_10"] = pd.to_datetime(np.where(hit, a["date"] + pd.Timedelta(hours=11), pd.NaT)); return T.table(a, s, 300)


x = with_few(3.0, 1.0); assert x["stays"] and x["against_few_without_a_split"]["times"] > 2.4, x["rules"]
x = with_few(3.0, 3.0); assert not x["stays"] and x["rules"]["1"] and not x["rules"]["4"] and x["few_shares_as_a_level_without_a_split"]["1M-3M"]["times"] > 1.5                    # few shares alone explain it: the split adds nothing
print("ok")
