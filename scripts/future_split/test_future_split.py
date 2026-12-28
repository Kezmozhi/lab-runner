import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import future_split as F, restart_looks as T

g, cal = np.random.default_rng(1), T.calendar(); S, n = 150, len(cal)


def world(effect):
    d = pd.DataFrame({"stock": np.repeat(["S%03d" % i for i in range(S)], n), "sess": np.tile(np.arange(n), S)}); d["date"] = cal[d["sess"]]; later = np.repeat(np.arange(S) % 5 == 0, n)                     # a fifth of the stocks will split 1 for 20 one day
    quiet = g.random(len(d)); p = 0.05 + 0.15 * quiet + effect * later; hit = g.random(len(d)) < np.clip(p, 0, 1); d["touch30"], d["already"], d["mcap"] = hit.astype(float), 0.0, 2e7
    d["first_touch"] = pd.to_datetime(np.where(hit, d["date"] + pd.Timedelta(days=1, hours=11), pd.NaT)); d["first_10"] = d["first_touch"]
    X = pd.DataFrame(g.random((len(d), len(F.FEAT))), columns=F.FEAT); X["ret1"] = quiet; dollars = np.exp(g.normal(12, 1, len(d))); X["lndv0"], X["lmcap"] = np.log1p(dollars), np.log(2e7); X["turnover"] = dollars / 2e7 / np.where(later, 20, 1); X["stock"], X["date"] = d["stock"], d["date"]
    return d, X


small = dict(learning_rate=0.1, max_iter=60, max_leaf_nodes=15, min_samples_leaf=100)
r = F.counts(*world(0.25), trees=small, seeds=(1,)); assert r["later_split"]["share"] == 0.2 and r["later_split"]["touch_a_day"] > 2 * r["later_split"]["others_a_day"] and r["loss_of_touches_first_20"] > 0.05 and r["answer"].startswith("rounds"), r
r = F.counts(*world(0.0), trees=small, seeds=(1,)); assert abs(r["loss_of_touches_first_20"]) < 0.05 and r["mean"]["right"]["area"] > 0.55, r
print("ok")
