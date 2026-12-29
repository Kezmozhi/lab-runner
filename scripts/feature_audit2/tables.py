"""Step 2: every stored column on every row: constant, whole-market, frozen, twins, a jump on the day of a split, drift by quarter. Inputs only."""
import numpy as np, pandas as pd, pyarrow.parquet as pq
from load import read, S1
from card1 import CARD


def everything(box):
    s = read(box, "feature_gate_v1/spine.parquet"); s["row"] = np.arange(len(s)); drop = ["why", "unit", "sess"]; s = s.drop(columns=drop).rename(columns={c: "in_" + c for c in s.columns if c not in ("row", "stock", "date", "close", "mcap", "sid") + tuple(drop)})
    c = pd.concat([pq.read_table(box.get("feature_gate_v1/card/%s.parquet" % q)).to_pandas() for q in CARD]); c = c.rename(columns={x: "card_" + x for x in c if x != "row"}); w = pq.read_table(box.get("feature_wave1_v1/wave1.parquet")).to_pandas().drop(columns=["stock", "date"]); w = w.rename(columns={x: "new_" + x for x in w if x != "row"})
    a = s.merge(c, on="row", how="left").merge(w, on="row", how="left"); return a[a["date"] <= pd.Timestamp("2025-05-30")].sort_values(["stock", "date"]).reset_index(drop=True)


def main(box, say):
    a = everything(box); F = [x for x in a if x.startswith(("in_", "card_", "new_"))]; say("rows", len(a)); say("columns", len(F)); out = {"rows": len(a)}
    X = read(box, S1 + "splits.parquet", when="eff", start="2024-01-02"); X = X[(X["split_ratio"] < 1 / 1.5)]; own = a[["stock", "sid"]].drop_duplicates(); X = X.merge(own, on="sid")[["stock", "eff", "split_ratio"]].drop_duplicates(["stock", "eff"]); say("reverse splits", len(X))
    same = (a["stock"] == a["stock"].shift()).to_numpy(); first = pd.merge(a[["stock", "date"]].assign(k=np.arange(len(a))), X.assign(date=X["eff"]), on=["stock", "date"])["k"].to_numpy(); first = first[same[first]]; say("evenings of a split with the evening before", len(first)); far = np.ones(len(a), bool)
    for d in range(-2, 40):
        z = first + d; far[z[(z >= 0) & (z < len(a))]] = False
    small = (a["mcap"] < 6e7).to_numpy(); day = pd.factorize(a["date"])[0]; q = a["date"].dt.to_period("Q").astype(str).to_numpy(); ord_ = np.flatnonzero(same & far); ord_ = np.random.default_rng(5).choice(ord_, 150000, replace=False); T = {}
    for f in F:
        x = a[f].to_numpy(float); k = np.isfinite(x); d = {"known": float(k.mean()), "known60": float(k[small].mean())}
        if k.sum():
            y = x[k]; d["values"] = int(len(np.unique(y))); d["top"] = float(pd.Series(y).value_counts(normalize=True).iloc[0]); d["q"] = [float(v) for v in np.quantile(y, [0, .01, .5, .99, 1])]; d["nonzero60"] = float((x[small & k] != 0).mean()) if (small & k).any() else None
            g = pd.DataFrame({"d": day[k], "x": y}).groupby("d")["x"].agg(["min", "max"]); d["one_value_a_day"] = float((g["min"] == g["max"]).mean()); d["days_different"] = int(g["min"].nunique())
            prev = np.append(np.nan, x[:-1]); o = ord_[np.isfinite(x[ord_]) & np.isfinite(prev[ord_])]; s = first[np.isfinite(x[first]) & np.isfinite(prev[first])]; d["same_as_day_before"] = float((x[o] == prev[o]).mean()) if len(o) else None
            if len(s) >= 20 and len(o):
                jo, js = x[o] - prev[o], x[s] - prev[s]; p95 = float(np.quantile(abs(jo), .95)); d["split"] = {"n": len(s), "changed_split": float((js != 0).mean()), "changed_plain": float((jo != 0).mean()), "over_p95_split": float((abs(js) > max(p95, 1e-12)).mean()), "over_p95_plain": float((abs(jo) > max(p95, 1e-12)).mean()), "med_before": float(np.median(prev[s])), "med_after": float(np.median(x[s])), "med_jump": float(np.median(js))}
            d["by_quarter"] = {str(a_): [round(float(b_), 5), round(float(c_), 4)] for a_, b_, c_ in pd.DataFrame({"q": q[small], "x": x[small]}).groupby("q")["x"].agg(["mean", lambda z: z.notna().mean()]).itertuples()}
        T[f] = d
    out["features"] = T
    for f, d in T.items():
        if d["known"] == 0 or d.get("values", 0) <= 1:
            say("constant or empty " + f, d.get("values", 0))
        elif d["one_value_a_day"] > .98:
            say("whole market " + f, d["days_different"])
        if d.get("split") and d["split"]["over_p95_split"] > .35 and d["split"]["over_p95_plain"] < .08:
            say("split jump " + f, [d["split"]["n"], round(100 * d["split"]["over_p95_split"])])
    # twins: rank correlation on a sample, and flags that are the same
    r = np.random.default_rng(6).choice(np.flatnonzero(small), 60000, replace=False); M = a.loc[r, F].to_numpy(float); ok = [j for j, f in enumerate(F) if T[f].get("values", 0) > 1 and T[f]["known60"] > .02]; twins = []
    R = pd.DataFrame(M[:, ok]).rank().to_numpy()
    C = pd.DataFrame(R).corr(min_periods=800).to_numpy(); n = len(ok)
    for i in range(n):
        for j in range(i + 1, n):
            if abs(C[i, j]) >= .97:
                b = np.isfinite(M[:, ok[i]]) & np.isfinite(M[:, ok[j]]); eq = float((abs(M[b, ok[i]] - M[b, ok[j]]) <= 1e-4 * (1e-3 + abs(M[b, ok[i]]))).mean()); twins.append([F[ok[i]], F[ok[j]], round(float(C[i, j]), 4), round(eq, 4), int(b.sum())])
    out["twins"] = twins; say("twin pairs", len(twins))
    for t in twins:
        if not (t[0].startswith("in_") and t[1].startswith("in_")):
            say("twin " + t[0] + " and " + t[1], [round(1000 * t[2]), round(1000 * t[3])])
    box.put("tables.json", out)
