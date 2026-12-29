"""Part 3: arm A of the Night list for Q4 2024, from my own rows, inputs, classes and weights, with the setting that the run chose (8 leaves, 500 rows a leaf, one spike one row). Held against the stored scores and counted again."""
import numpy as np, pandas as pd
import build as U, count as C, raw as R, spikes as S

TREES = dict(learning_rate=0.05, max_iter=300, max_leaf_nodes=8, min_samples_leaf=500, l2_regularization=1.0, early_stopping=False, random_state=20261029)
INPUTS = R.FORTY + R.STATE


def stored_form(rows, name, cal, mcap):
    """my rows with the column names of the stored ones"""
    t = lambda x: pd.to_datetime(pd.Series(np.where(x < 0, np.nan, x)), unit="m").astype("datetime64[ns]").to_numpy()
    return pd.DataFrame({"stock": rows["code"].map(name).to_numpy(), "date": pd.to_datetime(cal[rows["i"].to_numpy()], unit="D").astype("datetime64[ns]"), "already": rows["stood"].astype(float).to_numpy(), "touch30": rows["touch30"].to_numpy(float), "first_touch": t(rows["T"].to_numpy()), "first_known_touch": t(rows["K"].to_numpy()), "first_10": t(rows["F"].to_numpy()), "mcap": mcap,
                         "sessions_not_covered": rows["lost"].to_numpy(float), "crosses_a_split": rows["odd"].astype(float).to_numpy(), "splits_contradict": 0.0})


def train(rows, name, cal, first):
    """classes and weights of the Night rows that may train a fit used from session number `first` on, made from rows whose window has ended by then"""
    r = rows[rows["i"] + 5 < first].reset_index(drop=True); d = stored_form(r, name, cal, 1.0); n = r["night_line"].to_numpy(bool); W = S.world(d[n], d[~n], pd.DatetimeIndex(pd.to_datetime(cal, unit="D")).astype("datetime64[ns]")); out, k0 = [], 0
    for s, X in W.items():
        c, k = X.classes(); m = X.night; out.append(pd.DataFrame({"stock_id": s, "i": X.w[m] - 1, "c": c[m], "spike": np.where(k[m] >= 0, k[m] + k0, -1)})); k0 += len(X.at)
    t = pd.concat(out, ignore_index=True); latest = max(int(r[x].max()) for x in "TKF"); y = t["c"] == 2; w = np.ones(len(t)); w[y] = 1 / t[y].groupby("spike")["spike"].transform("size").to_numpy()
    return t.assign(w=w), latest


def fit(X, y, w):
    from sklearn.ensemble import HistGradientBoostingClassifier
    X = X.astype("float32").astype("float64"); X[~np.isfinite(X)] = np.nan; return HistGradientBoostingClassifier(**TREES).fit(X, y, sample_weight=w)


def held(box, own, a="2024-10-01", b="2024-12-31"):
    """own: stock, date, mine; against the stored score of arm A on the same evenings: how alike, and the spikes named by both"""
    night, day, sc = (pd.read_parquet(box.get(p)) for p in (C.R + "night_all_rows.parquet", C.R + "day_all_rows.parquet", "a113_v1/run/scores_to_30_June_2025.parquet")); cal = C.calendar(night)
    d = night[["stock", "date", "mcap"]].merge(sc[sc["line"] == "night"][["stock", "date", "A"]], on=["stock", "date"]).merge(own, on=["stock", "date"], how="left"); d = d[(d["date"] >= pd.Timestamp(a)) & (d["date"] <= pd.Timestamp(b))].reset_index(drop=True); d["w"] = cal.get_indexer(pd.DatetimeIndex(d["date"])) + 1; first, last = int(d["w"].min()), int(d["w"].max())
    ev = S.all_spikes(S.world(night, day, cal), first, last); ev = ev[ev["mcap"] < S.CAP].reset_index(drop=True); z = d[d["mcap"] < S.CAP]; out = {"rows": len(d), "without_mine": int(d["mine"].isna().sum()), "equal_to_1e-9": int((np.abs(d["mine"] - d["A"]) < 1e-9).sum()), "largest_difference": float(np.abs(d["mine"] - d["A"]).max()), "correlation": float(d["mine"].corr(d["A"])), "rank_correlation": float(d["mine"].rank().corr(d["A"].rank())), "sessions": last - first + 1, "spikes_under_60M": len(ev)}
    for n in (20, 60):
        l = {k: S.top(z[z[k].notna()], [(k, True)], n) for k in ("A", "mine")}; g = {k: S.named(x, ev, cal) for k, x in l.items()}; same = len(set(map(tuple, l["A"].to_numpy().tolist())) & set(map(tuple, l["mine"].to_numpy().tolist())))
        out[str(n)] = {"places": len(l["A"]), "same_places": same, "stored": [int(x.sum()) for x in g["A"]], "mine": [int(x.sum()) for x in g["mine"]], "named_by_both": int((g["A"][0] & g["mine"][0]).sum())}
    return out


def main(box):
    P, acc, L, X, cal, D, rows, st = U.world(box, np.datetime64("2024-12-31")); full = U.with_inputs(P, acc, st); name = acc.drop_duplicates("code").set_index("code")["stock_id"]; first = int(np.searchsorted(cal, U.num("2024-10-01")))
    t, latest = train(rows, name, cal, first); m = t.merge(full[["stock_id", "i"] + INPUTS], on=["stock_id", "i"], how="left"); u = m[m["c"].isin((0, 2, 4))]; out = {"training_rows_by_class": {k: int((t["c"] == j).sum()) for j, k in enumerate(("begun", "low_base", "yes", "not_known", "no"))}, "spikes_that_train": int(t.loc[t["c"] == 2, "spike"].nunique()), "latest_moment_used_lies_before_the_quarter": bool(latest <= int(U.num("2024-10-01")) * 1440), "minutes_between": int(U.num("2024-10-01")) * 1440 - latest}
    f = fit(u[INPUTS].to_numpy(), (u["c"] == 2).to_numpy(int), u["w"].to_numpy()); te = full[full["i"] >= first]; x = te[INPUTS].to_numpy().astype("float32").astype("float64"); x[~np.isfinite(x)] = np.nan; own = pd.DataFrame({"stock": te["stock_id"].to_numpy(), "date": te["date"].to_numpy(), "mine": f.predict_proba(x)[:, 1]})
    out["against_the_stored_scores"] = held(box, own); box.put("refit.json", out)
