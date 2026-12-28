"""After a reverse split: the count of RULES.md. Reads stored rows of amendment 111's round 2 (July 2024 to June 2025) once and stores one table in the private archive. Public print: one word."""
import json, os, sys
import numpy as np, pandas as pd

FIRST, LAST, CAP, REV, SPAN = pd.Timestamp("2024-07-01"), pd.Timestamp("2025-06-30"), 60e6, 1.2, 20
SESS, SHARES = [("1", 1, 1), ("2-5", 2, 5), ("6-10", 6, 10), ("11-20", 11, 20)], [("under 1M", 0, 1e6), ("1M-3M", 1e6, 3e6), ("3M-10M", 3e6, 1e7), ("10M or more", 1e7, np.inf)]
MAIN = 3e6


def one_split(records, cal):
    """records: (stock, day, ratio) -> {stock: [(session, day, ratio)]}, {stock: [session]} for contradicting neighbours"""
    good, bad = {}, {}
    for s, g in records.groupby("stock"):
        x = sorted((int(cal.searchsorted(d)), d, r) for d, r in g[["eff", "ratio"]].drop_duplicates().itertuples(index=False))
        groups = []
        for t in x:
            if groups and t[0] - groups[-1][-1][0] <= 1:
                groups[-1].append(t)
            else:
                groups.append([t])
        for q in groups:
            r = [t[2] for t in q]
            if max(r) <= min(r) * 1.001 * (1 + 1e-12):
                if r[0] > REV:
                    good.setdefault(s, []).append(q[0])
            elif max(r) > REV:
                bad.setdefault(s, []).append(q[0][0])
    return good, bad


def mark(rows, splits, cal):
    """adds k (session after the last reverse split, 1 = the first), shares (left after it), doubtful"""
    good, bad = one_split(splits, cal)
    rows = rows.copy(); t = cal.searchsorted(pd.DatetimeIndex(rows["date"])); k, ratio = np.full(len(rows), np.nan), np.ones(len(rows)); doubt = np.zeros(len(rows), bool)
    where = rows.groupby("stock").indices; nights = pd.DatetimeIndex(rows["night"])
    for s, i in where.items():
        for n, d, r in good.get(s, []):                                                     # in time order: the last one at or before the day stays
            m = t[i] >= n; k[i[m]] = t[i][m] - n + 1
            ratio[i[m]] = np.where(nights[i[m]] < d, r, 1.0)
        for n in bad.get(s, []):
            m = (t[i] >= n) & (t[i] < n + SPAN); doubt[i[m]] = True
    rows["k"], rows["shares"], rows["doubtful"] = k, rows["mcap"] / rows["close"] / ratio, doubt
    rows["shares_now"] = rows["shares"]
    return rows


def rate(x, like):
    return {"rows": int(len(x)), "stocks": int(x["stock"].nunique()), "touch30": float(x["touch30"].mean()), "like": float(x[like].mean()), "times": float(x["touch30"].mean() / x[like].mean())} if len(x) and x[like].mean() > 0 else {"rows": int(len(x))}


def table(rows, splits, draws=2000):
    cal = pd.DatetimeIndex(np.sort(rows["date"].unique()))
    a = mark(rows, splits, cal).sort_values(["stock", "date"]); n = {"rows_all": int(len(a))}
    t = pd.Series(cal.searchsorted(pd.DatetimeIndex(a["date"])), index=a.index); last = t.where(a["vol20"].notna()).groupby(a["stock"]).ffill()
    a["vol20"] = a.groupby("stock")["vol20"].ffill().where(t - last <= 5)
    a = a[(a["date"] >= FIRST) & (a["date"] <= LAST) & (a["mcap"] < CAP)].copy(); n["under_60M"] = int(len(a))
    a["v"] = np.ceil(a.groupby("date")["vol20"].rank(pct=True) * 3).fillna(0).astype(int); a["tenth"] = np.ceil(a.groupby("date")["vol20"].rank(pct=True) * 10).fillna(0).astype(int)
    n["group"] = {str(k): int(v) for k, v in a.loc[a["k"].between(1, SPAN) & (a["shares"] < MAIN) & ~a["doubtful"], "why"].value_counts().items()}
    n["doubtful_split"] = int(a["doubtful"].sum()); a = a[~a["doubtful"]]
    n["unrecorded_split_in_the_window"] = int((a["crosses_a_split"] == 1).sum()); a = a[a["crosses_a_split"] != 1]
    n["a_session_without_bars"] = int((a["sessions_not_covered"] > 0).sum()); a = a[~(a["sessions_not_covered"] > 0)]
    n["outcome_not_known"] = int(a["touch30"].isna().sum()); a = a[a["touch30"].notna()].copy()
    a["in20"] = a["k"].between(1, SPAN); a["cap"] = np.select([a["mcap"] < 5e6, a["mcap"] < 2e7], ["a", "b"], "c")
    at = pd.DatetimeIndex(a["date"]) + pd.Timedelta(minutes=565)
    a["new"] = ((a["touch30"] == 1) & a["fresh"].astype(bool) & ~(pd.DatetimeIndex(a["first_10"]) <= at)).astype(float)
    cell = ["date", "cap", "v"]; c = a[~a["in20"]].groupby(cell)[["touch30", "new", "touch100"]].mean().rename(columns={"touch30": "like30", "new": "like_new", "touch100": "like100"}).reset_index()
    a = a.merge(c, on=cell, how="left"); fine = ["date", "cap", "tenth"]; a = a.merge(a[~a["in20"]].groupby(fine)["touch30"].mean().rename("like30_tenths").reset_index(), on=fine, how="left"); few = a[~a["in20"] & (a["shares_now"] < MAIN)]; a = a.merge(few.groupby(["date", "cap"])["touch30"].mean().rename("like_few").reset_index(), on=["date", "cap"], how="left"); g = a[a["in20"]]; n["group_rows_without_a_cell"] = int(g["like30"].isna().sum()); g = g[g["like30"].notna()]; m = g[g["shares"] < MAIN].copy()
    m["q"] = pd.DatetimeIndex(m["date"]).to_period("Q").astype(str)
    out = {"counts": n, "other_stocks_touch30": float(a.loc[~a["in20"], "touch30"].mean()), "main": rate(m, "like30"), "quarters": {q: rate(x, "like30") for q, x in m.groupby("q")}}

    def interval(x, like):
        by = x.groupby("stock")[["touch30", like]].sum().to_numpy(); r = np.random.default_rng(20261228); z = []
        for _ in range(draws if len(by) else 0):
            q = by[r.integers(0, len(by), len(by))].sum(0); z.append(q[0] / q[1] if q[1] > 0 else np.nan)
        return [float(v) for v in np.nanpercentile(z, [5, 95])] if len(z) and np.isfinite(z).any() else None
    b = m[m["like_few"].notna()]; out["interval_90"], out["against_few_without_a_split"] = interval(m, "like30"), {**rate(b, "like_few"), "interval_90": interval(b, "like_few")}
    M, Q = out["main"], out["quarters"]
    low = lambda x, line: bool(x) and x[0] > line
    rules = {"1": low(out["interval_90"], 1.3), "2": sum(x["rows"] >= 30 and x.get("times", 0) >= 1.5 for x in Q.values()) >= 3, "3": M["rows"] >= 300 and M.get("stocks", 0) >= 60, "4": low(out["against_few_without_a_split"]["interval_90"], 1.0)}
    out["rules"], out["stays"] = {k: bool(v) for k, v in rules.items()}, bool(all(rules.values()))
    out["groups"] = {"%s | %s" % (i, j): rate(g[g["k"].between(x, y) & (g["shares"] >= lo) & (g["shares"] < hi)], "like30") for i, x, y in SESS for j, lo, hi in SHARES}
    out["by_session"] = {i: rate(m[m["k"].between(x, y)], "like30") for i, x, y in SESS}; out["by_shares"] = {j: rate(g[(g["shares"] >= lo) & (g["shares"] < hi)], "like30") for j, lo, hi in SHARES}
    f = lambda x, y: {"group": float(x[y[0]].mean()), "like": float(x[y[1]].mean())} if len(x) else {}
    z = a[~a["in20"] & a["like30"].notna()]; out["few_shares_as_a_level_without_a_split"] = {j: rate(z[(z["shares_now"] >= lo) & (z["shares_now"] < hi)], "like30") for j, lo, hi in SHARES}
    out["beside"] = {"not_begun": f(m, ("new", "like_new")), "with_tenths_of_volatility": rate(m[m["like30_tenths"].notna()], "like30_tenths"), "plus_100": f(m, ("touch100", "like100")), "median_highest_gain": float(m["best_move"].median()) if len(m) else None, "median_highest_gain_others": float(a.loc[~a["in20"], "best_move"].median()),
                     "sessions_1_to_7": int(m["k"].between(1, 7).sum()), "without_volatility": int((m["v"] == 0).sum()), "why": {k: int(v) for k, v in m["why"].value_counts().items()}, "share_of_all_new_spike_rows": float(m["new"].sum() / a["new"].sum()) if a["new"].sum() else None, "share_of_all_rows": float(len(m) / len(a))}
    return out


def main(get, out):
    rows = pd.read_parquet(get("a111_rounds_v2/round_2/parts/day_all_rows.parquet"), columns=["stock", "date", "night", "close", "mcap", "why", "fresh", "touch30", "touch100", "best_move", "crosses_a_split", "sessions_not_covered", "first_10"])
    v = pd.read_parquet(get("a111_rounds_v2/round_2/parts/day_scores.parquet"), columns=["stock", "date", "vol20"])
    rows = rows.merge(v, on=["stock", "date"], how="left", validate="one_to_one")
    u = pd.read_parquet(get("v11r/stage1/universe_daily.parquet"), columns=["stock_id", "sid"], filters=[("date", ">=", pd.Timestamp("2024-01-01")), ("date", "<=", LAST)]).drop_duplicates().rename(columns={"stock_id": "stock"})
    s = pd.read_parquet(get("v11r/stage1/splits.parquet"), columns=["sid", "eff", "split_ratio"]); s["ratio"] = 1 / s["split_ratio"]
    s = s[(s["eff"] >= "2024-04-01") & (s["eff"] <= LAST)].merge(u, on="sid")
    if not set(s["stock"]) & set(rows["stock"]):
        sys.exit("the stocks of the two files do not meet")
    json.dump(table(rows, s[["stock", "eff", "ratio"]]), open(out, "w"), indent=1)


if __name__ == "__main__":
    from huggingface_hub import HfApi, hf_hub_download
    REPO, F, t = "Kemo2026/microcap-research-archive", "after_split_v1/result.json", os.environ["HF_TOKEN"]
    api = HfApi(token=t)
    if api.file_exists(REPO, F, repo_type="dataset"):
        sys.exit("done before")
    main(lambda p: hf_hub_download(REPO, p, repo_type="dataset", token=t), "/tmp/result.json")
    api.upload_file(path_or_fileobj="/tmp/result.json", path_in_repo=F, repo_id=REPO, repo_type="dataset"); print("STORED")
