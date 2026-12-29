"""Where the first program's inputs and mine differ, and what a share count known too early could be worth. Q4 2024 only for the fits; totals only."""
import os, sys
import numpy as np, pandas as pd, pyarrow.parquet as pq
import build as U, compare as CM, count as C, prints as B, raw as R, refit as RF, spikes as S
from box import allowed

near, SIZE = CM.near, ["lmcap", "mcap_known", "lshares", "turnover"]


def state_again(rows, cal):
    """the four state inputs from my rows with two changes: a touch of a Night row that stood at the line counts, and a session is a spark or quiet only when the stock has an account row on the evening before it"""
    out, n = [], len(cal); end = lambda w: cal[w] * 1440 + 1200
    for code, g in rows.groupby("code", sort=False):
        night, i, K, F, lost, odd = (g[c].to_numpy() for c in ("night_line", "i", "K", "F", "lost", "odd")); w = i + night; done = np.sort(K[K >= 0]); past, spark, calm = np.zeros(n + 6, bool), np.zeros(n + 6, bool), np.zeros(n + 6, bool); ok = (lost == 0) & ~odd; past[w[ok] + 4] = True
        for a, f, o in zip(w[night], F[night], odd[night]):
            if not o:
                spark[a] = 0 <= f < end(a); calm[a] = not spark[a]
        for e in i[night]:
            k = np.searchsorted(done, cal[e] * 1440 + 1240, side="right"); ago = cool = np.nan
            if k:
                s = int(np.searchsorted(cal, done[k - 1] // 1440, side="right")) - 1; a = e + 1 - s
                if a <= 20:
                    ago, cool = float(a), float((calm & past)[s + 1:e + 1].any())
            z = spark[max(e - 9, 0):e + 1]; j = np.flatnonzero(z); out.append((code, e, ago, cool, float(z.sum()), float(len(z) - j[-1]) if len(j) else np.nan))
    return pd.DataFrame(out, columns=["code", "i", "touch_ago", "cooled", "sparks10", "spark_ago"])


def main(box):
    sys.path[:0] = [CM.LAB + "/a113", CM.LAB + "/a111", CM.LAB + "/a91", CM.LAB]
    import a113_inputs as IN, a113_model as M, a113_run as RUN
    names = [x for x in box.api.list_repo_files("Kemo2026/microcap-research-archive", repo_type="dataset") if allowed(x)]
    F = RUN.Files(CM.Reader(box), names, pd.Timestamp("2025-06-30"), True, lambda x: None); F.filings = lambda: IN.Filings(pd.DataFrame({"stock_id": ["none"], "form": ["8-K"], "items": [""], "available_at": [pd.Timestamp("2024-01-02")], "ts_quality": ["exact"]}))
    rows, X, cal, _ = RUN.lines(F, lambda x: None); cols = IN.names("night", "A"); n = rows["night"].reset_index(drop=True); H = X["night"][cols].reset_index(drop=True); out = {}
    own = pd.read_parquet(box.get("a113_second_v1/own.parquet"), columns=["stock_id", "sid", "date", "code", "i", "shares", "lshares", "lmcap"]).rename(columns={"stock_id": "stock"}); mine = pd.read_parquet(box.get("a113_second_v1/rows.parquet"))
    days = np.unique(own["date"].to_numpy("datetime64[D]")).astype(np.int64); full = np.zeros(int(own["i"].max()) + 1, np.int64); full[own["i"].to_numpy()] = own["date"].to_numpy("datetime64[D]").astype(np.int64)
    # the state
    st = state_again(mine, np.append(full, full[-1] + 1 + np.arange(6))) if (full[own["i"].min():] > 0).all() else None
    m = n[["stock", "date", "unit"]].join(H[R.STATE[1:]]).merge(own[["stock", "date", "code", "i"]], on=["stock", "date"], how="left").merge(st, on=["code", "i"], how="left", suffixes=("", "_my")); q = ((m["date"] >= pd.Timestamp("2024-02-01")) & (m["date"] <= pd.Timestamp("2025-05-30"))).to_numpy(); out["state_with_two_changes"] = {"rows": int(q.sum()), "differ": {c: int((q & ~near(m[c].to_numpy(float), m[c + "_my"].to_numpy(float))).sum()) for c in R.STATE[1:]}}; box.put("trace.json", out)
    # not known: which sessions does he miss that I do not
    j = n[["stock", "date", "touch30", "sessions_not_covered"]].merge(own[["stock", "date", "code", "i"]], on=["stock", "date"]).merge(mine[mine["night_line"]][["code", "i", "touch30", "lost"]], on=["code", "i"], suffixes=("", "_my")); gap = (j["sessions_not_covered"] > j["lost"]).to_numpy(); lines = pq.read_table(box.get(R.S1 + "universe_daily.parquet"), columns=["stock_id", "date", "sec_type", "is_dup", "spac_shell"], filters=[("date", ">=", pd.Timestamp("2023-12-01")), ("date", "<=", pd.Timestamp("2025-06-30")), ("sec_type", "=", "common")]).to_pandas(); lines = lines[~lines["is_dup"].astype(bool) & ~lines["spac_shell"].fillna(False).astype(bool)]
    here = set(zip(lines["stock_id"].astype(str), lines["date"].astype("datetime64[ns]").to_numpy().astype("datetime64[D]").astype(np.int64))); D = F.daily; tr = D.index[D["traded"].to_numpy(bool)]; bare = {}
    for s, d in zip(tr.get_level_values(0), tr.get_level_values(1).to_numpy().astype("datetime64[D]").astype(np.int64)):
        if (s, d) not in here:
            bare.setdefault(s, []).append(d)
    e = full; expl = sum(any(e[i + 1] <= d <= e[min(i + 5, len(e) - 1)] for d in bare.get(s, ())) for s, i in zip(j["stock"].to_numpy()[gap], j["i"].to_numpy()[gap])); out["not_covered"] = {"rows_where_he_misses_more_sessions": int(gap.sum()), "explained_by_a_traded_day_without_a_common_line_that_day": int(expl), "rows_where_I_miss_more": int((j["sessions_not_covered"] < j["lost"]).sum())}; box.put("trace.json", out)
    # the share counts: his come from the older universe file v11 (section "below_inputs"), mine from v11r
    a = n[["stock", "date", "mcap", "sess"]].join(H[["lshares", "lmcap"]]).merge(own, on=["stock", "date"], how="left", suffixes=("", "_my")); a["row"] = np.arange(len(a)); d = ~near(a["lshares"].to_numpy(float), a["lshares_my"].to_numpy(float)); t = (a["date"] >= pd.Timestamp("2024-07-01")).to_numpy(); r = np.exp(a["lshares"] - a["lshares_my"])
    v = pq.read_table(box.get("v11/stage1/universe_daily.parquet"), columns=["sid", "date", "shares", "shares_src", "cik"], filters=[("date", ">=", pd.Timestamp("2024-01-01")), ("date", "<=", pd.Timestamp("2025-06-30")), ("sec_type", "=", "common")]).to_pandas(); v["sid"], v["date"] = v["sid"].astype(str), v["date"].astype("datetime64[ns]"); a = a.merge(v.drop_duplicates(["sid", "date"], keep="last").rename(columns={"shares": "old", "shares_src": "src"}), on=["sid", "date"], how="left")
    G = pq.read_table(box.get(R.S1 + "fin_facts.parquet"), columns=["cik", "unit", "value", "filed"], filters=[("unit", "=", "shares")]).to_pandas(); G = G[G["value"] > 0]; G["key"] = np.rint(np.log(G["value"]) * 1e6); G = G.groupby(["cik", "key"])["filed"].min().rename("filed").reset_index(); a["key"] = np.rint(np.log(a["old"].astype(float).where(a["old"] > 0)) * 1e6); a = a.merge(G, on=["cik", "key"], how="left"); late = (a["filed"] > a["date"]).to_numpy()
    f = lambda w: {"rows": int(w.sum()), "stocks": int(a.loc[w, "stock"].nunique()), "his_count_larger": int((w & (r > 1).to_numpy()).sum()), "over_2_times_apart": int((w & (np.abs(np.log(r)) > np.log(2)).to_numpy()).sum()), "his_missing": int((w & a["lshares"].isna().to_numpy()).sum()), "his_first_filed_after_the_night": int((w & late).sum()), "his_side_of_60M_differs_from_the_list": int((w & ((np.exp(a["lmcap"]) < 6e7) != (a["mcap"] < 6e7)).to_numpy()).sum())}
    sc = pd.read_parquet(box.get("a113_v1/run/scores_to_30_June_2025.parquet")); z = a.assign(d=d).merge(sc[sc["line"] == "night"][["stock", "date", "A"]], on=["stock", "date"]); z = z[(z["mcap"] < 6e7) & (z["date"] <= pd.Timestamp("2025-05-29"))].sort_values(["date", "A", "stock"], ascending=[True, False, True]); p = z.groupby("date").head(60); hi = np.zeros(len(a), bool); hi[p["row"].to_numpy()] = True
    out["share_counts"] = {"test_quarters_all": {"rows": int(t.sum()), "his_first_filed_after_the_night": int((t & late).sum())}, "differ": f(d & t), "differ_on_the_60_places": f(d & hi), "late_on_the_60_places": int((late & hi).sum()), "places": int(hi.sum())}; box.put("trace.json", out)
    # what could a share count be worth? his Q4 fit without any input that holds one
    fs = M.first_session(rows, "2024Q4"); keep = M.labels_until(rows, fs, cal); te = np.flatnonzero((n["unit"] == "2024Q4").to_numpy()); Z = H.to_numpy("float32").copy(); Z[:, [cols.index(c) for c in SIZE]] = np.nan; out["Q4_without_share_counts"] = RF.held(box, pd.DataFrame({"stock": n["stock"].to_numpy()[te], "date": n["date"].to_numpy()[te], "mine": M.chance(M.fit_line(Z, keep["night"], M.SETTINGS[2]), Z[te])})); box.put("trace.json", out)
