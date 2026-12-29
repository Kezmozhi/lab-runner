"""Part 2: my own inputs of every stock-evening, held against what is stored; the cut-off test; hindsight in the rows; one input at a time. Totals only in the result; the table by stock goes to June 2025 at most and stays private."""
import numpy as np, pandas as pd, pyarrow.parquet as pq
import build as U, count as C, prints as B, raw as R, spikes as S

INPUTS = R.FORTY + R.STATE
minutes = lambda x: np.where(pd.isna(x), -1, pd.Series(x).astype("datetime64[ns]").astype("int64").to_numpy() // 60_000_000_000)
near = lambda a, b, tol=2e-5: (np.isnan(a) & np.isnan(b)) | (a == b) | (np.abs(a - b) <= tol * np.maximum(1, np.abs(a)))


def outcomes(rows, acc, cal, night, day):
    """my touches and starts against the stored rows"""
    name = acc.drop_duplicates("code").set_index("code")["stock_id"]; r = rows.assign(stock=rows["code"].map(name), date=pd.to_datetime(cal[rows["i"].to_numpy()], unit="D").astype("datetime64[ns]")); out = {}
    for line, d in (("night", night), ("day", day)):
        d = d.assign(T0=minutes(d["first_touch"]), K0=minutes(d["first_known_touch"]), F0=minutes(d["first_10"])); m = d.merge(r[r["night_line"] == (line == "night")].drop(columns="touch30").merge(r[["code", "i", "night_line", "touch30"]].rename(columns={"touch30": "mine"}), on=["code", "i", "night_line"]), left_on=["stock", "date"], right_on=["stock", "date"], how="left", suffixes=("", "_my"))
        g = m[m["mine"].notna() | m["T"].notna()]; o = {"stored": len(d), "made_here": len(g), "price_same": int(near(g["price"].to_numpy(float), g["price_my"].to_numpy(float), 1e-6).sum()), "touch_same": int(near(g["touch30"].to_numpy(float), g["mine"].to_numpy(float)).sum()), "touching_stored": int((g["touch30"] == 1).sum()), "touching_mine": int((g["mine"] == 1).sum())}
        for a in "TKF":
            q = (g["touch30"].notna() & g["mine"].notna()).to_numpy(); o[a + "_same_where_both_know"] = [int((g[a + "0"].to_numpy() == g[a].to_numpy())[q].sum()), int(q.sum())]
        if line == "night":
            o["stood_same"] = int(((g["already"] == 1) == g["stood"].eq(True)).sum())
        out[line] = o
    return out


def against(X, stored, cols, on):
    m = stored.merge(X, on=on, how="left", suffixes=("_s", "")); out = {"rows": len(stored), "met": int(m[cols[0]].notna().sum() if cols[0] in m else 0), "differ": {}}
    for c in cols:
        bad = ~near(m[c + "_s"].to_numpy(float), m[c].to_numpy(float)); out["differ"][c] = int(bad.sum())
    return out


def cut_off(box, full, days):
    """the inputs of an evening after deleting everything later than its 20:40, and with prices and volumes put back on the scale of that evening (no later split)"""
    out = []
    for d in days:
        first = str((pd.Timestamp(d).to_period("M") - 3)); P, acc, L, X, cal, D, rows, st = U.world(box, d, first, cut=int(d.astype("datetime64[D]").astype(int)) * 1440 + 1240, drop=False)
        assert P["date"].max() <= pd.Timestamp(d) and acc["date"].max() <= pd.Timestamp(d)
        last = P.sort_values("date").groupby("sid")[["raw_c", "c"]].last(); k = P["sid"].map(last["raw_c"] / last["c"]).fillna(1.0).to_numpy(); P[["o", "h", "l", "c"]] = P[["o", "h", "l", "c"]].mul(k, axis=0); P["v"] = P["v"] / k
        a = acc[acc["date"] == pd.Timestamp(d)]; x = U.with_inputs(P, a, st); m = full[full["date"] == pd.Timestamp(d)].merge(x, on=["stock_id", "date"], how="outer", suffixes=("", "_cut"), indicator=True)
        out.append({"rows_full": int((full["date"] == pd.Timestamp(d)).sum()), "rows_cut": len(x), "only_in_one": int((m["_merge"] != "both").sum()), "later_split_in_the_scale": int((np.abs(np.log(k)) > .05).sum() > 0), "differ": {c: n for c in INPUTS for n in [int((~near(m[c].to_numpy(float), m[c + "_cut"].to_numpy(float))).sum())] if n}})
    return out


def hindsight(box, P, acc, L, X, full, rows, cal):
    out = {}; a = acc.assign(small=acc["mcap"] < 6e7)
    out["value_is_close_times_shares"] = [int(near(a["mcap"].to_numpy(float), (a["close"] * a["shares"]).to_numpy(float), 1e-3).sum()), len(a)]; out["shares_age"] = {str(q): float(a["shares_age"].quantile(q)) for q in (0, .01, .5, .99, 1)}; out["shares_src"] = {k: int(v) for k, v in a["shares_src"].value_counts().items()}
    # when was the share count of the night first on file? A count that a filing named only after the night is a later-known one
    F = pq.read_table(box.get("v11r/stage1/fin_facts.parquet"), columns=["cik", "concept", "unit", "value", "filed", "usable_from"], filters=[("unit", "=", "shares")]).to_pandas(); F = F[F["value"] > 0]
    out["share_facts"] = {k: int(v) for k, v in F["concept"].value_counts().head(8).items()}; F["key"] = np.rint(np.log(F["value"]) * 1e6).astype(np.int64); f = F.groupby(["cik", "key"]).agg(filed=("filed", "min"), usable=("usable_from", "min")).reset_index()
    b = a[a["shares"] > 0].copy(); b["key"] = np.rint(np.log(b["shares"].astype(float)) * 1e6).astype(np.int64); m = b.merge(f, on=["cik", "key"], how="left"); w = m["date"] >= pd.Timestamp("2024-07-01"); late = m["filed"] > m["date"]
    out["shares_on_file"] = {"rows_since_July_2024": int(w.sum()), "found_in_a_filing": int((w & m["filed"].notna()).sum()), "first_filed_after_the_night": int((w & late).sum()), "of_these_under_60M": int((w & late & m["small"]).sum()), "stocks": int(m.loc[w & late, "stock_id"].nunique()), "usable_after_the_night": int((w & (m["usable"] > m["date"] + pd.Timedelta(hours=20, minutes=40))).sum()), "by_source": {k: int(v) for k, v in m.loc[w & late, "shares_src"].value_counts().items()}, "not_found_by_source": {k: int(v) for k, v in m.loc[w & m["filed"].isna(), "shares_src"].value_counts().items()}}
    # jumps of the value on days without a like move of the price
    g = a.sort_values(["stock_id", "date"]); r = np.log(g["shares"] / g.groupby("stock_id")["shares"].shift(1)); v = np.log(g["mcap"] / g.groupby("stock_id")["mcap"].shift(1)); sp = set(zip(X["sid"], pd.to_datetime(X["eff"]).dt.normalize())); on = np.array([k in sp for k in zip(g["sid"], g["date"])])
    out["split_days"] = {"rows": int(on.sum()), "value_moved_over_2_times": int((on & (v.abs() > np.log(2))).sum()), "shares_moved": int((on & (r.abs() > .05)).sum())}; out["value_moved_over_3_times_other_days"] = int((~on & (v.abs() > np.log(3))).sum()); out["crossed_60M_by_a_share_change"] = int(((r.abs() > .05) & ~on & (g["small"] != g.groupby("stock_id")["small"].shift(1))).sum())
    # marks that never change over the life of a series are set with later knowledge
    s = L[L["stock_id"].isin(set(a["stock_id"]))]; out["rows_by_member"] = {str(k): int(v) for k, v in s["member"].value_counts().items()}
    # a line that is in the file only because something came later: the last lines of series that end, and gaps
    end = P.groupby("sid")["date"].max(); last = g.groupby("sid")["date"].max(); e = pd.concat([end, last], axis=1, keys=["p", "u"]).dropna(); gone = e[e["p"] < pd.Timestamp("2025-06-20")]; out["series_that_end_before_20_June_2025"] = {"n": len(gone), "account_line_on_the_last_day": int((gone["p"] == gone["u"]).sum()), "median_days_between": float((gone["p"] - gone["u"]).dt.days.median())}
    h = P[P["date"] >= pd.Timestamp("2023-12-15")].sort_values(["sid", "date"]).copy(); h["i"] = np.searchsorted(cal, U.num(h["date"])); q = h.groupby("sid"); h["up5"] = np.fmax.reduce([(q["h"].shift(-k) / h["c"]).to_numpy(float) for k in range(1, 6)]); j = s[s["date"] >= pd.Timestamp("2024-07-01")].merge(h[["sid", "date", "up5", "n"]], on=["sid", "date"], how="inner"); j["known"] = j["up5"].notna(); j["hit"] = j["up5"] >= 1.3
    j["kind"] = np.where(j["member"] != "in", j["member"], np.where(j["mcap"] >= 3e8, "300M and more", np.where(j["mcap"] < 6e7, "account under 60M", "account 60 to 300M"))); out["high_30_percent_up_in_5_days_by_kind"] = {str(k): [len(x), int(x["hit"].sum())] for k, x in j.groupby("kind")}
    # is a missing input a mark of the future?
    z = full.merge(rows.loc[rows["night_line"], ["code", "i", "touch30"]], on=["code", "i"], how="inner"); z = z[z["touch30"].notna() & (z["mcap"] < 6e7)]; out["touch_rate_when_missing"] = {c: {"missing": [int(z[c].isna().sum()), int(z.loc[z[c].isna(), "touch30"].sum())], "there": [int(z[c].notna().sum()), int(z.loc[z[c].notna(), "touch30"].sum())]} for c in ("eve_move", "touch_ago", "sparks10", "spark_ago", "ldv20", "lshares", "fade_run")}
    return out


def one_input(full, night, day, sc):
    """every input alone, highest or lowest first, 20 and 60 names under $60M, on the spikes of part 1"""
    cal = C.calendar(night); first, last = cal.get_loc(C.FIRST), cal.get_loc(C.LAST); W = S.world(night, day, cal); ev = S.all_spikes(W, first, last); ev = ev[ev["mcap"] < S.CAP].reset_index(drop=True)
    d = full.rename(columns={"stock_id": "stock"}).merge(sc[sc["line"] == "night"][["stock", "date", "A"]], on=["stock", "date"], how="inner"); d["w"] = cal.get_indexer(pd.DatetimeIndex(d["date"])) + 1; d = d[(d["w"] >= first) & (d["w"] <= last) & (d["mcap"] < S.CAP)].reset_index(drop=True); out = {"spikes": len(ev), "rows": len(d)}
    for c in ["A"] + INPUTS:
        for down in (True, False):
            v = d[c].astype(float); x = d.assign(q=v.fillna(-np.inf if down else np.inf)); o = {}
            for n in (20, 60):
                a, b = S.named(S.top(x, [("q", down)], n), ev, cal); o[str(n)] = [int(a.sum()), int(b.sum())]
            out["%s, %s first" % (c, "highest" if down else "lowest")] = o
    return out


def main(box):
    out = {}; P, acc, L, X, cal, D, rows, st = U.world(box, U.UNTIL); full = U.with_inputs(P, acc, st)
    full.to_parquet("/tmp/own.parquet"); rows.to_parquet("/tmp/rows.parquet")
    for n in ("own", "rows"):
        box.api.upload_file(path_or_fileobj="/tmp/%s.parquet" % n, path_in_repo="a113_second_v1/%s.parquet" % n, repo_id="Kemo2026/microcap-research-archive", repo_type="dataset")
    out["account"] = {"stock_evenings": len(full), "without_a_price_row": int((~full["there"]).sum()), "share_with_the_input": {c: round(float(full[c].notna().mean()), 4) for c in INPUTS}}
    night, day, ns, sc = (pd.read_parquet(box.get(p)) for p in (C.R + "night_all_rows.parquet", C.R + "day_all_rows.parquet", C.R + "night_scores.parquet", "a113_v1/run/scores_to_30_June_2025.parquet"))
    k = pd.MultiIndex.from_frame(night[["stock", "date"]]); f = pd.MultiIndex.from_frame(full.loc[full["date"] >= pd.Timestamp("2024-04-01"), ["stock_id", "date"]]); out["account"]["against_the_stored_rows"] = {"stored": len(k), "only_stored": int((~k.isin(f)).sum()), "only_mine": int((~f.isin(k)).sum())}
    m = night.merge(full[["stock_id", "date", "close", "mcap"]].rename(columns={"stock_id": "stock"}), on=["stock", "date"], suffixes=("", "_my")); out["account"]["size_and_close_same"] = [int(near(m["mcap"].to_numpy(float), m["mcap_my"].to_numpy(float)).sum()), int(near(m["close"].to_numpy(float), m["close_my"].to_numpy(float)).sum()), len(m)]
    box.put("inputs.json", out)
    out["outcomes"] = outcomes(rows, acc, cal, night, day); box.put("inputs.json", out)
    w = pq.read_table(box.get("a72/inputs_w/w_night_main.parquet"), columns=["stock_id", "date"] + R.FORTY, filters=[("date", ">=", pd.Timestamp("2024-01-02")), ("date", "<=", pd.Timestamp("2025-06-30"))]).to_pandas(); w["stock_id"] = w["stock_id"].astype(str); w["date"] = w["date"].astype("datetime64[ns]")
    w = w[pd.MultiIndex.from_frame(w[["stock_id", "date"]]).isin(pd.MultiIndex.from_frame(full[["stock_id", "date"]]))]; out["below_floor_file"] = against(full, w, R.FORTY, ["stock_id", "date"])
    e = ns[["stock", "date", "eve_move"]].rename(columns={"stock": "stock_id"}); out["evening_move_of_round_2"] = against(full, e, ["eve_move"], ["stock_id", "date"]); box.put("inputs.json", out)
    out["one_input"] = one_input(full, night, day, sc); box.put("inputs.json", out)
    try:
        out["hindsight"] = hindsight(box, P, acc, L, X, full, rows, cal)
    except Exception as x:
        import traceback; out["hindsight"] = traceback.format_exc()
    box.put("inputs.json", out); del P, L, D, rows
    days = np.unique(full.loc[(full["date"] >= pd.Timestamp("2024-07-02")) & (full["date"] <= pd.Timestamp("2025-05-29")), "date"].to_numpy()); days = np.sort(np.random.default_rng(20261229).choice(days, 5, replace=False)); out["cut_off"] = cut_off(box, full, days); box.put("inputs.json", out)
