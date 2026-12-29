"""Feature detective (29 December 2026): how every feature is built. INPUTS ONLY. Research only, not trading advice.
Reads stored input tables and raw sources of the private archive up to 30 June 2025 and writes only into feature_audit_v1/ there.
No touch, spike, return after the evening or hit rate is read or counted. The public log prints words and counts only.
parts: src (sources by month), fp (fingerprints of every stored feature), pairs (twins), hyp (named doubts), rebuild (a sample made again by other code)."""
import datetime as dt, json, os, re, sys, time, traceback
import numpy as np, pandas as pd
import pyarrow.parquet as pq

REPO, OUT, ROOT = "Kemo2026/microcap-research-archive", "feature_audit_v1", os.environ.get("DET_ROOT", "/tmp/box")
UNTIL, LAST, FIRST = pd.Timestamp("2025-06-30"), pd.Timestamp("2025-05-30"), pd.Timestamp("2024-01-02")
SEED = 20261229
A40 = ["runner_c20", "runner_c60", "runner_c250", "big_c20", "sess_since_run", "fade_run", "relvol", "relDV", "rng_z", "own_rng250", "gap", "cpos", "ret1", "up3", "max_ret5", "rng", "v5_50", "rng5_50", "dv_5_50",
       "near_hi20", "pos_rng20", "hl_up5", "dn_streak", "ret5", "ret10", "ret20", "ret60", "zero20", "trd20", "vol20d", "off_high", "lndv0", "lpx", "ldv20", "lmcap", "mcap_known", "lshares", "turnover", "sub10c", "hist_n"]
A45 = A40 + ["eve_move", "touch_ago", "cooled", "sparks10", "spark_ago"]
B7 = ["news_class", "news_minutes", "news_asleep", "eve_trades_rel", "eve_bars_rel", "eve_usd_rel", "eve_days20"]
SHUT = ("a111_rounds", "a111_recompute", "spikes3y", "restart_list", "reddit", "stocktwits")
TOKEN = os.environ.get("HF_TOKEN", "")
_BAD = re.compile(r"(label|touch30|hit|spike|target|outcome|^y$|^y_|fwd|future|next_|forward|maxh|^ret_|_ret$|pnl|first_|start|begun|class$|caught|named|result)", re.I)
BAD_NAME = lambda c: bool(_BAD.search(c))
RES, ERR = {}, {}


def get(p):
    if any(x in p for x in SHUT):
        raise PermissionError("closed")
    q = os.path.join(ROOT, p)
    if os.path.exists(q):
        return q
    if not TOKEN:
        raise FileNotFoundError(p)
    from huggingface_hub import hf_hub_download
    for k in range(4):
        try:
            return hf_hub_download(REPO, p, repo_type="dataset", token=TOKEN, local_dir=ROOT)
        except Exception as e:
            if k == 3 or "NotFound" in type(e).__name__:
                raise
            time.sleep(20 * (k + 1))


def cols_of(p):
    return list(pq.ParquetFile(get(p)).schema_arrow.names)


def read(p, cols=None, filters=None):
    have = cols_of(p)
    use = None if cols is None else [c for c in cols if c in have]
    return pd.read_parquet(get(p), columns=use, filters=filters)


def day(x):
    return pd.to_datetime(pd.Series(np.asarray(x))).astype("datetime64[ns]").dt.normalize().to_numpy()


def keyed(d):
    """the stock and the evening under one pair of names"""
    s = "stock" if "stock" in d else "stock_id"
    t = "date" if "date" in d else "night"
    d = d.rename(columns={s: "stock", t: "date"})
    d["stock"], d["date"] = d["stock"].astype(str), day(d["date"])
    return d[d["date"] <= UNTIL]


def num(d, feats):
    for c in feats:
        d[c] = pd.to_numeric(d[c], errors="coerce").astype("float32")
    return d


def spine():
    have = cols_of("feature_gate_v1/spine.parquet")
    feats = [c for c in A45 + B7 if c in have]
    d = read("feature_gate_v1/spine.parquet", ["stock", "date", "close", "mcap", "sid"] + feats)
    d["row"] = np.arange(len(d))                                               # the card and the wave table number the spine's rows so
    return num(keyed(d), feats), feats


def spine_keys():
    d = read("feature_gate_v1/spine.parquet", ["stock", "date"])
    d["row"] = np.arange(len(d))
    return keyed(d)


def card_names():
    return list(json.load(open(get("feature_gate_v1/card_coverage.json")))["features"])


def wave_names():
    return list(json.load(open(get("feature_wave1_v1/coverage.json")))["features"])


def card(feats=None, why=False):
    names = card_names() if feats is None else feats
    out, keys = [], spine_keys()
    for q in ("2024Q1", "2024Q2", "2024Q3", "2024Q4", "2025Q1", "2025Q2"):
        p = "feature_gate_v1/card/%s.parquet" % q
        have = cols_of(p)
        f = [c for c in names if c in have]
        out.append(num(read(p, ["row"] + f), f))
    d = pd.concat(out, ignore_index=True)
    d = keys.merge(d, on="row", how="inner")
    return d, [c for c in names if c in d]


def wave():
    names = wave_names()
    have = cols_of("feature_wave1_v1/wave1.parquet")
    f = [c for c in names if c in have]
    if "stock" in have and "date" in have:
        return num(keyed(read("feature_wave1_v1/wave1.parquet", ["stock", "date"] + f)), f), f
    d = spine_keys().merge(read("feature_wave1_v1/wave1.parquet", ["row"] + f), on="row", how="inner")
    return num(d, f), f


def u60_of(sp):
    return sp[["stock", "date"]].assign(u60=(sp["mcap"] < 60e6).to_numpy())


# ------------------------------------------------------------------ fingerprints
def fingerprint(d, feats, u60):
    """per feature: the whole table, and month by month under $60M"""
    out, month = {}, pd.DatetimeIndex(d["date"]).to_period("M").astype(str).to_numpy()
    months = sorted(set(month))
    for c in feats:
        x = d[c].to_numpy("float64")
        ok = np.isfinite(x)
        v = x[ok]
        o = {"rows": int(len(x)), "missing": round(float(1 - ok.mean()), 5), "infinite": int(np.isinf(x).sum())}
        if len(v):
            vals, cnt = np.unique(v, return_counts=True)
            o.update(zero=round(float((v == 0).mean()), 5), min=float(v.min()), max=float(v.max()), median=float(np.median(v)), p01=float(np.quantile(v, 0.01)), p99=float(np.quantile(v, 0.99)),
                     different=int(len(vals)), most_common=float(vals[cnt.argmax()]), most_common_share=round(float(cnt.max() / len(v)), 5), at_max=round(float((v == v.max()).mean()), 5),
                     at_min=round(float((v == v.min()).mean()), 5), negative=round(float((v < 0).mean()), 5), whole_numbers=bool(np.all(v == np.round(v))))
        by = {}
        for m in months:
            k = (month == m) & u60
            xm = x[k]
            f = np.isfinite(xm)
            by[m] = [int(k.sum()), round(float(1 - f.mean()), 4) if k.any() else None, round(float((xm[f] == 0).mean()), 4) if f.any() else None, float(np.median(xm[f])) if f.any() else None,
                     float(xm[f].min()) if f.any() else None, float(xm[f].max()) if f.any() else None, int(len(np.unique(xm[f])))]
        o["months_under_60M"] = by
        miss = [b[1] for b in by.values() if b[1] is not None]
        med = [b[3] for b in by.values() if b[3] is not None]
        o["missing_month_range"] = [min(miss), max(miss)] if miss else None
        if len(med) > 3:
            dm = np.abs(np.diff(med))
            s = np.median(dm) + 1e-12
            o["largest_median_step_in_typical_steps"] = round(float(dm.max() / s), 1) if np.isfinite(dm.max() / s) and dm.max() > 0 else 0.0
            o["month_of_largest_step"] = list(by)[int(dm.argmax()) + 1]
        out[c] = o
    return out


def part_fp():
    sp, sf = spine()
    u = u60_of(sp)
    RES["fp_spine"] = fingerprint(sp, sf, (sp["mcap"] < 60e6).to_numpy())
    RES["spine_rows"] = {"rows": len(sp), "under_60M": int((sp["mcap"] < 60e6).sum()), "first": str(sp["date"].min().date()), "last": str(sp["date"].max().date()), "stocks": int(sp["stock"].nunique()),
                         "mcap_missing": int(sp["mcap"].isna().sum()), "duplicates": int(sp.duplicated(["stock", "date"]).sum())}
    del sp
    c, cf = card(why=True)
    c = c.merge(u, on=["stock", "date"], how="left")
    RES["card_rows"] = {"rows": len(c), "without_a_spine_row": int(c["u60"].isna().sum()), "duplicates": int(c.duplicated(["stock", "date"]).sum())}
    m = c["u60"].eq(True).to_numpy()
    RES["fp_card"] = fingerprint(c, cf, m)
    why = {}
    for f in cf:
        if f + "__why" in c:
            w = c[f + "__why"].to_numpy()
            x = c[f].to_numpy("float64")
            why[f] = {"reasons_under_60M": {str(int(k)): int(v) for k, v in zip(*np.unique(w[m], return_counts=True))}, "value_beside_a_no_data_mark": int((np.isfinite(x) & (w != 0)).sum()),
                      "no_value_beside_has_a_value": int((~np.isfinite(x) & (w == 0)).sum())}
    RES["card_why"] = why
    del c
    w, wf = wave()
    w = w.merge(u, on=["stock", "date"], how="left")
    RES["wave_rows"] = {"rows": len(w), "without_a_spine_row": int(w["u60"].isna().sum()), "duplicates": int(w.duplicated(["stock", "date"]).sum()), "last": str(w["date"].max().date())}
    RES["fp_wave"] = fingerprint(w, wf, w["u60"].eq(True).to_numpy())


# ------------------------------------------------------------------ twins
def part_pairs():
    sp, sf = spine()
    sp = sp[(sp["mcap"] < 60e6) & (sp["date"] <= LAST)]
    sp = sp.sample(n=min(70000, len(sp)), random_state=SEED)[["stock", "date"] + sf].rename(columns={c: "A." + c for c in sf})
    c, cf = card()
    j = sp.merge(c[["stock", "date"] + cf].rename(columns={k: "C." + k for k in cf}), on=["stock", "date"], how="left")
    del c
    w, wf = wave()
    j = j.merge(w[["stock", "date"] + wf].rename(columns={k: "W." + k for k in wf}), on=["stock", "date"], how="left")
    del w
    X = j.drop(columns=["stock", "date"])
    X = X.loc[:, X.nunique(dropna=True) > 1]
    names = list(X.columns)
    pear = X.corr(min_periods=3000).to_numpy()
    spear = X.rank().corr(min_periods=3000).to_numpy()
    out = []
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            p, s = pear[a, b], spear[a, b]
            if (np.isfinite(p) and abs(p) >= 0.97) or (np.isfinite(s) and abs(s) >= 0.985):
                x, y = X.iloc[:, a].to_numpy("float64"), X.iloc[:, b].to_numpy("float64")
                both = np.isfinite(x) & np.isfinite(y)
                out.append({"a": names[a], "b": names[b], "pearson": round(float(p), 5) if np.isfinite(p) else None, "spearman": round(float(s), 5) if np.isfinite(s) else None, "both_known": int(both.sum()),
                            "equal": round(float(np.isclose(x[both], y[both], rtol=1e-4, atol=1e-6).mean()), 5) if both.any() else None,
                            "missing_together": round(float((np.isfinite(x) == np.isfinite(y)).mean()), 5)})
    RES["pairs"] = {"columns": len(names), "rows": len(X), "constant_or_empty": [c for c in j.columns if c not in names and c not in ("stock", "date")], "twins": out}


# ------------------------------------------------------------------ sources by month
def by_month(t, extra=None):
    m = pd.DatetimeIndex(pd.to_datetime(t)).to_period("M").astype(str)
    return pd.Series(1, index=m).groupby(level=0).sum().to_dict() if extra is None else pd.DataFrame(extra).assign(m=m).groupby("m").mean().round(4).to_dict()


def part_src():
    P = read("v11r/stage1/prices_daily.parquet", ["sid", "date", "c", "v", "n", "dv", "raw_c", "fac", "vw"], [("date", ">=", pd.Timestamp("2018-01-01")), ("date", "<=", UNTIL)])
    P["date"] = day(P["date"])
    m = pd.DatetimeIndex(P["date"]).to_period("M").astype(str)
    tr = (P["n"] > 0) & (P["v"] > 0)
    g = pd.DataFrame({"m": m, "rows": 1, "traded": tr.astype(float), "n_missing": P["n"].isna().astype(float), "factor_not_one": (np.abs(P["fac"] - 1) > 1e-9).astype(float),
                      "dollars": P["dv"].where(tr), "raw_close": P["raw_c"].where(tr), "sid": P["sid"]})
    a = g.groupby("m").agg(rows=("rows", "sum"), series=("sid", "nunique"), traded=("traded", "mean"), n_missing=("n_missing", "mean"), factor_not_one=("factor_not_one", "mean"), median_dollars=("dollars", "median"),
                           median_raw_close=("raw_close", "median"))
    RES["src_prices"] = a.round(4).to_dict("index")
    del P, g
    cu = cols_of("v11r/stage1/universe_daily.parquet")
    RES["universe_columns"] = cu
    U = read("v11r/stage1/universe_daily.parquet", ["stock_id", "sid", "date", "shares", "mcap", "sec_type", "member", "sic", "shares_src", "shares_age"], [("date", "<=", UNTIL)])
    U["date"] = day(U["date"])
    m = pd.DatetimeIndex(U["date"]).to_period("M").astype(str)
    g = pd.DataFrame({"m": m, "rows": 1, "shares_known": U["shares"].notna().astype(float), "mcap_known": U["mcap"].notna().astype(float), "sic_known": U["sic"].notna().astype(float) if "sic" in U else np.nan,
                      "common": (U["sec_type"].astype(str) == "common").astype(float), "member_in": (U["member"].astype(str) == "in").astype(float), "shares": U["shares"], "age": U["shares_age"] if "shares_age" in U else np.nan,
                      "stock": U["stock_id"].astype(str)})
    a = g.groupby("m").agg(rows=("rows", "sum"), stocks=("stock", "nunique"), shares_known=("shares_known", "mean"), mcap_known=("mcap_known", "mean"), sic_known=("sic_known", "mean"), common=("common", "mean"),
                           member_in=("member_in", "mean"), median_shares=("shares", "median"), median_share_age=("age", "median"))
    RES["src_universe"] = a.round(4).to_dict("index")
    if "shares_src" in U:
        RES["src_universe_share_sources"] = {str(k): int(v) for k, v in U.loc[U["date"] >= FIRST, "shares_src"].astype(str).value_counts().items()}
    del U, g
    for name, p, t in (("filings", "v11r/stage1/records/filings.parquet", "available_at"), ("releases", "v11r/stage1/records/releases.parquet", "available_at"), ("short_interest", "v11r/stage1/records/short_interest.parquet", "available_at"),
                       ("halts", "v11r/stage1/records/halts.parquet", "available_at"), ("form144", "v11r/stage1/records/form144.parquet", "available_at"), ("insider", "v11r/stage1/records/insider.parquet", "available_at"),
                       ("events", "v11r/stage2/events.parquet", "available_at"), ("threshold", "v11r/stage1/records/threshold.parquet", "available_at"), ("ftd", "v11r/stage1/records/ftd.parquet", "available_at"),
                       ("short_volume", "v11r/stage1/records/short_volume.parquet", "available_at")):
        try:
            have = cols_of(p)
            d = read(p, ["stock_id", t, "ts_quality", "event_time"])
            d[t] = pd.to_datetime(d[t], errors="coerce")
            d = d[(d[t] <= UNTIL + pd.Timedelta(days=1)) & (d[t] >= pd.Timestamp("2018-01-01"))]
            m = d[t].dt.to_period("M").astype(str)
            o = {"columns": have, "records": pd.Series(1, index=m).groupby(level=0).sum().to_dict(), "without_a_stock": round(float(d["stock_id"].isna().mean()), 4)}
            if "ts_quality" in d:
                q = d["ts_quality"].astype(str)
                o["time_quality"] = {str(k): int(v) for k, v in q.value_counts().items()}
                o["date_only_share_by_month"] = (~q.isin(["exact", "newswire"])).groupby(m.to_numpy()).mean().round(4).to_dict()
            hr = d[t].dt.hour * 60 + d[t].dt.minute
            o["at_midnight_share"] = round(float((hr == 0).mean()), 4)
            o["after_2040_share"] = round(float((hr > 20 * 60 + 40).mean()), 4)
            if "event_time" in d:
                lag = (d[t] - pd.to_datetime(d["event_time"], errors="coerce")).dt.total_seconds() / 86400
                o["lag_days"] = {"median": float(np.nanmedian(lag)), "p05": float(np.nanquantile(lag, 0.05)), "p95": float(np.nanquantile(lag, 0.95)), "negative": int((lag < 0).sum())}
            RES["src_" + name] = o
        except Exception as e:
            ERR["src_" + name] = repr(e)[:300]


# ------------------------------------------------------------------ named doubts
def split_table():
    S = read("v11r/stage1/splits.parquet")
    S["eff"] = day(S["eff"])
    return S[S["eff"] <= UNTIL]


def stock_of_sid():
    U = read("v11r/stage1/universe_daily.parquet", ["stock_id", "sid", "date"], [("date", "<=", UNTIL), ("date", ">=", pd.Timestamp("2022-01-01"))])
    U["date"] = day(U["date"])
    return U


def days_since(rows, ev):
    """calendar days from the newest event of the stock at or before the row's day (nan without one). ev: stock, eff"""
    ev = ev.sort_values("eff")
    r = rows[["stock", "date"]].reset_index().sort_values("date")
    x = pd.merge_asof(r, ev.rename(columns={"eff": "e"}), left_on="date", right_on="e", by="stock", direction="backward").set_index("index").sort_index()
    return ((x["date"] - x["e"]).dt.days).to_numpy("float64")


def share(m):
    m = np.asarray(m, float)
    return None if not len(m) else round(float(np.nanmean(m)), 5)


def part_hyp():
    H = {}
    sp, sf = spine()
    u = u60_of(sp)
    S = split_table()
    H["splits_columns"] = list(S.columns)
    UM = stock_of_sid()
    own = UM.drop_duplicates(["sid", "stock_id"])[["sid", "stock_id"]].rename(columns={"stock_id": "stock"})
    own["stock"] = own["stock"].astype(str)
    ev = S.merge(own, on="sid")[["stock", "eff", "split_ratio"]].drop_duplicates(["stock", "eff"])
    rev = ev[ev["split_ratio"] < 1 / 1.2]
    H["reverse_splits_2024_to_mid_2025"] = int(((rev["eff"] >= FIRST)).sum())
    c, cf = card(["sh_chg120", "days_since_rs", "si_now_sh", "si_now_change", "si_now_dtc", "si_sh", "dtc", "si_float", "si_change", "turn5_shares", "turn20_shares", "turn5_float", "float_turn_sessions", "g80_g9", "n30_250",
                  "off_high", "lpx", "turnover", "below1_30", "t3_float_under_20m", "t1_mcap_under_50m", "supply_open", "acc_age", "lock_days_to_end", "ssr_active", "ten_cent", "t_runner_c250", "t_sess_since_run", "rs3y"])
    c = c.merge(u, on=["stock", "date"], how="left")
    c = c[c["u60"].eq(True)].reset_index(drop=True)
    d_rs = days_since(c, rev[["stock", "eff"]])
    near, far = d_rs <= 170, ~(d_rs <= 250)
    x = c["sh_chg120"].to_numpy("float64")
    H["sh_chg120"] = {"rows_known": int(np.isfinite(x).sum()), "exactly_zero": share(x[np.isfinite(x)] == 0), "rows_with_a_reverse_split_in_170_days": int((near & np.isfinite(x)).sum()),
                      "share_of_known_rows": share(near[np.isfinite(x)]), "under_minus_half_after_a_split": share(x[near & np.isfinite(x)] < -0.5), "under_minus_half_elsewhere": share(x[far & np.isfinite(x)] < -0.5),
                      "median_after_a_split": float(np.nanmedian(x[near])) if near.any() else None, "median_elsewhere": float(np.nanmedian(x[far])), "all_rows_under_minus_half": int((x < -0.5).sum()),
                      "of_them_after_a_split": int(((x < -0.5) & near).sum())}
    # the split-neutral reading of the same feature: the share count of both days on one share scale
    try:
        Uv = read("v11r/stage1/universe_daily.parquet", ["stock_id", "sid", "date", "shares"], [("date", "<=", UNTIL), ("date", ">=", pd.Timestamp("2023-01-01"))])
        Uv["date"], Uv["stock"] = day(Uv["date"]), Uv["stock_id"].astype(str)
        Pf = read("v11r/stage1/prices_daily.parquet", ["sid", "date", "fac"], [("date", "<=", UNTIL), ("date", ">=", pd.Timestamp("2023-01-01"))])
        Pf["date"] = day(Pf["date"])
        Uv = Uv.merge(Pf, on=["sid", "date"], how="left")
        Uv = Uv.sort_values(["stock", "date", "shares"]).drop_duplicates(["stock", "date"], keep="last")
        cal = np.sort(Uv["date"].unique())
        pos = pd.Series(np.arange(len(cal)), index=cal)
        Uv["t"] = Uv["date"].map(pos).to_numpy()
        k = Uv.set_index(["stock", "t"])[["shares", "fac"]]
        r = c[["stock", "date"]].assign(t=c["date"].map(pos).to_numpy())
        now = k.reindex(pd.MultiIndex.from_arrays([r["stock"], r["t"]])).to_numpy("float64")
        past = k.reindex(pd.MultiIndex.from_arrays([r["stock"], r["t"] - 120])).to_numpy("float64")
        with np.errstate(all="ignore"):
            plain = np.log(now[:, 0] / past[:, 0])
            neutral = np.log(now[:, 0] * now[:, 1] / (past[:, 0] * past[:, 1]))          # shares x factor = shares on the scale without splits
        ok = np.isfinite(x) & np.isfinite(plain)
        H["sh_chg120"].update(my_plain_equals_stored=share(np.isclose(x[ok], plain[ok], atol=2e-3)), rows_compared=int(ok.sum()),
                              stored_zero_where_a_count_is_missing=int(((x == 0) & ~np.isfinite(plain)).sum()), stored_zero_rows=int((x == 0).sum()),
                              neutral_differs_from_stored_by_over_0_2=int((np.isfinite(neutral) & np.isfinite(x) & (np.abs(neutral - x) > 0.2)).sum()),
                              neutral_median_after_a_split=float(np.nanmedian(neutral[near])), neutral_under_minus_half_after_a_split=share(neutral[near & np.isfinite(neutral)] < -0.5),
                              neutral_over_plus_half_after_a_split=share(neutral[near & np.isfinite(neutral)] > 0.5), neutral_over_plus_half_elsewhere=share(neutral[far & np.isfinite(neutral)] > 0.5))
        # share count across a split day: does it move with the split?
        Uv = Uv.sort_values(["sid", "date"])
        g = Uv.groupby("sid", sort=False)
        with np.errstate(all="ignore"):
            step = np.log((Uv["fac"] / g["fac"].shift(1)).to_numpy("float64"))
            sh = np.log((Uv["shares"] / g["shares"].shift(1)).to_numpy("float64"))
        sd = np.isfinite(step) & (np.abs(step) > 0.05) & (Uv["date"] >= FIRST).to_numpy()
        H["share_count_on_split_days"] = {"split_days_with_both_counts": int((sd & np.isfinite(sh)).sum()), "count_moves_with_the_split": int((sd & np.isfinite(sh) & (np.abs(sh - step) < 0.2)).sum()),
                                          "count_does_not_move": int((sd & np.isfinite(sh) & (np.abs(sh) < 0.05)).sum()), "split_days_without_a_count": int((sd & ~np.isfinite(sh)).sum())}
        del Uv, Pf, k
    except Exception as e:
        ERR["hyp_sh_neutral"] = repr(e)[:300]
    for f in ("si_now_sh", "si_sh", "si_float"):
        v = c[f].to_numpy("float64")
        ok = np.isfinite(v)
        H[f] = {"known": int(ok.sum()), "at_or_over_half_in_25_days_after_a_reverse_split": share(v[ok & (d_rs <= 25)] >= 0.5), "rows_25_days": int((ok & (d_rs <= 25)).sum()),
                "at_or_over_half_days_26_to_60": share(v[ok & (d_rs > 25) & (d_rs <= 60)] >= 0.5), "at_or_over_half_elsewhere": share(v[ok & far] >= 0.5), "at_the_cap_of_one": int((v >= 1).sum()),
                "at_the_cap_within_25_days": int(((v >= 1) & (d_rs <= 25)).sum()), "median_25_days": float(np.nanmedian(v[d_rs <= 25])) if (ok & (d_rs <= 25)).any() else None, "median_elsewhere": float(np.nanmedian(v[far]))}
    for f in ("si_now_change", "si_change"):
        v = c[f].to_numpy("float64")
        ok = np.isfinite(v)
        w = ok & (d_rs >= 8) & (d_rs <= 45)
        H[f] = {"known": int(ok.sum()), "fall_of_60_per_cent_or_more_days_8_to_45_after_a_reverse_split": share(v[w] <= -0.6), "rows": int(w.sum()), "elsewhere": share(v[ok & far] <= -0.6), "at_minus_one": int((v <= -1).sum()),
                "min": float(np.nanmin(v)), "max": float(np.nanmax(v))}
    for f in ("turn5_shares", "turn20_shares", "turn5_float"):
        v = c[f].to_numpy("float64")
        ok = np.isfinite(v)
        H[f] = {"known": int(ok.sum()), "median_25_days_after_a_reverse_split": float(np.nanmedian(v[ok & (d_rs <= 25)])) if (ok & (d_rs <= 25)).any() else None, "median_elsewhere": float(np.nanmedian(v[ok & far])),
                "over_ten_turns": int((v > 10).sum()), "over_ten_within_25_days": int(((v > 10) & (d_rs <= 25)).sum()), "p99": float(np.nanquantile(v, 0.99)), "max": float(np.nanmax(v))}
    a, b, g9 = c["days_since_rs"].to_numpy("float64"), d_rs, c["g80_g9"].to_numpy("float64")
    ok = np.isfinite(a)
    mine = np.where(np.isfinite(b) & (b <= 365), b, 400.0)
    H["days_since_rs"] = {"known": int(ok.sum()), "equal_to_my_days_from_the_split_table": share(np.isclose(a[ok], mine[ok])), "stored_400_where_my_table_has_a_split_in_365_days": int((ok & (a == 400) & (b <= 365)).sum()),
                          "stored_under_400_where_my_table_has_none": int((ok & (a < 400) & ~(b <= 365)).sum()), "at_400": share(a[ok] == 400), "negative": int((a < 0).sum()),
                          "g80_g9_known": int(np.isfinite(g9).sum()), "g80_g9_at_365": share(g9[np.isfinite(g9)] == 365), "g80_g9_equals_days_since_rs_where_both_under_365": share(np.isclose(g9, a)[(g9 < 365) & (a < 365)]),
                          "g80_g9_under_365_and_days_since_rs_400": int(((g9 < 365) & (a == 400)).sum()), "g80_g9_365_and_days_since_rs_under_365": int(((g9 == 365) & (a < 365)).sum())}
    # the 40 inputs: history cut by a change of price series
    first_seen = UM.assign(stock=UM["stock_id"].astype(str)).groupby("stock")["date"].min()
    series = UM.assign(stock=UM["stock_id"].astype(str)).groupby("stock")["sid"].nunique()
    s6 = sp[(sp["mcap"] < 60e6)]
    old = (s6["date"] - s6["stock"].map(first_seen)).dt.days.to_numpy("float64") >= 400
    hn = s6["hist_n"].to_numpy("float64")
    H["hist_n"] = {"rows_under_60M": len(s6), "under_250": int((hn < 250).sum()), "under_250_though_the_stock_is_400_days_in_the_universe": int(((hn < 250) & old).sum()),
                   "stocks_of_these": int(s6.loc[(hn < 250) & old, "stock"].nunique()), "of_them_with_two_or_more_price_series": int((s6.loc[(hn < 250) & old, "stock"].map(series) > 1).sum()),
                   "stocks_with_two_or_more_series": int((series > 1).sum()), "stocks": int(len(series)), "missing": int(np.isnan(hn).sum()),
                   "runner_c250_zero_on_these_rows": share(s6.loc[(hn < 250) & old, "runner_c250"] == 0), "runner_c250_zero_elsewhere": share(s6.loc[~((hn < 250) & old), "runner_c250"] == 0)}
    # size: the input against the mark that decides the group
    lm, mc = sp["lmcap"].to_numpy("float64"), sp["mcap"].to_numpy("float64")
    ok = np.isfinite(lm) & (mc > 0)
    with np.errstate(all="ignore"):
        dd = lm - np.log(mc)
        px = np.exp(sp["lpx"].to_numpy("float64")) / sp["close"].to_numpy("float64")
        id3 = lm - sp["lpx"].to_numpy("float64") - sp["lshares"].to_numpy("float64")
        to = sp["turnover"].to_numpy("float64") * np.exp(lm) / np.expm1(sp["lndv0"].to_numpy("float64"))
    H["size"] = {"rows": int(len(sp)), "both_known": int(ok.sum()), "input_differs_from_the_mark_by_5_per_cent": int((ok & (np.abs(dd) > 0.05)).sum()), "by_a_factor_of_two": int((ok & (np.abs(dd) > 0.69)).sum()),
                 "other_side_of_60M": int((ok & ((np.exp(lm) < 60e6) != (mc < 60e6))).sum()), "mark_known_input_missing": int(((mc > 0) & ~np.isfinite(lm)).sum()), "input_known_mark_missing": int((np.isfinite(lm) & ~(mc > 0)).sum()),
                 "lpx_is_the_log_of_the_close": share(np.isclose(px[np.isfinite(px)], 1, atol=1e-3)), "lmcap_is_lpx_plus_lshares": share(np.abs(id3[np.isfinite(id3)]) < 1e-3),
                 "turnover_is_dollars_over_value": share(np.isclose(to[np.isfinite(to)], 1, atol=2e-3)), "turnover_over_one": int((sp["turnover"] > 1).sum()), "turnover_max": float(sp["turnover"].max()),
                 "zero20_and_trd20_are_one": share(np.isclose(20 * (1 - sp["zero20"].to_numpy("float64")), sp["trd20"].to_numpy("float64"), atol=1e-3)[np.isfinite(sp["trd20"].to_numpy("float64")) & (sp["hist_n"].to_numpy("float64") >= 20)])}
    # the evening inputs by kind of day
    half = pd.DatetimeIndex(["2024-07-03", "2024-11-29", "2024-12-24"])
    dst = pd.DatetimeIndex(["2024-03-11", "2024-03-12", "2024-03-13", "2024-03-14", "2024-03-15", "2024-11-04", "2024-11-05", "2024-11-06", "2024-11-07", "2024-11-08", "2025-03-10", "2025-03-11", "2025-03-12", "2025-03-13", "2025-03-14"])
    s6 = sp[sp["mcap"] < 60e6]
    o = {}
    for f in [x for x in ("eve_move", "eve_trades_rel", "eve_usd_rel", "touch_ago", "sparks10", "spark_ago", "gap", "relvol") if x in s6]:
        k = s6[f].notna().groupby(s6["date"]).mean()
        z = (s6[f] == 0).groupby(s6["date"]).mean()
        o[f] = {"median_day_known": round(float(k.median()), 4), "lowest_day_known": round(float(k.min()), 4), "half_sessions_known": [round(float(v), 4) for v in k.reindex(half).to_numpy()],
                "weeks_after_a_clock_change_known": round(float(k.reindex(dst).mean()), 4), "days_under_two_thirds_of_the_median": int((k < k.median() * 0.667).sum()), "first_15_sessions_known": [round(float(v), 3) for v in k.iloc[:15].to_numpy()],
                "median_day_zero": round(float(z.median()), 4), "half_sessions_zero": [round(float(v), 4) for v in z.reindex(half).to_numpy()]}
    H["by_kind_of_day"] = o
    em = s6["eve_move"].to_numpy("float64")
    H["eve_move"] = {"min": float(np.nanmin(em)), "max": float(np.nanmax(em)), "under_minus_half": int((em < -0.5).sum()), "over_plus_one": int((em > 1).sum()), "exactly_zero": share(em[np.isfinite(em)] == 0)}
    for f in ("touch_ago", "spark_ago", "sparks10", "cooled"):
        v = s6[f].to_numpy("float64")
        H[f] = {"min": float(np.nanmin(v)), "max": float(np.nanmax(v)), "missing": share(~np.isfinite(v)), "values": {str(k): int(n) for k, n in zip(*np.unique(v[np.isfinite(v)], return_counts=True))}}
    v = s6["sparks10"].to_numpy("float64"); a = s6["spark_ago"].to_numpy("float64")
    H["sparks_agree"] = {"sparks_zero_and_an_age": int(((v == 0) & np.isfinite(a)).sum()), "sparks_and_no_age": int(((v > 0) & ~np.isfinite(a)).sum()), "touch_and_no_cooled": int((s6["touch_ago"].notna() & s6["cooled"].isna()).sum())}
    # ties at the 30% and 15% lines
    try:
        P = read("v11r/stage1/prices_daily.parquet", ["sid", "date", "h", "c", "dv", "raw_c", "fac"], [("date", "<=", UNTIL), ("date", ">=", pd.Timestamp("2023-01-01"))])
        P["date"] = day(P["date"])
        P = P.sort_values(["sid", "date"])
        g = P.groupby("sid", sort=False)
        pc, pf = g["c"].shift(1).to_numpy("float64"), g["fac"].shift(1).to_numpy("float64")
        h, f, dv = P["h"].to_numpy("float64"), P["fac"].to_numpy("float64"), P["dv"].to_numpy("float64")
        lastf = g["fac"].transform("last").to_numpy("float64")
        later = np.abs(lastf / f - 1) > 0.02
        with np.errstate(all="ignore"):
            x = h / pc
            rh, rp = np.round(h * f, 4), np.round(pc * pf, 4)                         # the prices as traded
        same = np.abs(f / pf - 1) < 1e-6
        o = {"rows": int(len(P)), "rows_of_series_with_a_later_split": int(later.sum())}
        for line in (1.30, 1.15):
            near_ = np.isfinite(x) & (np.abs(x - line) < 2e-6) & (dv >= 50000)
            exact = same & (np.abs(rh - np.round(line * rp, 6)) < 5e-7) & (dv >= 50000)
            o[str(line)] = {"days_within_two_millionths": int(near_.sum()), "counted_as_reached": int((near_ & (x - 1 >= line - 1)).sum()), "counted_as_missed": int((near_ & ~(x - 1 >= line - 1)).sum()),
                            "of_series_with_a_later_split": int((near_ & later).sum()), "exactly_on_the_line_as_traded": int(exact.sum()), "of_them_counted_as_missed": int((exact & ~(x - 1 >= line - 1)).sum()),
                            "days_at_or_over_the_line": int((np.isfinite(x) & (x - 1 >= line - 1) & (dv >= 50000)).sum())}
        H["ties_at_the_lines"] = o
        del P
    except Exception as e:
        ERR["hyp_ties"] = repr(e)[:300]
    # FINRA's own lines: the lag of publication, and the change across a split
    try:
        SI = read("v11r/stage1/records/short_interest.parquet", ["stock_id", "available_at", "currentShortPositionQuantity", "previousShortPositionQuantity", "stockSplitFlag", "daysToCoverQuantity", "averageDailyVolumeQuantity", "settlementDate", "revisionFlag", "changePercent"])
        SI["available_at"] = pd.to_datetime(SI["available_at"], errors="coerce")
        SI = SI[(SI["available_at"] <= UNTIL) & (SI["available_at"] >= pd.Timestamp("2023-06-01")) & SI["stock_id"].notna()]
        st_ = pd.to_datetime(SI["settlementDate"], errors="coerce")
        lag = (SI["available_at"] - st_).dt.total_seconds() / 86400
        pos, prev = pd.to_numeric(SI["currentShortPositionQuantity"], errors="coerce"), pd.to_numeric(SI["previousShortPositionQuantity"], errors="coerce")
        SI = SI.assign(pos=pos, prev=prev, st=st_).sort_values(["stock_id", "available_at", "st"]).drop_duplicates(["stock_id", "st"], keep="first")
        mine = SI.groupby("stock_id")["pos"].shift(1)
        flag = SI["stockSplitFlag"].astype(str).str.strip().str.upper().isin(["Y", "S", "TRUE", "1"])
        with np.errstate(all="ignore"):
            a_, b_ = (SI["pos"] / mine - 1).to_numpy("float64"), (SI["pos"] / SI["prev"] - 1).to_numpy("float64")
        both = np.isfinite(a_) & np.isfinite(b_)
        dtc_ = pd.to_numeric(SI["daysToCoverQuantity"], errors="coerce").to_numpy("float64")
        H["short_interest_lines"] = {"lines": int(len(SI)), "lag_days_median": float(np.nanmedian(lag)), "lag_days_min": float(np.nanmin(lag)), "lag_days_p01": float(np.nanquantile(lag.dropna(), 0.01)), "lag_under_5_days": int((lag < 5).sum()),
                                     "split_flag_values": {str(k): int(v) for k, v in SI["stockSplitFlag"].astype(str).value_counts().items()}, "revision_flag_values": {str(k): int(v) for k, v in SI["revisionFlag"].astype(str).value_counts().items()},
                                     "flagged_lines": int(flag.sum()), "change_by_the_line_before_differs_from_FINRAs_by_0_3": int((both & (np.abs(a_ - b_) > 0.3)).sum()), "of_them_flagged": int((both & (np.abs(a_ - b_) > 0.3) & flag.to_numpy()).sum()),
                                     "both_changes_known": int(both.sum()), "days_to_cover_over_30": int((dtc_ > 30).sum()), "days_to_cover_at_999": int((dtc_ >= 999).sum()), "days_to_cover_negative": int((dtc_ < 0).sum()),
                                     "days_to_cover_known": int(np.isfinite(dtc_).sum())}
        del SI
    except Exception as e:
        ERR["hyp_si_lines"] = repr(e)[:300]
    # supply calendar: items without a time of publication
    try:
        sc = read("v11r/stage2/supply_calendar.parquet")
        H["supply_calendar_columns"] = list(sc.columns)
        ea = read("v11r/stage2/events.parquet", ["event_id", "available_at"]).groupby("event_id")["available_at"].min()
        k = sc[sc["item"].isin(["shelf", "ATM program", "equity line"])]
        pub = pd.to_datetime(k["event_id"].map(ea))
        st = pd.to_datetime(k["start"])
        H["supply_open"] = {"items": int(len(k)), "without_a_time_of_publication": int(pub.isna().sum()), "start_before_publication_day": int((st.dt.normalize() < pub.dt.normalize()).sum()),
                            "start_over_30_days_before_publication": int(((pub - st).dt.days > 30).sum()), "kinds": {str(a): int(b) for a, b in k["item"].value_counts().items()}}
    except Exception as e:
        ERR["hyp_supply"] = repr(e)[:300]
    # float against the shares there are
    try:
        F5 = read("v11c/stage5/scores_daily.parquet", ["stock_id", "date", "float", "float_basis"], [("date", "<=", UNTIL), ("date", ">=", FIRST)])
        F5["date"], F5["stock"] = day(F5["date"]), F5["stock_id"].astype(str)
        Us = read("v11r/stage1/universe_daily.parquet", ["stock_id", "date", "shares"], [("date", "<=", UNTIL), ("date", ">=", FIRST)])
        Us["date"], Us["stock"] = day(Us["date"]), Us["stock_id"].astype(str)
        j = F5.drop(columns="stock_id").merge(Us.sort_values("shares").drop_duplicates(["stock", "date"], keep="last")[["stock", "date", "shares"]], on=["stock", "date"], how="left").merge(u, on=["stock", "date"], how="inner")
        j = j[j["u60"]]
        est = j["float_basis"].isin(["estimated", "cover-page estimate"]).to_numpy()
        fl, sh = j["float"].to_numpy("float64"), j["shares"].to_numpy("float64")
        j = j.sort_values(["stock", "date"])
        with np.errstate(all="ignore"):
            st = np.abs(np.log(j["float"] / j.groupby("stock")["float"].shift(1)).to_numpy("float64"))
        H["float"] = {"rows_under_60M": int(len(j)), "basis": {str(a): int(b) for a, b in j["float_basis"].astype(str).value_counts().items()}, "estimated_known": int((est & np.isfinite(fl)).sum()),
                      "float_over_shares_by_2_per_cent": int((est & (fl > 1.02 * sh)).sum()), "float_over_twice_the_shares": int((est & (fl > 2 * sh)).sum()), "float_under_a_hundredth_of_the_shares": int((est & (fl < 0.01 * sh)).sum()),
                      "float_equal_to_shares": int((est & np.isclose(fl, sh, rtol=1e-6)).sum()), "not_positive": int((est & ~(fl > 0)).sum()), "days_it_changes": share(st[np.isfinite(st)] > 1e-9),
                      "days_it_jumps_by_a_factor_of_two": int((st > 0.69).sum())}
        del F5, Us, j
    except Exception as e:
        ERR["hyp_float"] = repr(e)[:300]
    RES["hyp"] = H


# ------------------------------------------------------------------ a sample made again
def series_of(P, sid, until):
    d = P[(P["sid"] == sid) & (P["date"] <= until)].sort_values("date").drop_duplicates("date", keep="last")
    return {k: d[k].to_numpy("float64") for k in ("o", "h", "l", "c", "v", "n", "dv", "raw_c", "fac")} | {"date": d["date"].to_numpy()}


def forty(b, i, uni):
    """amendment 72's 40 inputs at row i of one price series, by the register's words, in plain loops"""
    o, h, l, c, v, dv, n = (b[k] for k in ("o", "h", "l", "c", "v", "dv", "n"))
    nan, out = float("nan"), {}
    pc = lambda j: c[j - 1] if j >= 1 else nan
    run = lambda j, line: j >= 1 and (h[j] / c[j - 1] - 1 >= line) and dv[j] >= 50000
    for w in (20, 60, 250):
        out["runner_c%d" % w] = float(sum(run(j, 0.3) for j in range(max(i - w + 1, 0), i + 1)))
    out["big_c20"] = float(sum(run(j, 0.15) for j in range(max(i - 19, 0), i + 1)))
    last = next((j for j in range(i, -1, -1) if run(j, 0.3)), None)
    out["sess_since_run"] = 250.0 if last is None else float(min(i - last, 250))
    out["fade_run"] = nan if last is None else c[last] / h[last]

    def before(x, w, f, need):
        a = x[max(i - w, 0):i]
        a = a[np.isfinite(a)]
        return f(a) if len(a) >= need else nan
    rng = np.full(len(c), nan)
    rng[1:] = (h[1:] - l[1:]) / c[:-1]
    ret = np.full(len(c), nan)
    ret[1:] = c[1:] / c[:-1] - 1
    vm, dm, rm = before(v, 20, np.median, 5), before(dv, 20, np.median, 5), before(rng, 250, np.mean, 20)
    out["relvol"] = v[i] / vm if vm else nan
    out["relDV"] = dv[i] / dm if dm else nan
    out["rng_z"] = rng[i] / rm if rm else nan
    out["own_rng250"] = rm
    out["gap"], out["ret1"], out["rng"] = o[i] / pc(i) - 1, ret[i], rng[i]
    out["cpos"] = (c[i] - l[i]) / (h[i] - l[i]) if h[i] != l[i] else nan
    out["up3"] = float(sum(ret[j] > 0 for j in range(i - 2, i + 1))) if i >= 2 else nan
    a = ret[i - 4:i + 1] if i >= 4 else np.array([nan])
    out["max_ret5"] = float(a.max()) if np.isfinite(a).all() else nan

    def here(x, w, f, need):
        a = x[max(i - w + 1, 0):i + 1]
        a = a[np.isfinite(a)]
        return f(a) if len(a) >= need else nan
    for name, x in (("v5_50", v), ("rng5_50", rng), ("dv_5_50", dv)):
        den = here(x, 50, np.mean, 20)
        out[name] = here(x, 5, np.mean, 3) / den if den and np.isfinite(den) else nan
    hi, lo = here(h, 20, np.max, 5), here(l, 20, np.min, 5)
    out["near_hi20"] = c[i] / hi
    out["pos_rng20"] = (c[i] - lo) / (hi - lo) if hi != lo else nan
    out["hl_up5"] = float(sum(j >= 1 and l[j] > l[j - 1] for j in range(i - 4, i + 1))) if i >= 4 else nan
    out["dn_streak"] = float(sum(j >= 1 and c[j] < c[j - 1] for j in range(i - 4, i + 1))) if i >= 4 else nan
    for k in (5, 10, 20, 60):
        out["ret%d" % k] = c[i] / c[i - k] - 1 if i >= k else nan
    tr = ((n > 0) & (v > 0)).astype(float)
    out["zero20"] = 1 - here(tr, 20, np.mean, 5)
    out["trd20"] = here(tr, 20, np.sum, 5)
    out["vol20d"] = here(ret, 20, lambda a: np.std(a, ddof=1), 10)
    out["off_high"] = c[i] / here(h, 252, np.max, 20)
    out["lndv0"] = np.log1p(dv[i])
    out["hist_n"] = float(min(tr[:i + 1].sum(), 250))
    px, dv20, sh, mc = (uni.get(k, nan) for k in ("close", "dv20", "shares", "mcap"))
    own = here(dv, 20, np.mean, 10)
    d20 = dv20 if np.isfinite(dv20) else own
    out["lpx"] = np.log(max(px, 1e-4)) if np.isfinite(px) else nan
    out["ldv20"] = np.log1p(d20)
    out["lmcap"] = np.log(mc) if mc > 0 else nan
    out["mcap_known"] = float(np.isfinite(mc))
    out["lshares"] = np.log(sh) if sh > 0 else nan
    out["turnover"] = dv[i] / mc if mc > 0 else nan
    out["sub10c"] = float(px < 0.10) if np.isfinite(px) else 0.0
    return out


def card_bars(b, i, month, shares):
    """the night card's bar features at the traded bar i of a series of TRADED bars, by the register's words"""
    h, l, c, w, rc = (b[k] for k in ("h", "l", "c", "v", "raw_c"))
    nan, out = float("nan"), {}
    if i >= 19:
        k = 0
        for j in range(i - 9, i + 1):
            low = l[j - 10:j].min()
            k += (l[j] < low) and (c[j] >= low)
        out["xg_failed_lows10"] = float(k)
        r = (h - l) / c
        out["xg_range_squeeze"] = r[i - 4:i + 1].mean() / r[i - 19:i + 1].mean() if r[i - 19:i + 1].mean() > 0 else nan
    if i >= 10:
        s = np.abs(np.diff(c[i - 10:i + 1])).sum()
        out["stair10"] = (c[i] - c[i - 10]) / s if s > 0 else 0.0
    if i >= 20:
        s = np.abs(np.diff(c[i - 20:i + 1])).sum()
        out["stair20"] = (c[i] - c[i - 20]) / s if s > 0 else 0.0
        out["ssr_days20"] = float(sum(l[j] <= 0.9 * c[j - 1] * (1 + 1e-6) for j in range(i - 19, i + 1)))
    if i >= 60:
        s = np.abs(np.diff(c[i - 60:i + 1])).sum()
        out["stair60"] = (c[i] - c[i - 60]) / s if s > 0 else 0.0
    if i >= 62:
        out["xg_volume_climax"] = max(w[j] / w[j - 60:j].max() for j in range(i - 2, i + 1))
    if i >= 2:
        out["xg_weak_close3"] = float(np.mean([(h[j] - c[j]) / (h[j] - l[j]) if h[j] > l[j] else 0.5 for j in range(i - 2, i + 1)]))
    if i >= 1:
        out["ssr_active"] = float(l[i] <= 0.9 * c[i - 1] * (1 + 1e-6))
    r = round(rc[i], 4)
    out["band_tier"] = 1.0 if r > 3 else (2.0 if r >= 0.75 else 3.0)
    out["band_width"] = 0.10 if r > 3 else (0.20 if r >= 0.75 else min(0.15 / r, 0.75))
    out["ten_cent"] = float(r <= 0.10)
    out["short_margin"] = max(2.5 / r, 1.0) if r < 5 else max(5.0 / r, 0.30)
    out["tax_window"] = 1.0 if month >= 11 else (2.0 if month == 1 else 0.0)
    d = c * w
    if i >= 59:
        out["dollar_trend"] = np.median(d[i - 9:i + 1]) / np.median(d[i - 59:i + 1])
    if i >= 24:
        burst = max(w[j] / w[j - 20:j].mean() for j in range(i - 4, i + 1))
        out["volume_burst"] = float(burst >= 5 and c[i] / c[i - 5] - 1 >= 0.30 - 1e-6)
    if shares and shares > 0 and i >= 4:
        out["turn5_shares"] = w[i - 4:i + 1].sum() * (c[i] / rc[i]) / shares
        if i >= 19:
            out["turn20_shares"] = w[i - 19:i + 1].sum() * (c[i] / rc[i]) / shares
    yr = pd.DatetimeIndex(b["date"]).year.to_numpy()
    y = pd.Timestamp(b["date"][i]).year - (month == 1)
    k = (yr == y) & (np.arange(len(c)) <= i)
    if k.sum() >= 20:
        out["tax_gap"] = c[i] / ((c[k] * w[k]).sum() / w[k].sum()) - 1
    return out


def pool_grid(b, cal, t):
    """the night pool's price features at session t on the session grid (a session without a trade is a hole), by the register's words"""
    ix = np.searchsorted(cal, b["date"])
    C, Hh, L, R = (np.full(len(cal), np.nan) for _ in range(4))
    C[ix], Hh[ix], L[ix], R[ix] = b["c"], b["h"], b["l"], b["raw_c"]
    nan, out = float("nan"), {}
    if not np.isfinite(C[t]):
        return out
    for k in (5, 20, 60):
        out["ret%d" % k] = C[t] / C[t - k] - 1 if t >= k else nan
    ret = np.full(len(cal), nan)
    ret[1:] = C[1:] / C[:-1] - 1
    a = ret[t - 19:t + 1]
    out["vol20"] = float(np.std(a, ddof=1)) if t >= 20 and np.isfinite(a).all() else nan
    up = np.full(len(cal), nan)
    up[1:] = Hh[1:] / C[:-1] - 1
    a = up[max(t - 59, 0):t + 1]
    out["maxup60"] = float(np.nanmax(a)) if np.isfinite(a).sum() >= 20 else nan
    a = Hh[max(t - 249, 0):t + 1]
    out["off_high"] = C[t] / np.nanmax(a) - 1 if np.isfinite(a).sum() >= 20 else nan
    hh, ll = Hh[max(t - 251, 0):t + 1], L[max(t - 251, 0):t + 1]
    if np.isfinite(hh).sum() >= 20:
        out["pos52"] = (C[t] - np.nanmin(ll)) / (np.nanmax(hh) - np.nanmin(ll)) if np.nanmax(hh) > np.nanmin(ll) else nan
    a = C[t - 49:t + 1]
    out["d_sma50"] = C[t] / a.mean() - 1 if t >= 49 and np.isfinite(a).all() else nan
    out["lpx"] = np.log(max(R[t], 0.01))
    first = ix[0]
    if t - first + 1 >= 20:
        out["n30_250"] = float(np.nansum((up[max(t - 249, 0):t + 1] + 1) >= 1.30))
    return out


def part_rebuild():
    sp, sf = spine()
    S = split_table()
    U = read("v11r/stage1/universe_daily.parquet", ["stock_id", "sid", "date", "close", "dv20", "shares", "mcap", "sec_type", "is_dup", "spac_shell"], [("date", "<=", UNTIL), ("date", ">=", pd.Timestamp("2023-06-01"))])
    U["date"], U["stock"] = day(U["date"]), U["stock_id"].astype(str)
    pool = sp[(sp["mcap"] < 60e6) & (sp["date"] >= pd.Timestamp("2024-02-01")) & (sp["date"] <= LAST)]
    a = pool.sample(n=300, random_state=SEED)
    sids_split = set(S.loc[S["eff"] >= pd.Timestamp("2024-01-01"), "sid"].astype(str))
    b_ = pool[pool["sid"].astype(str).isin(sids_split)]
    ev = S.assign(sid=S["sid"].astype(str))[["sid", "eff"]].sort_values("eff")
    x = pd.merge_asof(b_[["sid", "date"]].assign(sid=b_["sid"].astype(str)).reset_index().sort_values("date"), ev, left_on="date", right_on="eff", by="sid", direction="nearest", tolerance=pd.Timedelta(days=30)).set_index("index")
    near = b_.loc[x.index[x["eff"].notna()]]
    near = near.sample(n=min(120, len(near)), random_state=SEED)
    sam = pd.concat([a.assign(group="random"), near.assign(group="near a split")]).drop_duplicates(["stock", "date"]).reset_index(drop=True)
    # the series the stock stood under that evening, by the universe file (of two lines the last)
    Uc = U[(U["sec_type"] == "common") & ~U["is_dup"].fillna(False).astype(bool) & ~U["spac_shell"].fillna(False).astype(bool)]
    line = Uc.drop_duplicates(["stock", "date"], keep="last").set_index(["stock", "date"])
    k = pd.MultiIndex.from_frame(sam[["stock", "date"]])
    sam["sid_u"] = line["sid"].reindex(k).to_numpy()
    sam["sid_same"] = sam["sid_u"].astype(str) == sam["sid"].astype(str)
    use = sam["sid_u"].where(sam["sid_u"].notna(), sam["sid"])
    sam["sid_use"] = use
    P = read("v11r/stage1/prices_daily.parquet", ["sid", "date", "o", "h", "l", "c", "v", "n", "dv", "raw_c", "fac"], [("sid", "in", sorted(set(use.dropna())))])
    P["date"] = day(P["date"])
    P = P[P["date"] <= UNTIL]
    calP = read("v11r/stage1/prices_daily.parquet", ["date", "n", "v"], [("date", ">=", pd.Timestamp("2022-01-01")), ("date", "<=", UNTIL)])
    calP["date"] = day(calP["date"])
    cnt = calP.loc[(calP["n"] > 0) & (calP["v"] > 0), "date"].value_counts()
    cal = np.sort(cnt.index[cnt >= 0.2 * cnt.median()].to_numpy())
    del calP
    try:
        U11 = read("v11/stage1/universe_daily.parquet", ["stock_id", "sid", "date", "close", "dv20", "shares", "mcap"], [("date", "<=", UNTIL), ("date", ">=", pd.Timestamp("2023-12-01")), ("sid", "in", sorted(set(use.dropna())))])
        U11["date"] = day(U11["date"])
        l11 = U11.drop_duplicates(["sid", "date"], keep="last").set_index(["sid", "date"])
    except Exception as e:
        ERR["rebuild_v11"] = repr(e)[:200]
        l11 = None
    lr = Uc.drop_duplicates(["sid", "date"], keep="last").set_index(["sid", "date"])
    c, cf = card()
    ck = c.set_index(["stock", "date"])
    w, wf = wave()
    wk = w.set_index(["stock", "date"])
    made = []
    for r in sam.itertuples():
        sid, t = r.sid_use, pd.Timestamp(r.date)
        b = series_of(P, sid, t)
        if not len(b["c"]) or pd.Timestamp(b["date"][-1]) != t:
            made.append({"row": r.Index, "why": "no price row that evening"})
            continue
        i = len(b["c"]) - 1
        g = lambda L_: {} if L_ is None or (sid, t) not in L_.index else {k_: float(L_.loc[(sid, t), k_]) for k_ in ("close", "dv20", "shares", "mcap")}
        u_r, u_11 = g(lr), g(l11)
        f_r = forty(b, i, u_r)
        f_11 = forty(b, i, u_11) if u_11 else {}
        tr = (b["n"] > 0) & (b["v"] > 0)
        bt = {k_: v_[tr] for k_, v_ in b.items()}
        o = {"row": r.Index, "group": r.group, "same_series": bool(r.sid_same), "A": f_r, "A_v11": {k_: f_11.get(k_) for k_ in ("lpx", "ldv20", "lmcap", "mcap_known", "lshares", "turnover", "sub10c")} if f_11 else {}}
        if tr[-1] and tr.sum():
            o["C"] = card_bars(bt, int(tr.sum()) - 1, t.month, u_r.get("shares"))
            o["C"].update({"t_" + k_: f_r[k_] for k_ in ("runner_c20", "runner_c60", "runner_c250", "big_c20", "sess_since_run", "fade_run", "relvol", "relDV", "rng_z", "own_rng250", "gap", "cpos", "ret1", "up3", "rng")})
            o["C"]["t_ret1_pos_run"] = f_r["max_ret5"]
            ti = int(np.searchsorted(cal, np.datetime64(t)))
            if ti < len(cal) and cal[ti] == np.datetime64(t) and np.isin(bt["date"], cal).all():
                o["C"].update(pool_grid(bt, cal, ti))
        o["W"] = {"pt_sub_dollar": float(r.close < 1) if r.close > 0 else None, "pt_tiny_value": float(r.mcap < 1e7), "ssr_tomorrow": o.get("C", {}).get("ssr_active")}
        made.append(o)
    # compare
    res, rows = {}, []
    stored = {"A": sam, "C": None, "W": None}
    for o in made:
        if "A" not in o:
            continue
        r = sam.loc[o["row"]]
        key = (r["stock"], r["date"])
        for tab, src_, names in (("A", r, sf), ("A_v11", r, sf), ("C", ck.loc[key] if key in ck.index else None, cf), ("W", wk.loc[key] if key in wk.index else None, wf)):
            if src_ is None:
                continue
            for f, mine in o.get(tab, {}).items():
                if f not in names or mine is None:
                    continue
                st = float(src_[f])
                e = res.setdefault(tab + "." + f, {"rows": 0, "both_known": 0, "equal": 0, "differ": 0, "stored_only": 0, "mine_only": 0, "both_missing": 0, "differ_near_a_split": 0, "differ_other_series": 0, "largest": 0.0, "examples": []})
                e["rows"] += 1
                a_, b__ = np.isfinite(st), np.isfinite(mine)
                if a_ and b__:
                    e["both_known"] += 1
                    same = abs(st - mine) <= 2e-4 * max(1.0, abs(st))
                    e["equal" if same else "differ"] += 1
                    if not same:
                        e["differ_near_a_split"] += o["group"] == "near a split"
                        e["differ_other_series"] += not o["same_series"]
                        e["largest"] = max(e["largest"], abs(st - mine))
                        if len(e["examples"]) < 6:
                            e["examples"].append([st, float(mine), o["group"], bool(o["same_series"])])
                elif a_:
                    e["stored_only"] += 1
                elif b__:
                    e["mine_only"] += 1
                else:
                    e["both_missing"] += 1
    RES["rebuild"] = {"sample": {"rows": len(sam), "random": int((sam["group"] == "random").sum()), "near_a_split": int((sam["group"] == "near a split").sum()), "other_series_than_the_spine_names": int((~sam["sid_same"]).sum()),
                                 "no_price_row": int(sum("A" not in o for o in made))}, "features": res}


def part_digest():
    """the stored tables in short lines (private, as they are)"""
    g = lambda k: json.loads(json.dumps(RES[k], default=str)) if k in RES else json.load(open(get("%s/%s.json" % (OUT, k))))
    r = lambda x: "" if x is None else ("%.5g" % x if isinstance(x, float) else str(x))
    L = ["table,feature,missing,zero,min,max,median,p01,p99,different,most_common,most_common_share,at_max,at_min,negative,whole,missing_month_low,missing_month_high,step,step_month,first_month_missing,last_month_missing"]
    for t in ("spine", "card", "wave"):
        try:
            d = g("fp_" + t)
        except Exception as e:
            ERR["digest_" + t] = repr(e)[:200]
            continue
        for f, o in d.items():
            mm = o.get("missing_month_range") or [None, None]
            by = list(o.get("months_under_60M", {}).values())
            L.append(",".join([t, f] + [r(o.get(k)) for k in ("missing", "zero", "min", "max", "median", "p01", "p99", "different", "most_common", "most_common_share", "at_max", "at_min", "negative", "whole_numbers")] +
                              [r(mm[0]), r(mm[1]), r(o.get("largest_median_step_in_typical_steps")), r(o.get("month_of_largest_step")), r(by[0][1]) if by else "", r(by[-2][1]) if len(by) > 1 else ""]))
    RES["digest_fp"] = L
    try:
        p = g("pairs")
        RES["digest_pairs"] = {"columns": p["columns"], "rows": p["rows"], "constant_or_empty": p["constant_or_empty"],
                               "twins": ["%s|%s|%s|%s|%s|%s|%s" % (x["a"], x["b"], r(x["pearson"]), r(x["spearman"]), x["both_known"], r(x["equal"]), r(x["missing_together"])) for x in p["twins"]]}
    except Exception as e:
        ERR["digest_pairs"] = repr(e)[:200]
    try:
        b = g("rebuild")
        RES["digest_rebuild"] = {"sample": b["sample"], "features": ["%s|rows %d|both %d|equal %d|differ %d|stored only %d|mine only %d|none %d|near split %d|other series %d|largest %s|%s" % (
            f, e["rows"], e["both_known"], e["equal"], e["differ"], e["stored_only"], e["mine_only"], e["both_missing"], e["differ_near_a_split"], e["differ_other_series"], r(float(e["largest"])),
            ";".join("%s/%s/%s" % (r(float(x[0])), r(float(x[1])), "s" if x[2] != "random" else "r") for x in e["examples"][:4])) for f, e in b["features"].items()]}
    except Exception as e:
        ERR["digest_rebuild"] = repr(e)[:200]


def part_extra():
    """second look at what the fingerprints showed as odd (inputs only)"""
    X = {}
    sp, sf = spine()
    s6 = sp[sp["mcap"] < 60e6].reset_index(drop=True)
    S = split_table()
    S["sid"] = S["sid"].astype(str)
    ev = S[["sid", "eff"]].sort_values("eff")
    r = s6[["sid", "date"]].assign(sid=s6["sid"].astype(str)).reset_index().sort_values("date")
    n_ = pd.merge_asof(r, ev, left_on="date", right_on="eff", by="sid", direction="nearest", tolerance=pd.Timedelta(days=7)).set_index("index").sort_index()
    near = n_["eff"].notna().to_numpy()
    o = {"rows_under_60M": int(len(s6)), "rows_within_7_days_of_a_split_of_the_series": int(near.sum())}
    for f, line in (("ret1", 3.0), ("gap", 3.0), ("rng", 5.0), ("ret5", 10.0), ("ret20", 20.0), ("relvol", 1000.0), ("turnover", 10.0), ("rng_z", 100.0), ("eve_move", 1.0)):
        v = s6[f].to_numpy("float64")
        m = v > line
        o[f] = {"line": line, "rows_over": int(m.sum()), "stocks": int(s6.loc[m, "stock"].nunique()), "of_them_near_a_split": int((m & near).sum()), "months": {str(k): int(n) for k, n in pd.Series(pd.DatetimeIndex(s6.loc[m, "date"]).to_period("M").astype(str)).value_counts().sort_index().items()} if m.sum() < 400 else "many"}
    for f, line in (("ret1", -0.8), ("ret5", -0.9), ("eve_move", -0.5), ("pos_rng20", -1e-6)):
        v = s6[f].to_numpy("float64")
        m = v < line
        o[f + "_low"] = {"line": line, "rows_under": int(m.sum()), "stocks": int(s6.loc[m, "stock"].nunique()), "of_them_near_a_split": int((m & near).sum())}
    ls, lm = s6["lshares"].to_numpy("float64"), s6["lmcap"].to_numpy("float64")
    o["size_tails"] = {"shares_under_100_thousand": int((ls < np.log(1e5)).sum()), "stocks": int(s6.loc[ls < np.log(1e5), "stock"].nunique()), "value_under_300_thousand_dollars": int((lm < np.log(3e5)).sum()),
                       "stocks_value": int(s6.loc[lm < np.log(3e5), "stock"].nunique()), "turnover_over_1": int((s6["turnover"] > 1).sum()), "turnover_over_10": int((s6["turnover"] > 10).sum())}
    X["extremes_of_the_45"] = o
    # the two universe files against each other
    try:
        cols = ["stock_id", "sid", "date", "shares", "mcap", "close", "shares_src", "shares_age"]
        a = read("v11r/stage1/universe_daily.parquet", cols, [("date", ">=", FIRST), ("date", "<=", UNTIL)])
        b = read("v11/stage1/universe_daily.parquet", cols, [("date", ">=", FIRST), ("date", "<=", UNTIL)])
        for d in (a, b):
            d["date"], d["sid"] = day(d["date"]), d["sid"].astype(str)
        a, b = a.drop_duplicates(["sid", "date"], keep="last"), b.drop_duplicates(["sid", "date"], keep="last")
        j = s6[["stock", "sid", "date", "turnover", "lshares"]].assign(sid=s6["sid"].astype(str)).merge(a[["sid", "date", "shares", "mcap", "shares_src", "shares_age"]], on=["sid", "date"], how="left").merge(
            b[["sid", "date", "shares", "mcap", "shares_src", "shares_age"]], on=["sid", "date"], how="left", suffixes=("_r", "_old"))
        with np.errstate(all="ignore"):
            d = np.log(j["shares_old"] / j["shares_r"]).to_numpy("float64")
            used = j["lshares"].to_numpy("float64") - np.log(j["shares_old"].to_numpy("float64"))
        ok = np.isfinite(d)
        mth = pd.DatetimeIndex(j["date"]).to_period("M").astype(str).to_numpy()
        X["two_universe_files"] = {"rows": int(len(j)), "both_counts": int(ok.sum()), "only_the_old": int((j["shares_old"].notna() & j["shares_r"].isna()).sum()), "only_the_new": int((j["shares_old"].isna() & j["shares_r"].notna()).sum()),
                                   "differ_by_5_per_cent": int((ok & (np.abs(d) > 0.05)).sum()), "by_a_factor_of_two": int((ok & (np.abs(d) > 0.69)).sum()), "by_a_factor_of_ten": int((ok & (np.abs(d) > 2.3)).sum()),
                                   "stocks_5_per_cent": int(j.loc[ok & (np.abs(d) > 0.05), "stock"].nunique()), "near_a_split": int((ok & (np.abs(d) > 0.05) & near).sum()), "old_is_larger": int((ok & (d > 0.05)).sum()),
                                   "input_is_the_old_count": share(np.abs(used[np.isfinite(used)]) < 1e-3), "by_month_5_per_cent": pd.Series((ok & (np.abs(d) > 0.05))).groupby(mth).mean().round(4).to_dict(),
                                   "other_side_of_60M": int((ok & ((j["mcap_old"] < 60e6) != (j["mcap_r"] < 60e6))).sum()),
                                   "sources_where_they_differ_new_file": {str(k): int(v) for k, v in j.loc[ok & (np.abs(d) > 0.05), "shares_src_r"].astype(str).value_counts().head(8).items()},
                                   "sources_where_they_differ_old_file": {str(k): int(v) for k, v in j.loc[ok & (np.abs(d) > 0.05), "shares_src_old"].astype(str).value_counts().head(8).items()}}
        age = j["shares_age_r"].to_numpy("float64")
        t = j["turnover"].to_numpy("float64")
        X["age_of_the_share_count"] = {"median_days": float(np.nanmedian(age)), "over_120_days": share(age[np.isfinite(age)] > 120), "over_200_days": share(age[np.isfinite(age)] > 200), "max": float(np.nanmax(age)),
                                       "median_turnover_age_under_60": float(np.nanmedian(t[age < 60])), "median_turnover_age_over_150": float(np.nanmedian(t[age > 150])),
                                       "turnover_over_1_age_under_60": share(t[age < 60] > 1), "turnover_over_1_age_over_150": share(t[age > 150] > 1)}
        del a, b, j
    except Exception as e:
        ERR["extra_universe"] = repr(e)[:300]
    u = u60_of(sp)
    c, cf = card(["n30_250", "t_runner_c250", "off_high", "pos52", "maxup60", "g80_g9", "days_since_rs", "si_float", "sh_chg120", "turn5_shares", "turn20_shares", "fa_mates", "ret60", "h83_h11", "t_sess_since_run", "f85_f4a", "below1_30", "lpx",
                  "si_now_dtc", "deficiency_open", "late365", "fo_late365", "distress365", "fo_distress365", "rs3y", "s84_e1", "supply_open", "t5_supply_or_varprice", "t10_prior_pump_or_rs", "t6_releases_3days20", "rel20", "fo_reports20"])
    c = c.merge(u, on=["stock", "date"], how="left").merge(sp[["stock", "date", "off_high", "ret60", "runner_c250", "hist_n"]].rename(columns={"off_high": "A_off_high", "ret60": "A_ret60"}), on=["stock", "date"], how="left")
    c = c[c["u60"].eq(True)].reset_index(drop=True)
    g = lambda k: c[k].to_numpy("float64")
    full = g("hist_n") >= 250
    both = np.isfinite(g("n30_250")) & np.isfinite(g("t_runner_c250"))
    d1 = g("off_high") + 1 - g("A_off_high")
    d2 = g("ret60") - g("A_ret60")
    X["old_price_layer_against_the_new"] = {"rows_with_both_counts": int(both.sum()), "days_up_30_fewer_than_runner_days": int((both & (g("n30_250") < g("t_runner_c250"))).sum()), "of_them_with_a_full_history": int((both & full & (g("n30_250") < g("t_runner_c250"))).sum()),
                                            "more_by_10_or_more": int((both & (g("n30_250") - g("t_runner_c250") >= 10)).sum()), "equal": int((both & (g("n30_250") == g("t_runner_c250"))).sum()),
                                            "off_high_both": int(np.isfinite(d1).sum()), "off_high_differs_by_0_02": int((np.abs(d1) > 0.02).sum()), "off_high_differs_by_0_2": int((np.abs(d1) > 0.2).sum()),
                                            "off_high_differs_by_0_2_with_a_full_history": int(((np.abs(d1) > 0.2) & full).sum()), "ret60_both": int(np.isfinite(d2).sum()), "ret60_differs_by_0_02": int((np.abs(d2) > 0.02).sum()),
                                            "ret60_differs_by_0_5": int((np.abs(d2) > 0.5).sum()), "ret60_differs_with_a_full_history": int(((np.abs(d2) > 0.02) & full).sum())}
    dd = g("g80_g9") - g("days_since_rs")
    m = (g("g80_g9") < 365) & (g("days_since_rs") < 365)
    X["two_clocks_since_a_reverse_split"] = {"both_under_365": int(m.sum()), "difference": {str(int(k)): int(n) for k, n in zip(*np.unique(dd[m], return_counts=True))} if m.sum() and len(np.unique(dd[m])) < 40 else "many"}
    X["card_tails"] = {"si_float_over_1": int((g("si_float") > 1).sum()), "si_float_over_10": int((g("si_float") > 10).sum()), "sh_chg120_under_minus_5": int((g("sh_chg120") < -5).sum()), "sh_chg120_over_5": int((g("sh_chg120") > 5).sum()),
                       "turn5_over_1": int((g("turn5_shares") > 1).sum()), "turn20_over_20": int((g("turn20_shares") > 20).sum()), "days_to_cover_at_30": int((g("si_now_dtc") >= 30).sum()),
                       "late365_and_fo_late365_agree": share((g("late365") > 0) == (g("fo_late365") > 0)), "late365_only": int(((g("late365") > 0) & (g("fo_late365") == 0)).sum()), "fo_late365_only": int(((g("late365") == 0) & (g("fo_late365") > 0)).sum()),
                       "distress_only_stored": int(((g("distress365") > 0) & (g("fo_distress365") == 0)).sum()), "distress_only_filed": int(((g("distress365") == 0) & (g("fo_distress365") > 0)).sum()),
                       "rs3y_zero_but_a_split_within_365_days": int(((g("rs3y") == 0) & (g("days_since_rs") < 365)).sum()), "rs3y_positive_no_split_365": int(((g("rs3y") > 0) & (g("days_since_rs") == 400)).sum()),
                       "rows_with_a_split_within_365_days": int((g("days_since_rs") < 365).sum()), "supply_open_and_t5_agree": share(g("supply_open")[np.isfinite(g("t5_supply_or_varprice"))] <= g("t5_supply_or_varprice")[np.isfinite(g("t5_supply_or_varprice"))])}
    fm = c.groupby("date")["fa_mates"].agg(["max", "median"])
    X["filing_agent"] = {"largest_group_median_day": float(fm["max"].median()), "median_mates": float(fm["median"].median()), "rows_a_day": float(c.groupby("date").size().median())}
    del c
    w, wf = wave()
    w = w.merge(u, on=["stock", "date"], how="left")
    w = w[w["u60"].eq(True)]
    h = lambda k: w[k].to_numpy("float64") if k in w else np.full(len(w), np.nan)
    X["wave_tails"] = {"deadline_days_known": int(np.isfinite(h("deadline_days")).sum()), "deadline_over_60_days_ago": int((h("deadline_days") < -60).sum()), "deadline_over_a_year_ago": int((h("deadline_days") < -365).sum()),
                       "deadline_ahead": int((h("deadline_days") >= 0).sum()), "sec_deadline_negative": int((h("sec_deadline_days") < 0).sum()), "sec_deadline_at_minus_200": int((h("sec_deadline_days") <= -200).sum()),
                       "exp_report_negative": int((h("exp_report_days") < 0).sum()), "short_volume_share_over_1": int((h("short_volume_share") > 1).sum()), "short_volume_share_at_100": int((h("short_volume_share") >= 100).sum()),
                       "room_atm_positive": int((h("room_atm") > 0).sum()), "room_shelf_positive": int((h("room_shelf") > 0).sum()), "room_resale_positive": int((h("room_resale") > 0).sum()),
                       "up_halts5_over_10": int((h("up_halts5") > 10).sum()), "rs_days_since_zero": int((h("rs_days_since") == 0).sum()), "pt_rs120_ones": int((h("pt_rs120") == 1).sum()), "c_rs_short_ones": int((h("c_rs_short") == 1).sum()),
                       "c_squeeze_setup_ones": int((h("c_squeeze_setup") == 1).sum()), "ftd_shares_at_1": int((h("ftd_shares") >= 1).sum()), "h83_h9_over_1": int((h("h83_h9") > 1).sum()),
                       "filer_agent_ring_between_0_and_1": int(((h("filer_agent_ring") > 0) & (h("filer_agent_ring") < 1)).sum())}
    # bars that cannot be: 2024 to mid 2025
    try:
        P = read("v11r/stage1/prices_daily.parquet", ["sid", "date", "o", "h", "l", "c", "v", "n", "dv", "raw_c", "fac"], [("date", ">=", pd.Timestamp("2023-12-01")), ("date", "<=", UNTIL)])
        P["date"] = day(P["date"])
        P = P.sort_values(["sid", "date"])
        tr = ((P["n"] > 0) & (P["v"] > 0)).to_numpy()
        pc = P.groupby("sid", sort=False)["c"].shift(1).to_numpy("float64")
        pf = P.groupby("sid", sort=False)["fac"].shift(1).to_numpy("float64")
        pdte = P.groupby("sid", sort=False)["date"].shift(1)
        gapdays = (P["date"] - pdte).dt.days.to_numpy("float64")
        o_, h_, l_, c_ = (P[k].to_numpy("float64") for k in ("o", "h", "l", "c"))
        with np.errstate(all="ignore"):
            r1 = c_ / pc - 1
            fstep = np.abs(np.log(P["fac"].to_numpy("float64") / pf)) > 0.02
        big = r1 > 3
        X["bars"] = {"rows": int(len(P)), "traded": int(tr.sum()), "close_over_high": int((tr & (c_ > h_ * (1 + 1e-6))).sum()), "close_under_low": int((tr & (c_ < l_ * (1 - 1e-6))).sum()), "open_outside": int((tr & ((o_ > h_ * (1 + 1e-6)) | (o_ < l_ * (1 - 1e-6)))).sum()),
                     "high_under_low": int((h_ < l_).sum()), "not_traded_rows": int((~tr).sum()), "not_traded_with_a_range": int((~tr & (h_ > l_)).sum()), "not_traded_close_differs_from_the_close_before": int((~tr & np.isfinite(pc) & (np.abs(c_ / pc - 1) > 1e-6)).sum()),
                     "days_up_over_300_per_cent": int(big.sum()), "of_them_on_a_day_the_factor_steps": int((big & fstep).sum()), "of_them_after_a_gap_of_over_10_days": int((big & (gapdays > 10)).sum()),
                     "of_them_with_under_50000_dollars": int((big & (P["dv"].to_numpy("float64") < 50000)).sum()), "gap_between_rows_over_5_days": int((gapdays > 5).sum()), "gap_over_30_days": int((gapdays > 30).sum()),
                     "dollars_missing": int(P["dv"].isna().sum()), "dollars_zero_though_traded": int((tr & ~(P["dv"] > 0).to_numpy()).sum())}
    except Exception as e:
        ERR["extra_bars"] = repr(e)[:300]
    RES["extra"] = X


def blocks_again(b, i):
    """some columns of the merged blocks (amendments 82, 83, 85) and thin air at the traded bar i of a series of TRADED bars, by the register's words. A name with # is a second reading of the same words"""
    h, l, c, w = (b[k] for k in ("h", "l", "c", "v"))
    nan, out = float("nan"), {}
    k = 0
    while k < 10 and i - k >= 1 and c[i - k] < c[i - k - 1]:
        k += 1
    out["r82_r10"] = float(k)
    k = 0
    while k < 10 and i - k >= 1 and c[i - k] > c[i - k - 1]:
        k += 1
    out["r82_r11"] = float(k)
    if i >= 19:
        out["r82_r12"], out["r82_r13"] = c[i] / l[i - 19:i + 1].min() - 1, c[i] / h[i - 19:i + 1].max() - 1
    if i >= 10:
        out["f85_f5e"] = c[i] / c[i - 10] - 1
    if i >= 30:
        out["f85_f5a"] = c[i] / c[i - 30] - 1
        out["f85_f5b"] = float(np.mean(c[i - 29:i + 1] < c[i - 30:i]))
    d = c * w
    if i >= 79:
        out["f85_f3"] = np.median(d[i - 19:i + 1]) / np.median(d[i - 79:i - 19])
    ret = np.full(len(c), nan)
    ret[1:] = c[1:] / c[:-1] - 1
    if i >= 60:
        out["f85_f5c"] = np.std(ret[i - 19:i + 1], ddof=1) / np.std(ret[i - 59:i + 1], ddof=1)
    up = np.full(len(c), nan)
    up[1:] = h[1:] / c[:-1] - 1
    j = [x for x in range(max(i - 249, 1), i + 1) if up[x] >= 0.5 - 1e-9]
    if i >= 1:
        out["f85_f4a"] = float(i - j[-1]) if j else 250.0
        if j:
            out["f85_f4b"] = 1 - c[i] / h[j[-1]]
    for n, f in ((60, "thin_air60"), (250, "thin_air250")):
        if i >= n - 1:
            H, L_, W = h[i - n + 1:i + 1], l[i - n + 1:i + 1], w[i - n + 1:i + 1]
            with np.errstate(all="ignore"):
                part = np.where(H > L_, np.clip((H - c[i]) / (H - L_), 0, 1), (H > c[i]) * 1.0)
            out[f] = float((part * W).sum() / W.sum())
    if i >= 249:
        x = c[i - 249:i + 1]
        out["h83_h11"], out["h83_h12"] = c[i] / x.max() - 1, c[i] / x.min() - 1
        out["h83_h14"], out["h83_h14#first"] = float(249 - (len(x) - 1 - np.argmax(x[::-1]))), float(249 - np.argmax(x))
        out["h83_h15"], out["h83_h15#first"] = float(249 - (len(x) - 1 - np.argmin(x[::-1]))), float(249 - np.argmin(x))
        out["h83_h7"], out["h83_h8"] = float(c[i] >= x.max()), float(c[i] <= x.min())
    for n, hi, lo in ((20, "h83_h1", "h83_h4"), (60, "h83_h2", "h83_h5")):
        if i >= n + 19:
            a_ = b_ = a2 = b2 = 0
            for t in range(i - 19, i + 1):
                a_ += c[t] > c[t - n + 1:t].max(); b_ += c[t] < c[t - n + 1:t].min()
                a2 += c[t] >= c[t - n + 1:t + 1].max(); b2 += c[t] <= c[t - n + 1:t + 1].min()
            out[hi], out[lo], out[hi + "#ties"], out[lo + "#ties"] = float(a_), float(b_), float(a2), float(b2)
    return out


def part_rebuild2():
    """a second sample: columns of the merged blocks, the filing index, the accounts and FINRA's lines, made again by the register's words"""
    sp, sf = spine()
    U = read("v11r/stage1/universe_daily.parquet", ["stock_id", "sid", "date", "close", "shares", "mcap", "cik", "sec_type", "is_dup", "spac_shell"], [("date", "<=", UNTIL), ("date", ">=", pd.Timestamp("2023-12-01"))])
    U["date"], U["stock"] = day(U["date"]), U["stock_id"].astype(str)
    pool = sp[(sp["mcap"] < 60e6) & (sp["date"] >= pd.Timestamp("2024-02-01")) & (sp["date"] <= LAST)]
    sam = pool.sample(n=320, random_state=SEED + 1).reset_index(drop=True)
    Uc = U[(U["sec_type"] == "common") & ~U["is_dup"].fillna(False).astype(bool) & ~U["spac_shell"].fillna(False).astype(bool)]
    line = Uc.drop_duplicates(["stock", "date"], keep="last").set_index(["stock", "date"])
    k = pd.MultiIndex.from_frame(sam[["stock", "date"]])
    sam["sid_use"] = pd.Series(line["sid"].reindex(k).to_numpy()).where(lambda x: x.notna(), sam["sid"]).to_numpy()
    sam["cik"], sam["shares"], sam["raw"] = pd.to_numeric(pd.Series(line["cik"].reindex(k).to_numpy()), errors="coerce").to_numpy(), line["shares"].reindex(k).to_numpy("float64"), line["close"].reindex(k).to_numpy("float64")
    P = read("v11r/stage1/prices_daily.parquet", ["sid", "date", "o", "h", "l", "c", "v", "n", "dv", "raw_c", "fac"], [("sid", "in", sorted(set(sam["sid_use"].dropna())))])
    P["date"] = day(P["date"])
    P = P[P["date"] <= UNTIL]
    stocks = set(sam["stock"])
    made = {}
    for r in sam.itertuples():
        t = pd.Timestamp(r.date)
        b = series_of(P, r.sid_use, t)
        o = {}
        if len(b["c"]) and pd.Timestamp(b["date"][-1]) == t:
            tr = (b["n"] > 0) & (b["v"] > 0)
            if tr[-1]:
                o.update(blocks_again({k_: v_[tr] for k_, v_ in b.items()}, int(tr.sum()) - 1))
        o["t2_price_under_5"], o["t1_mcap_under_50m"] = float(r.raw < 5) if np.isfinite(r.raw) else None, float(r.mcap < 50e6)
        o["md_weekday"] = float(t.weekday())
        made[r.Index] = o
    cut = (pd.DatetimeIndex(sam["date"]) + pd.Timedelta(hours=20, minutes=40)).to_numpy("datetime64[ns]")
    try:
        F = read("v11r/stage1/records/filings.parquet", ["stock_id", "form", "available_at", "accession", "items"])
        F = F[F["stock_id"].astype(str).isin(stocks)]
        F["available_at"] = pd.to_datetime(F["available_at"], errors="coerce")
        F = F.dropna(subset=["available_at"]).drop_duplicates(["stock_id", "accession"])
        F["form"] = F["form"].astype(str).str.strip().str.upper()
        by = {s_: g_ for s_, g_ in F.groupby(F["stock_id"].astype(str))}
        for r in sam.itertuples():
            g_ = by.get(r.stock)
            if g_ is None:
                continue
            a = g_[g_["available_at"] <= cut[r.Index]]
            if not len(a):
                continue
            n_ = lambda forms, days: float((a["form"].isin(forms) & (a["available_at"] > cut[r.Index] - np.timedelta64(days, "D"))).sum())
            it = lambda items, days: float(((a["form"].isin(["8-K", "8-K/A"])) & a["items"].fillna("").astype(str).map(lambda s_: bool({x.strip() for x in s_.split(",")} & set(items))) & (a["available_at"] > cut[r.Index] - np.timedelta64(days, "D"))).sum())
            made[r.Index].update({"pp_s8_90": float(n_(["S-8"], 90) > 0), "fo_prospectus90": n_(["424B4", "424B5"], 90), "fo_prospectus365": n_(["424B4", "424B5"], 365), "fo_resale90": n_(["424B3"], 90), "fo_shelf90": n_(["S-3", "F-3", "S-3ASR"], 90),
                                  "fo_late365": n_(["NT 10-K", "NT 10-Q", "NT 20-F"], 365), "fo_reports20": n_(["8-K", "8-K/A", "6-K", "6-K/A"], 20), "fo_private90": it(("3.02",), 90), "fo_listing365": it(("3.01",), 365),
                                  "fo_distress365": it(("1.03", "2.04"), 365), "late365": float(n_(["NT 10-K", "NT 10-Q", "NT 20-F"], 365) > 0), "pp_effect_90#by the stored time": float(n_(["EFFECT"], 90) > 0)})
        del F
    except Exception as e:
        ERR["rebuild2_filings"] = repr(e)[:300]
    try:
        A = read("v11r/stage1/fin_facts.parquet", ["cik", "field", "end", "usable_from"])
        A = A[A["field"].isin(["cash", "assets", "assets_cur", "liab", "liab_cur", "equity"])]
        A["cik"], A["end"], A["usable_from"] = pd.to_numeric(A["cik"], errors="coerce"), pd.to_datetime(A["end"], errors="coerce"), pd.to_datetime(A["usable_from"], errors="coerce")
        A = A[A["cik"].isin(set(sam["cik"].dropna())) & (A["end"] < A["usable_from"])]
        for r in sam.itertuples():
            a = A[(A["cik"] == r.cik) & (A["usable_from"] <= pd.Timestamp(r.date)) & (A["end"] >= pd.Timestamp("2000-01-01")) & (A["end"] < pd.Timestamp("2031-01-01"))]
            if len(a):
                age = float((pd.Timestamp(r.date) - a["end"].max()).days)
                made[r.Index].update({"acc_age": age, "acc_stale": float(age >= 135), "acc_days_left": 135 - age})
        del A
    except Exception as e:
        ERR["rebuild2_accounts"] = repr(e)[:300]
    try:
        Q = read("v11r/stage1/fin_quarterly.parquet", ["cik", "end", "usable_from", "runway_q"]).dropna(subset=["runway_q", "usable_from", "end"])
        Q["cik"], Q["end"], Q["usable_from"] = pd.to_numeric(Q["cik"], errors="coerce"), pd.to_datetime(Q["end"], errors="coerce"), pd.to_datetime(Q["usable_from"], errors="coerce")
        Q = Q[Q["cik"].isin(set(sam["cik"].dropna()))]
        for r in sam.itertuples():
            a = Q[(Q["cik"] == r.cik) & (Q["usable_from"] <= pd.Timestamp(r.date))]
            if len(a):
                top = a[a["end"] == a["end"].max()].sort_values("usable_from")
                made[r.Index]["cash_quarters"] = float(np.clip(top["runway_q"].iloc[0], 0, 12))
                made[r.Index]["cash_quarters#latest filing of it"] = float(np.clip(top["runway_q"].iloc[-1], 0, 12))
        del Q
    except Exception as e:
        ERR["rebuild2_cash"] = repr(e)[:300]
    try:
        SI = read("v11r/stage1/records/short_interest.parquet", ["stock_id", "available_at", "currentShortPositionQuantity", "daysToCoverQuantity", "settlementDate"])
        SI = SI[SI["stock_id"].astype(str).isin(stocks)]
        SI["available_at"] = pd.to_datetime(SI["available_at"], errors="coerce")
        SI["pos"], SI["dtc"] = pd.to_numeric(SI["currentShortPositionQuantity"], errors="coerce"), pd.to_numeric(SI["daysToCoverQuantity"], errors="coerce")
        by = {s_: g_.sort_values(["available_at", "pos"]) for s_, g_ in SI.dropna(subset=["available_at", "pos"]).groupby(SI["stock_id"].astype(str))}
        for r in sam.itertuples():
            g_ = by.get(r.stock)
            if g_ is None:
                continue
            a = g_[g_["available_at"] <= cut[r.Index]]
            if len(a) and (cut[r.Index] - a["available_at"].iloc[-1].to_datetime64()) / np.timedelta64(1, "D") <= 45:
                x = a.iloc[-1]
                made[r.Index].update({"si_now_dtc": float(np.clip(x["dtc"], 0, 30)), "dtc": float(np.clip(x["dtc"], 0, 30))})
                if r.shares > 0:
                    made[r.Index].update({"si_now_sh": float(np.clip(x["pos"] / r.shares, 0, 1)), "si_sh": float(np.clip(x["pos"] / r.shares, 0, 1))})
        del SI
    except Exception as e:
        ERR["rebuild2_short"] = repr(e)[:300]
    c, cf = card()
    ck = c.set_index(["stock", "date"])
    w, wf = wave()
    wk = w.set_index(["stock", "date"])
    res = {}
    for idx, o in made.items():
        r = sam.loc[idx]
        key = (r["stock"], r["date"])
        for f, mine in o.items():
            base = f.split("#")[0]
            src_ = ck if base in cf else (wk if base in wf else None)
            if src_ is None or key not in src_.index or mine is None:
                continue
            st = float(src_.loc[key, base])
            e = res.setdefault(f, {"rows": 0, "both_known": 0, "equal": 0, "differ": 0, "stored_only": 0, "mine_only": 0, "both_missing": 0, "differ_near_a_split": 0, "differ_other_series": 0, "largest": 0.0, "examples": []})
            e["rows"] += 1
            a_, b__ = np.isfinite(st), np.isfinite(mine)
            if a_ and b__:
                e["both_known"] += 1
                same = abs(st - mine) <= 2e-4 * max(1.0, abs(st))
                e["equal" if same else "differ"] += 1
                if not same:
                    e["largest"] = max(e["largest"], abs(st - mine))
                    if len(e["examples"]) < 6:
                        e["examples"].append([st, float(mine), "random", True])
            elif a_:
                e["stored_only"] += 1
            elif b__:
                e["mine_only"] += 1
            else:
                e["both_missing"] += 1
    RES["rebuild2"] = {"sample": {"rows": len(sam)}, "features": res}
    r_ = lambda x: "" if x is None else ("%.5g" % x if isinstance(x, float) else str(x))
    RES["digest_rebuild2"] = ["%s|rows %d|both %d|equal %d|differ %d|stored only %d|mine only %d|none %d|largest %s|%s" % (f, e["rows"], e["both_known"], e["equal"], e["differ"], e["stored_only"], e["mine_only"], e["both_missing"], r_(float(e["largest"])),
                              ";".join("%s/%s" % (r_(float(x[0])), r_(float(x[1]))) for x in e["examples"][:5])) for f, e in res.items()]


PARTS = {"src": part_src, "extra": part_extra, "rebuildb": part_rebuild2, "fp": part_fp, "pairs": part_pairs, "hyp": part_hyp, "rebuild": part_rebuild, "digest": part_digest}


def store(tag):
    """one commit; none at night; waits out the hours kept for the live jobs"""
    while TOKEN:
        now = dt.datetime.now(dt.timezone.utc)
        m = now.hour * 60 + now.minute
        if m >= 1410 or m < 450:
            print("NIGHT no commit", flush=True)
            return False
        if 810 <= m < 932:
            time.sleep(60)
            continue
        try:                                                                    # at most 10 commits of this folder an hour: wait while 9 stand in the last hour
            import urllib.request
            with urllib.request.urlopen(urllib.request.Request("https://huggingface.co/api/datasets/%s/commits/main?limit=100" % REPO, headers={"Authorization": "Bearer " + TOKEN}), timeout=60) as r_:
                new = json.load(r_)
            mine = [c for c in new if (now - dt.datetime.fromisoformat(c["date"].replace("Z", "+00:00"))).total_seconds() < 3660]      # all auditors share the hour: at most 4, so wait while 3 stand
            if len(mine) >= 3:
                time.sleep(60)
                continue
        except Exception:
            time.sleep(30)
        break
    d = os.environ.get("DET_OUT", "/tmp/out")
    os.makedirs(d, exist_ok=True)
    for k, v in RES.items():
        json.dump(v, open(os.path.join(d, "%s.json" % k), "w"), indent=1, default=str)
    json.dump(ERR, open(os.path.join(d, "errors_%s.json" % tag), "w"), indent=1)
    if not TOKEN:
        return True
    from huggingface_hub import HfApi
    HfApi(token=TOKEN).upload_folder(folder_path=d, path_in_repo=OUT, repo_id=REPO, repo_type="dataset", commit_message="feature_audit_v1: %s (inputs only)" % tag)
    return True


if __name__ == "__main__":
    want = sys.argv[1].split(",") if len(sys.argv) > 1 else list(PARTS)
    import run as _me                                                           # one module object for both files
    import run2
    _me.RES, _me.ERR = RES, ERR
    run2.RES, run2.ERR = RES, ERR
    PARTS.update(run2.PARTS)
    for p in want:
        try:
            PARTS[p]()
            print("COUNT part %s done" % p, flush=True)
        except Exception as e:
            ERR[p] = traceback.format_exc()[-1500:]
            print("COUNT part %s failed: %s at line %d" % (p, type(e).__name__, traceback.extract_tb(e.__traceback__)[-1].lineno), flush=True)
    ok = store("_".join(want))
    print("STORED %d files, %d errors" % (len(RES), len(ERR)) if ok else "NOT STORED", flush=True)
