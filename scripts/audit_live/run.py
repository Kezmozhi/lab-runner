"""Audit of the live lists' models and inputs (29 December 2026). INPUTS, SCORES AND RANKS ONLY. Research only, not trading advice.
python3 run.py train|live. Reads input tables of the private archive (training rows to 30 May 2025), the stored live inputs of the records
branch and daily / five-minute bars up to each list's own time; writes one file into audit_live_v1/ of the archive. No price after a list,
no touch, hit or outcome is read. The public log prints one word."""
import datetime as dt, hashlib, io, json, math, os, subprocess, sys, time, traceback
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import own

REPO, OUT = "Kemo2026/microcap-research-archive", "audit_live_v1/"
DEV_LO, DEV_HI = pd.Timestamp("2023-10-02"), pd.Timestamp("2025-05-30")
REC, CODE = os.environ.get("RECORDS", "records"), os.environ.get("LIVECODE", "livecode")
SHUT = ("outcome", "caught", "week_score", "restart_list", "a111_rounds", "spikes3y", "reddit/", "label", "target")
N44 = ["vol20", "ret5", "ret20", "ret60", "maxup60", "off_high", "pos52", "d_sma50", "rsi14", "lmcap", "lpx", "ldv", "turnover", "dv_trend", "sh_chg120",
       "days_since_rs", "n30_250", "cat_dilution_20", "off90", "off365", "reg90", "rs3y", "distress365", "late365", "deficiency_open", "supply_open",
       "below1_30", "insider90", "runway_missing", "runway", "si_missing", "si_sh", "dtc", "reddit20", "reddit_jump", "news20", "rel20", "g_Biotech",
       "g_Medical", "g_Technology", "g_Energy", "g_Financials", "g_Industrials", "g_Consumer"]
RES, ERR = {}, {}
ONLY_TURNOVER = False


def get(p):
    assert not any(x in p for x in SHUT), "closed"
    from huggingface_hub import hf_hub_download
    for k in range(4):
        try:
            return hf_hub_download(REPO, p, repo_type="dataset", token=os.environ["HF_TOKEN"], local_dir="/tmp/box")
        except Exception as e:
            if k == 3 or "NotFound" in type(e).__name__:
                raise
            time.sleep(20 * (k + 1))


def step(name, f):
    try:
        RES[name] = f()
    except BaseException:
        ERR[name] = traceback.format_exc()[-1500:]


def fp(d, cols):
    out = {}
    for c in cols:
        if c not in d:
            continue
        x = pd.to_numeric(d[c], errors="coerce").astype("float64")
        x = x.where(np.isfinite(x))
        ok = x.notna()
        q = (lambda p: float(x.quantile(p))) if ok.any() else (lambda p: None)
        out[c] = {"n": int(len(x)), "miss": float(1 - ok.mean()), "zero": float((x == 0).mean()), "nuniq": int(x.nunique()), "med": q(.5), "p10": q(.1), "p25": q(.25),
                  "p75": q(.75), "p90": q(.9)}
    return out


def dev(d):
    c = "date" if "date" in d else [x for x in d.columns if "date" in x][0]
    t = pd.to_datetime(d[c]).dt.tz_localize(None) if getattr(d[c].dtype, "tz", None) is not None else pd.to_datetime(d[c])
    d = d.assign(_d=t.dt.normalize())
    return d[(d._d >= DEV_LO) & (d._d <= DEV_HI)]


def models_of(name):
    sys.path.insert(0, os.path.join(CODE, "code", "live"))
    import spike_json as SJ
    return SJ.load(os.path.join(REC, "data", "live", name))


def top(s, ids, k):
    o = np.lexsort((np.asarray(ids).astype(str), -np.asarray(s, float)))
    return set(np.asarray(ids)[o[:k]])


# ============================================================ training side ============================================================
def train():
    import pyarrow.parquet as pq
    M, _ = models_of("a72_shadow_models.json")
    box = {}

    def w_rows():
        p = get("a72/inputs_w/w_night_main.parquet")
        names = list(pq.ParquetFile(p).schema_arrow.names)
        W = dev(pd.read_parquet(p))
        box["W"] = W
        q = W._d.dt.to_period("Q").astype(str)
        byq = {k: {"rows": int(len(g)), "hist_n_below_250": float((g.hist_n < 250).mean()), "mcap_unknown": float((g.mcap_known == 0).mean()),
                   "zero20_above_0": float((g.zero20 > 0).mean()), "turnover_median": float(g.turnover.median())} for k, g in W.groupby(q)}
        return {"columns": names, "rows_dev": int(len(W)), "nights": int(W._d.nunique()), "fp": fp(W, own.W40), "by_quarter": byq}
    step("train_W", w_rows)

    def turnover():
        W = box["W"]
        p = get("v11/stage1/prices_daily.parquet")
        names = list(pq.ParquetFile(p).schema_arrow.names)
        P = pq.read_table(p, columns=["sid", "date", "c", "raw_c", "v"]).to_pandas()
        P["_d"] = pd.to_datetime(P.date).dt.normalize()
        P = P[(P._d >= DEV_LO) & (P._d <= DEV_HI)].drop(columns="date")
        if "sid" not in W.columns:                                     # the W rows carry the stock, the price layer its series: the universe joins them
            U = pq.read_table(get("v11/stage1/universe_daily.parquet"), columns=["stock_id", "sid", "date"]).to_pandas()
            U["_d"] = pd.to_datetime(U.date).dt.normalize()
            U = U[(U._d >= DEV_LO) & (U._d <= DEV_HI)].drop(columns="date").drop_duplicates(["stock_id", "_d"], keep="last")
            W = W.merge(U, on=["stock_id", "_d"], how="left")
        X = W.drop(columns=[c for c in ("c", "raw_c", "v") if c in W.columns]).merge(P, on=["sid", "_d"], how="left")
        est = (np.expm1(X.lndv0.to_numpy("float64")) / np.exp(X.lpx.to_numpy("float64")) / np.exp(X.lshares.to_numpy("float64"))) / X.turnover.to_numpy("float64")
        box["est"] = {"what": "raw dollars over raw close over shares, over the stored turnover (about 1 when no later split scales the volume)", "known": float(np.isfinite(est).mean()),
                      "above_1.5": float((est > 1.5).mean()), "above_3": float((est > 3).mean()), "above_10": float((est > 10).mean()), "below_0.67": float((est < 0.67).mean()),
                      "quantiles": {str(q): float(np.nanquantile(est, q)) for q in (.1, .25, .5, .75, .9, .99)}}
        k = (X.c / X.raw_c).to_numpy("float64")
        st = X.turnover.to_numpy("float64")
        sh = np.exp(X.lshares.to_numpy("float64"))
        ident = np.abs(st - X.v.to_numpy("float64") / sh) <= 1e-3 * np.maximum(np.abs(st), 1e-12)
        touched = np.isfinite(k) & (np.abs(k - 1) > 1e-6)
        right = np.where(np.isfinite(k), st * k, st)
        r = {"estimate_without_the_price_file": box["est"], "series_found": float(X.sid.notna().mean()), "price_columns": names, "rows": int(len(X)), "price_row_found": float(np.isfinite(k).mean()), "stored_equals_adjusted_volume_over_shares": float(ident[np.isfinite(st) & np.isfinite(sh)].mean()),
             "touched_rows": int(touched.sum()), "touched_share": float(touched.mean()), "touched_stocks": int(X.stock_id[touched].nunique()), "stocks": int(X.stock_id.nunique()),
             "ratio_right_over_stored": {q: float(np.nanquantile(k[touched], q)) for q in (.1, .25, .5, .75, .9)} if touched.any() else {},
             "right_above_stored_by_1.5": float((k[touched] > 1.5).mean()) if touched.any() else None, "by_10": float((k[touched] > 10).mean()) if touched.any() else None,
             "right_below_stored": float((k[touched] < 1).mean()) if touched.any() else None,
             "median_stored": float(np.nanmedian(st)), "median_right": float(np.nanmedian(right)), "p10_right": float(np.nanquantile(right, .1)), "p90_right": float(np.nanquantile(right, .9)),
             "touched_share_by_year": {str(y): float(touched[(X._d.dt.year == y).to_numpy()].mean()) for y in sorted(X._d.dt.year.unique())}}
        m = M["W-U_W"]
        A = X[m.inputs].to_numpy("float64")
        s0 = m.raw_prob(A)
        B = A.copy(); B[:, m.inputs.index("turnover")] = right.astype("float32")
        s1 = m.raw_prob(B)
        C = A.copy(); C[:, m.inputs.index("turnover")] = np.nan
        s2 = m.raw_prob(C)
        r["score_moved_above_0.01"] = float((np.abs(s1 - s0) > 0.01).mean()); r["score_moved_touched_median_abs"] = float(np.median(np.abs(s1 - s0)[touched])) if touched.any() else None
        r["score_mean_stored_touched"], r["score_mean_right_touched"] = (float(s0[touched].mean()), float(s1[touched].mean())) if touched.any() else (None, None)
        ids, lm, dd = X.stock_id.to_numpy(), X.lmcap.to_numpy("float64"), X._d.to_numpy()
        ch = {g: {"nights": 0, "first10_right": 0, "first20_right": 0, "first10_missing": 0, "first20_missing": 0, "touched_in_first20_stored": 0, "touched_in_first20_right": 0} for g in ("all", "u60")}
        for d_ in np.unique(dd):
            i = np.nonzero(dd == d_)[0]
            for g, mk in (("all", i), ("u60", i[lm[i] < math.log(60e6)])):
                if len(mk) < 30:
                    continue
                c_ = ch[g]; c_["nights"] += 1
                t0 = {k_: top(s0[mk], ids[mk], k_) for k_ in (10, 20)}
                for k_ in (10, 20):
                    c_["first%d_right" % k_] += k_ - len(t0[k_] & top(s1[mk], ids[mk], k_)); c_["first%d_missing" % k_] += k_ - len(t0[k_] & top(s2[mk], ids[mk], k_))
                tset = set(ids[mk][touched[mk]])
                c_["touched_in_first20_stored"] += len(t0[20] & tset); c_["touched_in_first20_right"] += len(top(s1[mk], ids[mk], 20) & tset)
        r["names_changed_training_nights"] = ch
        # the live rows scored as stored; live turnover against the training values
        return r
    step("train_turnover", turnover)
    box.clear()
    if ONLY_TURNOVER:
        return

    def table(path, cols):
        p = get(path)
        names = list(pq.ParquetFile(p).schema_arrow.names)
        use = [c for c in names if c in cols or c in ("date", "stock_id", "sid", "nb_date") or c.startswith(("t_", "dx_"))]
        d = dev(pq.read_table(p, columns=use).to_pandas())
        return {"columns": names[:150], "rows_dev": int(len(d)), "fp": fp(d, [c for c in use if c not in ("date", "stock_id", "sid", "nb_date")])}
    for nm, path, cols in (("train_night_v11_weekly", "v11/stage4/features.parquet", N44), ("train_night_v11r_weekly", "v11r/stage4/features.parquet", N44),
                           ("train_night_v11_extra", "v11/stage4/extra_inputs.parquet", N44), ("train_night_v11_daily", "a72/gate_inputs/v11/daily_features.parquet", N44 + ["p_night", "p50_final"]),
                           ("train_day_dt", "a72/inputs/dt_p1_main.parquet", own.T16), ("train_day_dx", "a72/inputs/dx_p1_main.parquet", ["p_night", "c_gap", "c_ldv", "c_dv_rel", "vol20"])):
        step(nm, lambda path=path, cols=cols: table(path, cols))


def train2():
    import pyarrow.parquet as pq
    M, _ = models_of("a72_shadow_models.json")
    L60, L1 = math.log(60e6), math.log(1e6)

    def w():
        W = dev(pd.read_parquet(get("a72/inputs_w/w_night_main.parquet"))).reset_index(drop=True)
        m = M["W-U_W"]; A = W[m.inputs].to_numpy("float64"); A[np.isinf(A)] = np.nan
        s0 = m.raw_prob(A)
        mc, dv20, lm = W.mcap.to_numpy("float64"), W.dv20u.to_numpy("float64"), W.lmcap.to_numpy("float64")
        f_unk = ~np.isfinite(mc) | (W.mcap_known.to_numpy("float64") == 0)
        f_dv = ~f_unk & (dv20 > mc); f_small = ~f_unk & (mc < 1e6); doubt = f_dv | f_small
        st = W.turnover.to_numpy("float64")
        with np.errstate(all="ignore"):
            rawt = W.dv.to_numpy("float64") / W.px.to_numpy("float64") / np.exp(W.lshares.to_numpy("float64"))
            est = rawt / st
        ok = np.isfinite(est) & (st > 0) & (rawt > 0)
        le = np.abs(np.log(np.where(ok, est, 1.0)))
        touched = ok & (le > math.log(1.5)); right = np.where(touched, rawt, st)
        yr = W._d.dt.year.to_numpy(); qq = W._d.dt.to_period("Q").astype(str).to_numpy()
        r = {"rows": int(len(W)), "what": "raw dollars over raw close over shares against the stored turnover (ratio about 1 unless a later split scaled the stored volume)",
             "ratio_known": float(ok.mean()), "ratio_quantiles": {str(q): float(np.quantile(est[ok], q)) for q in (.01, .1, .25, .5, .75, .9, .95, .99)},
             "ratio_above_1.5": float((ok & (est > 1.5)).mean()), "ratio_above_3": float((ok & (est > 3)).mean()), "ratio_above_10": float((ok & (est > 10)).mean()),
             "ratio_above_100": float((ok & (est > 100)).mean()), "ratio_below_0.67": float((ok & (est < 1 / 1.5)).mean()), "ratio_below_0.33": float((ok & (est < 1 / 3)).mean()),
             "touched_stocks": int(W.stock_id[touched].nunique()), "stocks": int(W.stock_id.nunique()),
             "above_3_by_year": {str(y): float((ok & (est > 3))[yr == y].mean()) for y in sorted(set(yr))},
             "median_stored": float(np.nanmedian(st)), "median_right": float(np.nanmedian(right)), "p90_stored": float(np.nanquantile(st, .9)), "p90_right": float(np.nanquantile(right, .9)),
             "median_raw_all_rows": float(np.nanmedian(np.where(ok, rawt, np.nan))),
             "doubt_shares_all_rows": {"dollars_above_value": float(f_dv.mean()), "value_under_1m": float(f_small.mean()), "either": float(doubt.mean()), "value_unknown": float(f_unk.mean()),
                                       "stored_turnover_above_0.2": float((st > 0.2).mean()), "right_turnover_above_0.2": float((right > 0.2).mean())},
             "doubt_by_quarter": {k: {"dollars_above_value": float(f_dv[qq == k].mean()), "value_under_1m": float(f_small[qq == k].mean()), "unknown": float(f_unk[qq == k].mean())} for k in sorted(set(qq))}}
        B1 = A.copy(); B1[:, m.inputs.index("turnover")] = right.astype("float32"); s1 = m.raw_prob(B1)
        B2 = A.copy()
        for c in ("lmcap", "lshares", "turnover"):
            B2[doubt, m.inputs.index(c)] = np.nan
        B2[doubt, m.inputs.index("mcap_known")] = 0.0; s2 = m.raw_prob(B2)
        B3 = A.copy(); B3[:, m.inputs.index("turnover")] = np.nan; s3 = m.raw_prob(B3)
        r["score_mean"] = {"doubt": float(s0[doubt].mean()), "unknown": float(s0[f_unk].mean()) if f_unk.any() else None, "rest": float(s0[~doubt & ~f_unk].mean()),
                           "doubt_after_blanking": float(s2[doubt].mean()), "touched_stored": float(s0[touched].mean()) if touched.any() else None,
                           "touched_right": float(s1[touched].mean()) if touched.any() else None}
        edges = [0, 1e-4, 1e-3, 1e-2, 1e-1, 1, np.inf]
        pr = pd.Series(s0).groupby(W._d.to_numpy()).rank(pct=True).to_numpy()
        r["score_place_by_stored_turnover"] = {"%g_to_%g" % (edges[i], edges[i + 1]): {"rows": float(((st >= edges[i]) & (st < edges[i + 1])).mean()),
                                               "mean_place": float(pr[(st >= edges[i]) & (st < edges[i + 1])].mean()) if ((st >= edges[i]) & (st < edges[i + 1])).any() else None} for i in range(6)}
        ids, dd = W.stock_id.to_numpy(), W._d.to_numpy()
        ch = {g: {"nights": 0, **{"%s_first%d" % (a, k): 0 for a in ("right", "blank", "no_turnover", "is_dv", "is_small", "is_unknown", "is_touched", "is_turn02") for k in (10, 20, 60)}} for g in ("all", "u60")}
        for d_ in np.unique(dd):
            i = np.nonzero(dd == d_)[0]
            for g, mk in (("all", i), ("u60", i[lm[i] < L60])):
                if len(mk) < 80:
                    continue
                c_ = ch[g]; c_["nights"] += 1
                for k in (10, 20, 60):
                    t0 = top(s0[mk], ids[mk], k)
                    c_["right_first%d" % k] += k - len(t0 & top(s1[mk], ids[mk], k)); c_["blank_first%d" % k] += k - len(t0 & top(s2[mk], ids[mk], k))
                    c_["no_turnover_first%d" % k] += k - len(t0 & top(s3[mk], ids[mk], k))
                    for nm, fl in (("is_dv", f_dv), ("is_small", f_small), ("is_unknown", f_unk), ("is_touched", touched), ("is_turn02", st > 0.2)):
                        c_["%s_first%d" % (nm, k)] += len(t0 & set(ids[mk][fl[mk]]))
        r["first_places_training_nights_totals"] = ch
        return r
    step("train2_W", w)

    def night():
        p = get("a72/gate_inputs/v11/daily_features.parquet")
        names = list(pq.ParquetFile(p).schema_arrow.names)
        D = dev(pq.read_table(p, columns=[c for c in names if c in N44 or c in ("date", "stock_id")]).to_pandas()).reset_index(drop=True)
        qq = D._d.dt.to_period("Q").astype(str).to_numpy()
        r = {"rows": int(len(D)), "by_quarter": {}}
        for c in N44[9:37]:
            x = pd.to_numeric(D[c], errors="coerce").to_numpy("float64")
            r["by_quarter"][c] = {k: {"miss": float((~np.isfinite(x[qq == k])).mean()), "zero": float((x[qq == k] == 0).mean()), "mean": float(np.nanmean(x[qq == k])),
                                      "p90": float(np.nanquantile(x[qq == k], .9))} for k in sorted(set(qq))}
        tv, lm = D.turnover.to_numpy("float64"), D.lmcap.to_numpy("float64")
        r["turnover_is_dollars_over_value"] = cmp(np.exp(D.ldv.to_numpy("float64")) / np.exp(lm), tv, 1e-2)
        r["turnover_above_1_by_quarter"] = {k: float((tv[qq == k] > 1).mean()) for k in sorted(set(qq))}
        r["value_under_1m"] = float((lm < L1).mean()); r["under_60m"] = float((lm < L60).mean())
        out = {}
        for nm in ("W-U_pool", "p_night_1.1core"):
            m = M[nm]; A = D[m.inputs].to_numpy("float64"); A[np.isinf(A)] = np.nan; s0 = m.raw_prob(A)
            B = A.copy()
            for c in ("lmcap", "turnover", "si_sh", "sh_chg120"):
                B[tv > 1, m.inputs.index(c)] = np.nan
            s1 = m.raw_prob(B)
            ids, dd = D.stock_id.to_numpy(), D._d.to_numpy(); c_ = {"nights": 0, "first20_turnover_above_1": 0, "first20_changed_when_blanked": 0, "first20_u60_turnover_above_1": 0, "u60_nights": 0}
            for d_ in np.unique(dd)[::5]:
                i = np.nonzero(dd == d_)[0]
                if len(i) < 80:
                    continue
                c_["nights"] += 1; t0 = top(s0[i], ids[i], 20)
                c_["first20_turnover_above_1"] += len(t0 & set(ids[i][tv[i] > 1])); c_["first20_changed_when_blanked"] += 20 - len(t0 & top(s1[i], ids[i], 20))
                j = i[lm[i] < L60]
                if len(j) >= 80:
                    c_["u60_nights"] += 1; c_["first20_u60_turnover_above_1"] += len(top(s0[j], ids[j], 20) & set(ids[j][tv[j] > 1]))
            c_["score_mean_turnover_above_1"] = float(s0[tv > 1].mean()) if (tv > 1).any() else None; c_["score_mean_rest"] = float(s0[~(tv > 1)].mean())
            out[nm] = c_
        r["models_every_fifth_night"] = out
        return r
    step("train2_night", night)

    def dx():
        D = dev(pq.read_table(get("a72/inputs/dx_p1_main.parquet"), columns=["stock_id", "date", "dx_lmcap"]).to_pandas())
        x = D.dx_lmcap.to_numpy("float64"); qq = D._d.dt.to_period("Q").astype(str).to_numpy()
        return {"rows": int(len(D)), "by_quarter": {k: {"miss": float((~np.isfinite(x[qq == k])).mean()), "under_1m": float((x[qq == k] < L1).mean()), "under_60m": float((x[qq == k] < L60).mean())} for k in sorted(set(qq))}}
    step("train2_day", dx)


# ============================================================ live side ============================================================
class Alpaca:
    def __init__(self):
        import requests
        self.s = requests.Session(); self.h = {"APCA-API-KEY-ID": os.environ["ALPACA_KEY_ID"], "APCA-API-SECRET-KEY": os.environ["ALPACA_SECRET"]}; self.n = 0

    def bars(self, syms, tf, start, end, adj, asof=None):
        out = []
        syms = sorted(set(s for s in syms if isinstance(s, str) and s))
        for i in range(0, len(syms), 150):
            self._chunk(syms[i:i + 150], tf, start, end, adj, asof, out)
        if not out:
            return pd.DataFrame(columns=["symbol", "t", "o", "h", "l", "c", "v", "vw", "n"])
        return pd.concat(out, ignore_index=True)

    def _chunk(self, ss, tf, start, end, adj, asof, out):
        p = {"symbols": ",".join(ss), "timeframe": tf, "start": start, "end": end, "limit": 10000, "adjustment": adj, "feed": "sip", "sort": "asc"}
        if asof:
            p["asof"] = asof
        while True:
            for k in range(6):
                r = self.s.get("https://data.alpaca.markets/v2/stocks/bars", params=p, headers=self.h, timeout=60); self.n += 1
                if r.status_code == 429 or r.status_code >= 500:
                    time.sleep(8 * (k + 1)); continue
                break
            if r.status_code in (400, 422) and len(ss) > 1:
                h = len(ss) // 2
                self._chunk(ss[:h], tf, start, end, adj, asof, out); self._chunk(ss[h:], tf, start, end, adj, asof, out); return
            if r.status_code != 200:
                return
            j = r.json()
            for s, b in (j.get("bars") or {}).items():
                if b:
                    f = pd.DataFrame.from_records(b); f["symbol"] = s; out.append(f)
            if not j.get("next_page_token"):
                return
            p["page_token"] = j["next_page_token"]; time.sleep(0.33)


def ny(t):
    return pd.to_datetime(t, utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)


def cmp(a, b, rel=1e-4):
    a, b = np.asarray(a, "float64"), np.asarray(b, "float64")
    both = np.isfinite(a) & np.isfinite(b)
    eq = (~np.isfinite(a) & ~np.isfinite(b)) | (both & (np.abs(a - b) <= rel * np.maximum(1.0, np.abs(b))))
    near = (~np.isfinite(a) & ~np.isfinite(b)) | (both & (np.abs(a - b) <= 0.02 * np.maximum(0.05, np.abs(b))))
    return {"rows": int(len(a)), "equal": int(eq.sum()), "within_2pct": int(near.sum()), "one_missing": int((np.isfinite(a) != np.isfinite(b)).sum())}


def rd(rel, **kw):
    return pd.read_csv(os.path.join(REC, "data", "live", rel), dtype={"stock_id": str, "symbol": str}, low_memory=False, **kw)


def snapshots():
    """every weekly snapshot of the slow inputs in the records branch's history, by its as-of date"""
    import pyarrow.parquet as pq
    hs = subprocess.run(["git", "-C", REC, "log", "--format=%H", "-40", "--", "data/live/slow_inputs.parquet"], capture_output=True, text=True).stdout.split()
    out = {}
    for h in hs:
        b = subprocess.run(["git", "-C", REC, "show", h + ":data/live/slow_inputs.parquet"], capture_output=True).stdout
        try:
            t = pq.read_table(io.BytesIO(b)); a = json.loads(t.schema.metadata[b"spike_live"])["asof"]
        except Exception:
            continue
        if a not in out:
            out[a] = t.to_pandas().drop_duplicates("stock_id").set_index("stock_id")
    return out


def live():
    api = Alpaca()
    nights = sorted(f[:10] for f in os.listdir(os.path.join(REC, "data", "live", "shadow", "wrows")) if f.endswith(".csv.gz"))
    E = nights[-2:]
    NF = {e: rd("night/%s.csv.gz" % e).drop_duplicates("stock_id") for e in E}
    WR = {e: rd("shadow/wrows/%s.csv.gz" % e) for e in E}
    SN = {e: rd("shadow/night/%s.csv.gz" % e) for e in E}
    syms = sorted(set().union(*[set(NF[e].symbol.dropna()) for e in E]))
    end = E[-1] + "T23:59:00-05:00"
    start = str((pd.Timestamp(E[-1]) - pd.Timedelta(days=452)).date())
    A = api.bars(syms, "1Day", start, end, "split"); R = api.bars(syms, "1Day", start, end, "raw")
    A["date"] = ny(A.t).dt.normalize(); R["date"] = ny(R.t).dt.normalize()
    B = A.merge(R[["symbol", "date", "c", "v", "vw", "h"]].rename(columns={"c": "raw_c", "v": "raw_v", "vw": "raw_vw", "h": "raw_h"}), on=["symbol", "date"], how="left")
    B["dv"] = B.raw_v * B.raw_vw
    B = B.sort_values(["symbol", "date"]).reset_index(drop=True)
    RES["live_bars"] = {"evenings": E, "symbols_asked": len(syms), "symbols_with_bars": int(B.symbol.nunique()), "rows": int(len(B)), "requests": api.n, "last_bar": str(B.date.max().date()),
                        "rows_adjusted_not_raw": int((np.abs(B.c / B.raw_c - 1) > 1e-6).sum())}
    G = {s: g for s, g in B.groupby("symbol", sort=False)}
    snaps = {}
    step("snapshots", lambda: (snaps.update(snapshots()), {"asof": sorted(snaps)})[1])
    M, _ = models_of("a72_shadow_models.json")
    try:
        MV, _ = models_of("spike_v1_models.json")
    except Exception:
        MV = {}
    for e in E:
        ed = pd.Timestamp(e)

        def w40(e=e, ed=ed):
            W = WR[e]; rows = []
            for r in W.itertuples():
                g = G.get(r.symbol)
                g = g[g.date <= ed] if g is not None else None
                if g is None or not len(g) or g.date.iloc[-1] != ed:
                    rows.append(None); continue
                a = [list(map(float, g[c])) for c in ("o", "h", "l", "c", "v", "n", "dv")]
                o_ = own.last_row(*a)
                sh = r.mcap / r.px if r.px and r.px > 0 else float("nan")
                o_ = own.universe_part(o_, float(g.raw_c.iloc[-1]), float("nan"), r.mcap, sh, a[4][-1])
                o_["_split_in_window"] = bool((np.abs(g.c / g.raw_c - 1) > 1e-6).any())
                rows.append(o_)
            ok = [i for i, x in enumerate(rows) if x is not None]
            res = {"rows": int(len(W)), "rebuilt": len(ok), "with_split_in_window": int(sum(rows[i]["_split_in_window"] for i in ok))}
            per = {}
            allok = np.ones(len(ok), bool)
            for c in own.W40:
                a_ = [rows[i][c] for i in ok]; b_ = W[c].to_numpy("float64")[ok]
                per[c] = cmp(a_, b_)
                a2, b2 = np.asarray(a_, float), b_
                allok &= (~np.isfinite(a2) & ~np.isfinite(b2)) | (np.abs(a2 - b2) <= 1e-4 * np.maximum(1.0, np.abs(b2)))
            res["per_input"] = per; res["stocks_with_all_40_equal"] = int(allok.sum())
            res["hist_raw"] = cmp([rows[i]["hist_raw"] for i in ok], W.hist_raw.to_numpy("float64")[ok])
            res["px_vs_raw_close"] = cmp([math.exp(rows[i]["lpx"]) for i in ok], W.px.to_numpy("float64")[ok])
            res["dv20_own_vs_stored_dv20u"] = cmp([rows[i]["dv20_own"] for i in ok], W.dv20u.to_numpy("float64")[ok])
            m = M["W-U_W"]
            X = W[m.inputs].to_numpy("float64")[ok]; Y = np.array([[rows[i][c] for c in m.inputs] for i in ok], "float64").astype("float32").astype("float64")
            s0, s1 = m.predict(X), m.predict(Y); ids = W.stock_id.to_numpy()[ok]
            res["first10_changed_with_rebuilt_inputs"], res["first20_changed_with_rebuilt_inputs"] = 10 - len(top(s0, ids, 10) & top(s1, ids, 10)), 20 - len(top(s0, ids, 20) & top(s1, ids, 20))
            return res
        step("live_W40_" + e, w40)

        def t16(e=e, ed=ed):
            F = SN[e]; rows = []
            for r in F.itertuples():
                g = G.get(r.symbol)
                g = g[g.date <= ed] if g is not None else None
                if g is None or not len(g) or g.date.iloc[-1] != ed:
                    rows.append(None); continue
                a = [list(map(float, g[c])) for c in ("o", "h", "l", "c", "v", "n", "dv")]
                x = own.last_row(*a, t16=True); x["ph_raw"] = float(g.raw_h.iloc[-1]); rows.append(x)
            ok = [i for i, x in enumerate(rows) if x is not None]
            per = {c: cmp([rows[i][c] for i in ok], F["t_" + c].to_numpy("float64")[ok]) for c in own.T16}
            per["ph_raw"] = cmp([rows[i]["ph_raw"] for i in ok], F.ph_raw.to_numpy("float64")[ok])
            return {"rows": int(len(F)), "rebuilt": len(ok), "per_input": per}
        step("live_T16_" + e, t16)

        def night44(e=e, ed=ed):
            N = NF[e]; S = N[N.scored.astype(str).str.lower() == "true"].reset_index(drop=True)
            cnt = B[B.date <= ed].groupby("date").symbol.nunique()
            sess = pd.DatetimeIndex(sorted(cnt[cnt >= 300].index))[-300:]
            pos = {d: i for i, d in enumerate(sess)}
            mats = {k: np.full((len(sess), len(S)), np.nan) for k in ("c", "h", "l", "raw_c", "v")}
            for j, s in enumerate(S.symbol):
                g = G.get(s)
                if g is None:
                    continue
                g = g[g.date.isin(sess)]
                ii = [pos[d] for d in g.date]
                for k in mats:
                    mats[k][ii, j] = g[k].to_numpy("float64")
            P = own.night16(mats["c"], mats["h"], mats["l"], mats["raw_c"], mats["v"])
            res = {"scored_rows": int(len(S)), "sessions": int(len(sess)), "slow_inputs_date": str(S.slow_inputs_date.iloc[0])}
            res["price_inputs_vs_night_file"] = {c: cmp(P[c], S[c].to_numpy("float64"), 1e-3) for c in ("vol20", "ret5", "maxup60", "rsi14", "d_sma50") if c in S}
            snap = snaps.get(str(S.slow_inputs_date.iloc[0]))
            if snap is None:
                res["snapshot"] = "not found"; return res
            Z = snap.reindex(S.stock_id)
            X = pd.DataFrame({c: pd.to_numeric(Z[c], errors="coerce").to_numpy("float64") for c in N44 if c in Z})
            for c in P:
                X[c] = P[c]
            mc, dv20 = S.mcap_musd.to_numpy("float64") * 1e6, S.dv20_usd.to_numpy("float64")
            X["lmcap"] = np.log(np.maximum(mc, 1e5)); X["ldv"] = np.log(np.maximum(dv20, 1e3)); X["turnover"] = S.turnover.to_numpy("float64") if "turnover" in S else dv20 / mc
            X["days_since_rs"] = S.days_since_rs.to_numpy("float64")
            res["in_snapshot"] = float(Z.news20.notna().mean())
            F = SN[e].drop_duplicates("stock_id").set_index("stock_id").reindex(S.stock_id)
            dvm = pd.to_numeric(S.dv_med20, errors="coerce").to_numpy("float64")
            stale = dvm > mc

            def score(X_, which):
                m = M[which] if which in M else MV[which]
                A_ = X_[m.inputs].to_numpy("float64").copy(); A_[np.isinf(A_)] = np.nan
                if which == "p_night_1.1core":
                    for c in ("lmcap", "turnover", "si_sh", "sh_chg120"):
                        A_[stale, m.inputs.index(c)] = np.nan
                return m.raw_prob(A_.astype("float32").astype("float64"))
            base = {"p_night_1.1core": score(X, "p_night_1.1core"), "W-U_pool": score(X, "W-U_pool")}
            res["my_score_vs_stored"] = {"p_night_a72": cmp(base["p_night_1.1core"], F.p_night_a72.to_numpy("float64"), 1e-3), "wu_raw": cmp(base["W-U_pool"], F.wu_raw.to_numpy("float64"), 1e-3)}
            for k_, tgt in (("p_night_1.1core", F.p_night_a72), ("W-U_pool", F.wu_raw)):
                t_ = tgt.to_numpy("float64"); okk = np.isfinite(t_) & np.isfinite(base[k_])
                res["my_score_vs_stored"][k_ + "_rank_corr"] = float(pd.Series(base[k_][okk]).rank().corr(pd.Series(t_[okk]).rank()))
                res["my_score_vs_stored"][k_ + "_first20_common"] = len(top(np.where(okk, base[k_], -1), S.stock_id.to_numpy(), 20) & top(np.where(okk, t_, -1), S.stock_id.to_numpy(), 20))
            if "spike50_5" in MV:
                o_ = score(X, "spike50_5"); res["my_score_vs_stored"]["old_night_raw"] = cmp(o_, S.spike50_5_raw.to_numpy("float64"), 1e-3)
            # what the dead or thin inputs do: the same night scored with other values of news and Reddit (inputs and scores only)
            ids = S.stock_id.to_numpy(); u60 = np.log(np.maximum(mc, 1e5)) < math.log(60e6)
            alts = {}
            Xa = X.copy(); Xa["news20"] = np.nan; alts["news_missing"] = Xa
            Xa = X.copy(); Xa["news20"] = np.log1p(2 * np.expm1(X.news20) + 1); alts["news_doubled_plus_one"] = Xa
            Xa = X.copy(); Xa["reddit20"] = np.nan; Xa["reddit_jump"] = np.nan; alts["reddit_missing"] = Xa
            for a_, sn in snaps.items():
                z = sn.reindex(S.stock_id)
                src = str(z.news20_source.dropna().iloc[0]) if "news20_source" in z and z.news20_source.notna().any() else ""
                if src.startswith("carried") or a_ <= "2026-11-13":
                    Xa = X.copy(); v = pd.to_numeric(z.news20, errors="coerce").to_numpy("float64"); Xa["news20"] = np.where(np.isfinite(v), v, X.news20); alts["news_as_of_" + a_] = Xa
                if float((pd.to_numeric(z.reddit20, errors="coerce") > 0).mean()) > 0.15 and a_ != str(S.slow_inputs_date.iloc[0]):
                    Xa = X.copy()
                    for c in ("reddit20", "reddit_jump"):
                        v = pd.to_numeric(z[c], errors="coerce").to_numpy("float64"); Xa[c] = np.where(np.isfinite(v), v, X[c])
                    alts["reddit_as_of_" + a_] = Xa
            alts = dict(sorted(alts.items())[-9:]) if len(alts) > 9 else alts
            sw = {}
            nxt = sorted(f[:10] for f in os.listdir(os.path.join(REC, "data", "live", "journal", "a72_shadow", "rows")) if f[:10] > e)
            Pm = rd("journal/a72_shadow/rows/%s_P.csv.gz" % nxt[0]) if nxt else None
            for a_, Xa in alts.items():
                d_ = {"news20_zero_share": float((Xa.news20 == 0).mean()), "reddit20_zero_share": float((Xa.reddit20 == 0).mean())}
                for k_ in base:
                    s_ = score(Xa, k_)
                    d_[k_] = {"score_moved_above_0.01": float((np.abs(s_ - base[k_]) > 0.01).mean()),
                              "first10_all": 10 - len(top(base[k_], ids, 10) & top(s_, ids, 10)), "first20_all": 20 - len(top(base[k_], ids, 20) & top(s_, ids, 20)),
                              "first10_u60": 10 - len(top(base[k_][u60], ids[u60], 10) & top(s_[u60], ids[u60], 10)), "first20_u60": 20 - len(top(base[k_][u60], ids[u60], 20) & top(s_[u60], ids[u60], 20))}
                    if k_ == "p_night_1.1core" and Pm is not None:          # the Day list of the next morning with this night score
                        m = M["D-XT"]; Rk = Pm[Pm.ranked.astype(str).str.lower() == "true"].reset_index(drop=True)
                        delta = pd.Series(s_ - base[k_], index=ids).reindex(Rk.stock_id).fillna(0).to_numpy()
                        A0 = Rk[m.inputs].to_numpy("float64"); A0[np.isinf(A0)] = np.nan; A1 = A0.copy(); A1[:, m.inputs.index("p_night")] += delta
                        a0, a1 = m.predict(A0), m.predict(A1); ri = Rk.stock_id.to_numpy(); ru = (Rk.u60.astype(str).str.lower() == "true").to_numpy()
                        d_["day_list_next_morning"] = {"first10_all": 10 - len(top(a0, ri, 10) & top(a1, ri, 10)), "first20_all": 20 - len(top(a0, ri, 20) & top(a1, ri, 20)),
                                                       "first10_u60": 10 - len(top(a0[ru], ri[ru], 10) & top(a1[ru], ri[ru], 10)), "first20_u60": 20 - len(top(a0[ru], ri[ru], 20) & top(a1[ru], ri[ru], 20))}
                    if k_ == "W-U_pool":                                     # the merged no-floors order of the night with this pool score
                        pl = {"coef": 0.6683941531524263, "intercept": -0.8485953078418883}
                        cal = lambda p_: 1 / (1 + np.exp(-(pl["coef"] * np.log(np.clip(p_, 1e-6, 1 - 1e-6) / (1 - np.clip(p_, 1e-6, 1 - 1e-6))) + pl["intercept"])))
                        W = WR[e]; W = W[~W.stock_id.isin(set(ids))]
                        allid = np.concatenate([ids, W.stock_id.to_numpy()])
                        b0 = np.concatenate([cal(base[k_]), W.wu_cal.to_numpy("float64")]); b1 = np.concatenate([cal(s_), W.wu_cal.to_numpy("float64")])
                        d_["merged_no_floors_order"] = {"first%d" % q: q - len(top(b0, allid, q) & top(b1, allid, q)) for q in (10, 20, 100)}
                sw[a_] = d_
            res["other_values"] = sw
            res["live_fp"] = fp(X, N44)
            res["stale_rule_rows"] = float(np.mean(stale)); res["turnover_above_1"] = float((X.turnover > 1).mean())
            cal2 = lambda p_: 1 / (1 + np.exp(-(0.6683941531524263 * np.log(np.clip(p_, 1e-6, 1 - 1e-6) / (1 - np.clip(p_, 1e-6, 1 - 1e-6))) - 0.8485953078418883)))
            Wo = WR[e]; Wo = Wo[~Wo.stock_id.isin(set(ids))]; allid = np.concatenate([ids, Wo.stock_id.to_numpy()]); wc = Wo.wu_cal.to_numpy("float64")
            m0 = np.concatenate([cal2(base["W-U_pool"]), wc])
            res["merged_first20_from_pool"] = len(top(m0, allid, 20) & set(ids)); res["merged_first100_from_pool"] = len(top(m0, allid, 100) & set(ids))
            res["pool_first20_stale_rule"] = int(pd.Series(stale, index=ids).reindex(list(top(base["W-U_pool"], ids, 20))).sum())
            mD = M["D-XT"]; Rk = Pm[Pm.ranked.astype(str).str.lower() == "true"].reset_index(drop=True) if Pm is not None else None
            if Rk is not None:
                D0 = Rk[mD.inputs].to_numpy("float64"); D0[np.isinf(D0)] = np.nan; a0 = mD.predict(D0); ri = Rk.stock_id.to_numpy()
            one = {}
            for c in N44:
                if c not in X:
                    one[c] = "absent"; continue
                Xa = X.copy(); Xa[c] = np.nan
                sp, sn = score(Xa, "W-U_pool"), score(Xa, "p_night_1.1core")
                d_ = {"pool_first10": 10 - len(top(base["W-U_pool"], ids, 10) & top(sp, ids, 10)), "pool_first20": 20 - len(top(base["W-U_pool"], ids, 20) & top(sp, ids, 20)),
                      "pool_first20_u60": 20 - len(top(base["W-U_pool"][u60], ids[u60], 20) & top(sp[u60], ids[u60], 20)),
                      "night_core_first20": 20 - len(top(base["p_night_1.1core"], ids, 20) & top(sn, ids, 20))}
                m1 = np.concatenate([cal2(sp), wc])
                for q in (10, 20, 100):
                    d_["merged_first%d" % q] = q - len(top(m0, allid, q) & top(m1, allid, q))
                if Rk is not None:
                    delta = pd.Series(sn - base["p_night_1.1core"], index=ids).reindex(Rk.stock_id).fillna(0).to_numpy()
                    D1 = D0.copy(); D1[:, mD.inputs.index("p_night")] += delta; a1 = mD.predict(D1)
                    d_["day_first10"], d_["day_first20"] = 10 - len(top(a0, ri, 10) & top(a1, ri, 10)), 20 - len(top(a0, ri, 20) & top(a1, ri, 20))
                one[c] = d_
            res["each_input_missing"] = one
            return res
        step("live_night44_" + e, night44)

    def mornings():
        days = sorted(f[:10] for f in os.listdir(os.path.join(REC, "data", "live", "journal", "a72_shadow", "rows")) if f.endswith("_P.csv.gz"))[-2:]
        out = {}
        for d in days:
            Pm = rd("journal/a72_shadow/rows/%s_P.csv.gz" % d); Pm = Pm[Pm.ranked.astype(str).str.lower() == "true"].reset_index(drop=True)
            nb = max(x for x in nights if x < d)
            b1 = api.bars(Pm.symbol, "5Min", d + "T04:00:00-05:00", d + "T09:09:59-05:00", "raw"); b0 = api.bars(Pm.symbol, "5Min", nb + "T10:00:00-05:00", nb + "T19:59:59-05:00", "raw")
            rows = []
            for r in Pm.itertuples():
                x = {}
                g1 = b1[(b1.symbol == r.symbol) & (b1.v > 0)] if len(b1) else b1; g0 = b0[(b0.symbol == r.symbol) & (b0.v > 0)] if len(b0) else b0
                if len(g0):
                    t = ny(g0.t); mm = t.dt.hour * 60 + t.dt.minute; g0 = g0[(mm >= 965).to_numpy() & (mm <= 1195).to_numpy()]
                x["dx_ah_move"] = float(np.float32(g0.c.iloc[-1])) / r.prev_close - 1 if len(g0) else 0.0
                x["dx_ah_flag"] = 1.0 if x["dx_ah_move"] >= 0.10 else 0.0
                if len(g1):
                    t = ny(g1.t); mm = t.dt.hour * 60 + t.dt.minute; g1 = g1[(mm >= 240).to_numpy() & (mm <= 545).to_numpy()]
                if len(g1):
                    c_ = g1.c.to_numpy("float32").astype("float64"); hi, lo, la = c_.max(), c_.min(), c_[-1]
                    x.update({"dx_pm_range": (hi - lo) / r.prev_close, "dx_pm_pos": (la - lo) / (hi - lo) if hi > lo else float("nan"), "dx_pm_nbars": float(len(g1)),
                              "dx_pm_dv_rel": g1.v.sum() * la / r.dv_med20 if r.dv_med20 and r.dv_med20 > 0 else float("nan"), "dx_pm_vs_hi": la / r.ph_raw, "_gap5": la / r.prev_close - 1})
                else:
                    x.update({"dx_pm_range": 0.0, "dx_pm_pos": float("nan"), "dx_pm_nbars": 0.0, "dx_pm_dv_rel": 0.0 if r.dv_med20 and r.dv_med20 > 0 else float("nan"), "dx_pm_vs_hi": float("nan"), "_gap5": float("nan")})
                rows.append(x)
            per = {c: cmp([x[c] for x in rows], Pm[c].to_numpy("float64"), 1e-6) for c in ("dx_ah_move", "dx_ah_flag", "dx_pm_range", "dx_pm_pos", "dx_pm_nbars", "dx_pm_dv_rel", "dx_pm_vs_hi")}
            per["c_gap_vs_last_five_minute_close"] = cmp([x["_gap5"] for x in rows], Pm.c_gap.to_numpy("float64"))
            g5, cg = np.array([x["_gap5"] for x in rows], "float64"), Pm.c_gap.to_numpy("float64"); bo = np.isfinite(g5) & np.isfinite(cg)
            per["c_gap_detail"] = {"both": int(bo.sum()), "within_1_point": int((np.abs(g5 - cg)[bo] <= 0.01).sum()), "within_3_points": int((np.abs(g5 - cg)[bo] <= 0.03).sum()),
                                   "stored_only": int((np.isfinite(cg) & ~np.isfinite(g5)).sum()), "own_only": int((~np.isfinite(cg) & np.isfinite(g5)).sum()),
                                   "stored_zero": int((cg == 0).sum()), "median_abs_difference": float(np.median(np.abs(g5 - cg)[bo])) if bo.any() else None,
                                   "rank_corr": float(pd.Series(g5[bo]).rank().corr(pd.Series(cg[bo]).rank())) if bo.sum() > 5 else None}
            if len(b0):
                t0 = ny(b0.t); mm0 = (t0.dt.hour * 60 + t0.dt.minute).to_numpy(); rg = b0[(mm0 >= 600) & (mm0 < 960)].sort_values(["symbol", "t"])
                lastreg = rg.groupby("symbol").c.last().reindex(Pm.symbol).to_numpy("float32").astype("float64")
                per["prev_close_vs_last_regular_five_minute_close"] = cmp(lastreg, Pm.prev_close.to_numpy("float64"))
                ex = b0[(mm0 >= 600)].sort_values(["symbol", "t"]).groupby("symbol").c.last().reindex(Pm.symbol).to_numpy("float32").astype("float64")
                per["prev_close_vs_last_after_hours_close"] = cmp(ex, Pm.prev_close.to_numpy("float64"))
            g = B[B.date == pd.Timestamp(nb)].drop_duplicates("symbol").set_index("symbol").reindex(Pm.symbol)
            per["prev_close_vs_raw_close"] = cmp(g.raw_c.to_numpy("float64"), Pm.prev_close.to_numpy("float64")); per["ph_raw_vs_raw_high"] = cmp(g.raw_h.to_numpy("float64"), Pm.ph_raw.to_numpy("float64"))
            m = M["D-XT"]; A0 = Pm[m.inputs].to_numpy("float64"); A0[np.isinf(A0)] = np.nan; A1 = A0.copy()
            for c in ("dx_ah_move", "dx_ah_flag", "dx_pm_range", "dx_pm_pos", "dx_pm_nbars", "dx_pm_dv_rel", "dx_pm_vs_hi"):
                A1[:, m.inputs.index(c)] = [x[c] for x in rows]
            a0, a1 = m.predict(A0), m.predict(A1); ri = Pm.stock_id.to_numpy()
            out[d] = {"night_before": nb, "ranked_rows": int(len(Pm)), "per_input": per, "first10_changed_with_rebuilt_morning_inputs": 10 - len(top(a0, ri, 10) & top(a1, ri, 10)),
                      "first20_changed_with_rebuilt_morning_inputs": 20 - len(top(a0, ri, 20) & top(a1, ri, 20))}
        return out
    step("live_mornings", mornings)
    RES["requests"] = api.n


def allowed_now():
    t = dt.datetime.now(dt.timezone.utc); m = t.hour * 60 + t.minute
    return not (m >= 23 * 60 + 30 or m < 7 * 60 + 30 or 13 * 60 + 30 <= m < 15 * 60 + 30)


if __name__ == "__main__":
    part = sys.argv[1]
    try:
        if part == "turnover":
            ONLY_TURNOVER = True
        if part == "second":
            train2()
        {"train": train, "live": live, "turnover": train, "second": live}[part]()
    except BaseException:
        ERR["_run"] = traceback.format_exc()[-3000:]
    RES["_errors"] = ERR; RES["_made_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    q = "/tmp/result_%s.json" % part
    json.dump(RES, open(q, "w"), indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))
    for _ in range(140):
        if allowed_now():
            break
        time.sleep(60)
    from huggingface_hub import HfApi
    HfApi(token=os.environ["HF_TOKEN"]).upload_file(path_or_fileobj=q, path_in_repo=OUT + "result_%s.json" % part, repo_id=REPO, repo_type="dataset", commit_message="audit_live %s" % part)
    print("STORED" if not ERR else "STORED_WITH_%d_FAULTS" % len(ERR))
