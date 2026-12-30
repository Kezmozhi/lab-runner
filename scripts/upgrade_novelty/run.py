"""Upgrade plan, 30 December 2026: how much of each candidate feature do the new model's 45 inputs already hold? INPUTS ONLY.
Research only, not trading advice. Reads the stored input tables of the private archive (2 January 2024 to 30 May 2025) through the feature detective's loaders
and writes one file into upgrade_check_v1/ there. No touch, spike, later return, score or hit rate is read. The public log prints words and counts only."""
import os, sys, traceback
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "feature_detective"))
import run as R

R.OUT = "upgrade_check_v1"
SEED, CUT = 20261230, pd.Timestamp("2025-01-01")
WAVE = ["pt_prior_episode120", "pt_episodes250", "pt_rs120", "rs20", "pt_registration120", "pt_ipo_age", "pt_cn_hk_based", "pt_checklist_count", "pt_raise_into_spike", "nw_good3", "nw_good_tonight", "nw_any3",
        "nw_after_close_asleep", "nw_silence_broken", "pr_count20", "news_hot_theme", "exp_report_days", "ev_report_tonight", "sec_deadline_days", "rs_pending", "rs_days_since", "deficiency_open", "rel_peer_ran",
        "rel_theme_ran", "ssr_tomorrow", "short_volume_share", "si_sh", "thr_on_list", "sh_chg120", "spark_excess", "spark_conversion", "first_volume3", "close_auction_share", "up_halts20", "news_halts20",
        "cluster_buy90", "new_5pct_holder90", "c_restart_hot_market", "c_tiny_sparks_nosale", "pos52", "ftd_shares", "strategic_review", "buyback_open", "merger_step"]
CARD = ["f85_dried_up", "xg_range_squeeze", "xg_volume_climax", "stair10", "thin_air60", "d_sma50", "rsi14", "maxup60", "dollar_trend", "q106_quiet", "s84_s3"]


def one(d, y, X):
    from sklearn.ensemble import HistGradientBoostingClassifier as C, HistGradientBoostingRegressor as G
    from sklearn.metrics import roc_auc_score
    v = d[y].to_numpy("float64")
    ok = np.isfinite(v)
    out = {"rows": int(len(v)), "known": round(float(ok.mean()), 4), "not_zero_of_known": round(float((v[ok] != 0).mean()), 4) if ok.any() else None}
    vals = np.unique(v[ok])
    out["values"] = int(len(vals))
    tr, te = ok & (d["date"].to_numpy() < np.datetime64(CUT)), ok & (d["date"].to_numpy() >= np.datetime64(CUT))
    rng = np.random.default_rng(SEED)
    pick = lambda m, n: (np.flatnonzero(m) if m.sum() <= n else np.sort(rng.choice(np.flatnonzero(m), n, replace=False)))
    a, b = pick(tr, 150000), pick(te, 80000)
    out["fit_rows"], out["test_rows"] = int(len(a)), int(len(b))
    if len(a) < 5000 or len(b) < 2000:
        out["answer"] = "too few rows"
        return out
    kw = dict(max_iter=120, max_leaf_nodes=8, learning_rate=0.1, min_samples_leaf=200, random_state=SEED)
    if len(vals) <= 2:
        yb = (v != vals.min()).astype(int) if len(vals) == 2 else None
        if yb is None or yb[a].sum() < 50 or yb[b].sum() < 30 or (1 - yb[b]).sum() < 30:
            out["answer"] = "too few marked rows"
            return out
        m = C(**kw).fit(X[a], yb[a])
        out["kind"], out["auc_from_45"] = "yes_no", round(float(roc_auc_score(yb[b], m.predict_proba(X[b])[:, 1])), 4)
        out["marked_test"] = int(yb[b].sum())
    else:
        lo, hi = np.nanpercentile(v[a], [0.5, 99.5])
        t = np.clip(v, lo, hi)
        m = G(**kw).fit(X[a], t[a])
        p = m.predict(X[b])
        ss = float(((t[b] - t[a].mean()) ** 2).sum())
        out["kind"], out["r2_from_45"] = "number", round(1 - float(((t[b] - p) ** 2).sum()) / ss, 4) if ss > 0 else None
        out["rank_agreement"] = round(float(pd.Series(p).corr(pd.Series(t[b]), method="spearman")), 4)
    return out


def part():
    sp, feats = R.spine()
    A = [c for c in R.A45 if c in feats]
    sp = sp[(sp["date"] >= R.FIRST) & (sp["date"] <= R.LAST) & (sp["mcap"] < 60e6)]
    res = {"rows_under_60M": int(len(sp)), "inputs_used": len(A), "features": {}, "not_found": []}
    w, wf = R.wave()
    use = [c for c in WAVE if c in wf]
    res["not_found"] += [c for c in WAVE if c not in wf]
    d = sp[["stock", "date"] + A].merge(w[["stock", "date"] + use], on=["stock", "date"], how="left")
    del w
    try:
        c, cf = R.card(CARD)
        usec = [k for k in CARD if k in cf and k not in d]
        d = d.merge(c[["stock", "date"] + usec], on=["stock", "date"], how="left")
        del c
    except Exception:
        usec = []
        R.ERR["card"] = traceback.format_exc()[-600:]
    res["not_found"] += [k for k in CARD if k not in usec]
    d = d.sort_values(["date", "stock"]).reset_index(drop=True)
    X = d[A].to_numpy("float32")
    for y in use + usec:
        try:
            res["features"][y] = one(d, y, X)
        except Exception:
            R.ERR[y] = traceback.format_exc()[-600:]
    R.RES["novelty"] = res
    print("COUNT features %d, not found %d, errors %d" % (len(res["features"]), len(res["not_found"]), len(R.ERR)), flush=True)


if __name__ == "__main__":
    try:
        part()
    except Exception as e:
        R.ERR["part"] = traceback.format_exc()[-1500:]
        print("COUNT failed: %s at line %d" % (type(e).__name__, traceback.extract_tb(e.__traceback__)[-1].lineno), flush=True)
    ok = R.store("novelty")
    print("STORED %d files, %d errors" % (len(R.RES), len(R.ERR)) if ok else "NOT STORED", flush=True)
