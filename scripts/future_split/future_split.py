"""Does the base below the floors live on an input that knows later splits? RULES.md. Public print: one word."""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "restart_looks"))
import restart_looks as T

OUT, INPUTS = "future_split_v1/result.json", "a72/inputs_w/w_night_main.parquet"
FEAT = ["runner_c20", "runner_c60", "runner_c250", "big_c20", "sess_since_run", "fade_run", "relvol", "relDV", "rng_z", "own_rng250", "gap", "cpos", "ret1", "up3", "max_ret5", "rng", "v5_50", "rng5_50", "dv_5_50", "near_hi20", "pos_rng20", "hl_up5", "dn_streak", "ret5", "ret10", "ret20",
        "ret60", "zero20", "trd20", "vol20d", "off_high", "lndv0", "lpx", "ldv20", "lmcap", "mcap_known", "lshares", "turnover", "sub10c", "hist_n"]
TREES, SEEDS, DEPTHS = dict(learning_rate=0.05, max_iter=300, max_leaf_nodes=31, min_samples_leaf=200), (1, 2, 3), (10, 20)


def area(y, p):
    r = pd.Series(p).rank().to_numpy(); n = y.sum(); return float((r[y == 1].sum() - n * (n + 1) / 2) / (n * (len(y) - n)))


def counts(rows, inputs, quarters=("2024Q3", "2024Q4", "2025Q1", "2025Q2"), trees=TREES, seeds=SEEDS):
    """rows: stock, date, sess, touch30, already, first_touch, first_10, mcap of the Night line's below-floor stocks"""
    from sklearn.ensemble import HistGradientBoostingClassifier
    d = rows.merge(inputs, on=["stock", "date"], how="inner", validate="one_to_one").sort_values(["date", "stock"]).reset_index(drop=True); y = np.where(d["already"] == 1, np.nan, d["touch30"].to_numpy(float))
    with np.errstate(all="ignore"):
        right = (np.expm1(d["lndv0"]) / np.exp(d["lmcap"])).to_numpy(float); k = right / d["turnover"].to_numpy(float)
    off = np.isfinite(k) & ((k > 1.5) | (k < 1 / 1.5)); ok = np.isfinite(y); day = d["date"].to_numpy(); out = {"rows": int(len(d)), "rows_without_inputs": int(len(rows) - len(d))}
    rate = pd.DataFrame({"day": day[ok], "off": off[ok], "y": y[ok]}).groupby(["day", "off"])["y"].mean().unstack().dropna()
    out["later_split"] = {"rows": int(off.sum()), "share": float(off.mean()), "ratio_above_1.5": int((np.isfinite(k) & (k > 1.5)).sum()), "touch_a_day": float(rate[True].mean()) if len(rate) else None, "others_a_day": float(rate[False].mean()) if len(rate) else None}
    X = d[FEAT].to_numpy("float32"); Z = X.copy(); Z[:, FEAT.index("turnover")] = np.where(np.isfinite(right), right, np.nan); q, s = pd.PeriodIndex(d["date"], freq="Q").astype(str).to_numpy(), d["sess"].to_numpy(); res = {}
    fits = {}
    for name, M in (("stored", X), ("right", Z)):
        for seed in seeds:
            p = np.full(len(d), np.nan)
            for u in quarters:
                te = np.flatnonzero(q == u)
                if not len(te):
                    continue
                tr = np.flatnonzero(ok & (s < s[te].min() - T.WINDOW))
                if len(tr) < 5000:
                    continue
                tr = tr[np.random.default_rng(seed).random(len(tr)) < 0.9]; p[te] = HistGradientBoostingClassifier(random_state=seed, **trees).fit(M[tr], y[tr].astype(int)).predict_proba(M[te])[:, 1]
            t = np.isfinite(p); g = pd.DataFrame({"day": day[t], "p": p[t], "stock": d["stock"][t], "y": np.nan_to_num(y[t]), "ok": ok[t], "off": off[t]}).sort_values(["day", "p", "stock"], ascending=[True, False, True], kind="stable"); n = g.groupby("day").cumcount().to_numpy()
            r = {"area": area(y[t & ok], p[t & ok])}
            for z in DEPTHS:
                r["touches_first_%d" % z], r["later_split_among_first_%d" % z] = int(g["y"][n < z].sum()), int(g["off"][n < z].sum())
            m = g[n < 20]; at = {a: T.minutes(np.sort(b.to_numpy())) + T.EVENING for a, b in m.groupby("stock")["day"]}; days = np.unique(day[t]); ev = T.round2_events(d.assign(touch30=y), days, T.EVENING); ev = ev[ev["mcap"] < T.CAP]
            r["new_spikes"], r["named_before_10"] = int(len(ev)), int(sum(bool(((at[a] >= b) & (at[a] < c)).any()) if a in at else False for a, b, c in zip(ev["stock"], ev["at"], ev["start"])))
            fits.setdefault(name, []).append(r)
    mean = {a: {c: float(np.mean([r[c] for r in v])) for c in v[0]} for a, v in fits.items()}; loss = 1 - mean["right"]["touches_first_20"] / mean["stored"]["touches_first_20"]
    return {**out, "fits": fits, "mean": mean, "loss_of_touches_first_20": loss, "answer": "noted" if loss < 0.02 else "marked" if loss <= 0.05 else "rounds not used for a choice"}


if __name__ == "__main__":
    from huggingface_hub import HfApi, hf_hub_download
    REPO, t = "Kemo2026/microcap-research-archive", os.environ["HF_TOKEN"]; api = HfApi(token=t)
    if api.file_exists(REPO, OUT, repo_type="dataset"):
        raise T.DoneBeforeError
    def fetch(p):
        if p not in (T.FILES["night_all_rows"], T.FILES["night_scores"], INPUTS):
            raise T.DataError("a file that this count may not open")
        return hf_hub_download(REPO, p, repo_type="dataset", token=t)
    rows = pd.read_parquet(fetch(T.FILES["night_all_rows"]), columns=T.ROWS); own = pd.read_parquet(fetch(T.FILES["night_scores"]), columns=["stock", "date", "own"])
    for x in (rows, own):
        x["stock"], x["date"] = x["stock"].astype(str), pd.to_datetime(x["date"]).astype("datetime64[ns]")
    rows = rows[rows["date"] <= T.CAL_LAST]; rows["sess"] = np.searchsorted(np.sort(rows["date"].unique()), rows["date"].to_numpy()); rows = rows.merge(own[own["own"] == "below"][["stock", "date"]], on=["stock", "date"], how="inner")
    I = pd.read_parquet(fetch(INPUTS), columns=["stock_id", "date"] + FEAT, filters=[("date", ">=", pd.Timestamp("2024-01-01")), ("date", "<=", T.CAL_LAST)]).rename(columns={"stock_id": "stock"}); I["stock"], I["date"] = I["stock"].astype(str), pd.to_datetime(I["date"]).astype("datetime64[ns]")
    I = I.drop_duplicates(["stock", "date"], keep=False); json.dump(counts(rows, I), open("/tmp/fs.json", "w"), indent=1, allow_nan=False)
    api.upload_file(path_or_fileobj="/tmp/fs.json", path_in_repo=OUT, repo_id=REPO, repo_type="dataset"); print("STORED")
