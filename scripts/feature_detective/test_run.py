"""Made-up archive: every part of run.py must run on it and store its tables. No real data."""
import json, os, subprocess, sys, tempfile
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def make(root):
    rng = np.random.default_rng(7)
    cal = pd.bdate_range("2022-01-03", "2025-06-30")
    P, U, S = [], [], []
    for k in range(25):
        sid, stock = "S%03d" % k, "C%05d" % k
        n = len(cal) - int(rng.integers(0, 300))
        d = cal[-n:]
        r = rng.normal(0, 0.06, n); r[rng.random(n) < 0.02] += 0.5
        raw = np.exp(np.cumsum(r) * 0.3) * rng.uniform(0.2, 6)
        fac = np.ones(n)
        if k % 5 == 0:
            cut = n - int(rng.integers(100, 400)); fac[:cut] = 0.1; S.append((sid, d[cut], 0.1))
        c = raw / fac
        h, l, o = c * (1 + np.abs(rng.normal(0, 0.05, n))), c * (1 - np.abs(rng.normal(0, 0.04, n))), c * (1 + rng.normal(0, 0.02, n))
        rv = rng.integers(0, 400000, n).astype(float); rv[rng.random(n) < 0.05] = 0
        nn = np.where(rv > 0, rng.integers(1, 500, n), 0)
        P.append(pd.DataFrame({"sid": sid, "date": d, "o": o, "h": np.maximum(h, np.maximum(o, c)), "l": np.minimum(l, np.minimum(o, c)), "c": c, "v": rv * fac, "n": nn, "vw": raw, "dv": rv * raw, "raw_c": raw, "fac": fac}))
        sh = rng.uniform(2e6, 4e7) / fac
        U.append(pd.DataFrame({"stock_id": stock, "sid": sid, "date": d, "close": raw, "dv20": pd.Series(rv * raw).rolling(20, min_periods=10).mean().to_numpy(), "shares": sh, "mcap": sh * raw, "sec_type": "common", "is_dup": False, "cik": 1000 + k,
                               "spac_shell": False, "member": "in", "sic": 2834.0, "shares_src": "dei", "shares_age": 40}))
    P, U = pd.concat(P, ignore_index=True), pd.concat(U, ignore_index=True)
    S = pd.DataFrame(S, columns=["sid", "eff", "split_ratio"])
    w = lambda p, d: (os.makedirs(os.path.dirname(os.path.join(root, p)), exist_ok=True), d.to_parquet(os.path.join(root, p), index=False))
    w("v11r/stage1/prices_daily.parquet", P); w("v11r/stage1/universe_daily.parquet", U); w("v11/stage1/universe_daily.parquet", U); w("v11r/stage1/splits.parquet", S)
    sys.path.insert(0, HERE)
    import run as R
    sp = U[U["date"] >= "2024-01-02"][["stock_id", "sid", "date", "close", "mcap"]].rename(columns={"stock_id": "stock"}).reset_index(drop=True)
    for f in R.A45 + R.B7:
        sp[f] = rng.normal(0, 1, len(sp)).astype("float32")
    # the 40 inputs of a few rows by run.py's own reading, so that the comparison has equal rows
    w("feature_gate_v1/spine.parquet", sp)
    names = ["sh_chg120", "days_since_rs", "si_now_sh", "si_now_change", "si_now_dtc", "si_sh", "dtc", "si_float", "si_change", "turn5_shares", "turn20_shares", "turn5_float", "float_turn_sessions", "g80_g9", "n30_250", "off_high",
             "lpx", "turnover", "below1_30", "ssr_active", "ten_cent", "band_tier", "t_runner_c20", "r82_r1", "r82_r2", "r82_r3", "r82_r4", "r82_r5", "r82_r6", "r82_r7", "s84_s1_n", "s84_s1_b", "s84_s2_s00", "s84_s2_s01", "s84_s3", "s84_s4", "q106_quiet", "q106_p1_volume_up", "r82_r10", "r82_r12", "h83_h1", "h83_h11", "h83_h14", "f85_f4a", "f85_f4b", "f85_f3", "thin_air60", "pp_s8_90", "fo_reports20", "acc_age", "cash_quarters", "t2_price_under_5", "t_runner_c250", "pos52", "h83_h11", "fa_mates", "si_now_dtc", "late365", "fo_late365", "distress365", "fo_distress365", "rs3y", "supply_open", "t5_supply_or_varprice", "ret60", "ret5", "vol20", "maxup60", "xg_failed_lows10", "stair10", "tax_gap"]
    json.dump({"features": {k: {} for k in names}}, open(os.path.join(root, "feature_gate_v1/card_coverage.json"), "w"))
    c = pd.DataFrame({"row": np.arange(len(sp))})
    for f in names:
        c[f] = rng.uniform(0, 1, len(c)).astype("float32")
    c["days_since_rs"] = 400.0
    for q in ("2024Q1", "2024Q2", "2024Q3", "2024Q4", "2025Q1", "2025Q2"):
        w("feature_gate_v1/card/%s.parquet" % q, c[(pd.DatetimeIndex(sp["date"]).to_period("Q").astype(str) == q)])
    wn = ["pt_sub_dollar", "pt_tiny_value", "ssr_tomorrow", "rs_days_since", "deadline_days", "room_atm", "md_weekday", "wave_days", "pt_rs120", "nw_any3", "nw_fda3", "spark_conversion", "thr_run", "thr_on_list"]
    os.makedirs(os.path.join(root, "feature_wave1_v1"), exist_ok=True)
    json.dump({"features": {k: {} for k in wn}}, open(os.path.join(root, "feature_wave1_v1/coverage.json"), "w"))
    wv = sp[["stock", "date"]].copy(); wv.insert(0, "row", np.arange(len(wv)))
    for f in wn:
        wv[f] = rng.integers(0, 2, len(wv)).astype(float)
    w("feature_wave1_v1/wave1.parquet", wv)
    rec = pd.DataFrame({"stock_id": rng.choice(U["stock_id"].unique(), 500), "available_at": pd.to_datetime(rng.choice(cal, 500)) + pd.Timedelta(hours=17), "ts_quality": "exact", "event_time": pd.to_datetime(rng.choice(cal, 500)), "event_id": np.arange(500), "currentShortPositionQuantity": 1000.0, "previousShortPositionQuantity": 900.0, "stockSplitFlag": "N", "daysToCoverQuantity": 2.0, "averageDailyVolumeQuantity": 500.0,
                        "settlementDate": pd.to_datetime(rng.choice(cal, 500)), "revisionFlag": "N", "changePercent": 1.0, "form": "8-K", "type": "buyback", "short_volume": 10.0, "finra_total_volume": 30.0, "date": pd.to_datetime(rng.choice(cal, 500)), "usable_from": pd.to_datetime(rng.choice(cal, 500)), "accession": ["%018d" % i for i in range(500)], "items": "3.02"})
    w("v11r/stage1/fin_facts.parquet", pd.DataFrame({"cik": [1001, 1002], "field": ["cash", "assets"], "end": pd.to_datetime(["2024-03-31", "2024-06-30"]), "usable_from": pd.to_datetime(["2024-05-15", "2024-08-15"])}))
    w("v11r/stage1/fin_quarterly.parquet", pd.DataFrame({"cik": [1001, 1002], "end": pd.to_datetime(["2024-03-31", "2024-06-30"]), "usable_from": pd.to_datetime(["2024-05-15", "2024-08-15"]), "runway_q": [3.0, 20.0]}))
    for nme in ("filings", "releases", "short_interest", "halts", "form144", "insider", "threshold", "ftd", "short_volume"):
        w("v11r/stage1/records/%s.parquet" % nme, rec)
    w("v11r/stage2/events.parquet", rec)
    w("v11r/stage2/supply_calendar.parquet", pd.DataFrame({"stock_id": ["C00001", "C00002"], "item": ["shelf", "ATM program"], "start": pd.to_datetime(["2024-01-05", "2024-02-01"]), "end": pd.to_datetime(["2027-01-05", "2025-02-01"]), "event_id": [1, 99999]}))
    w("feature_gate_v1/sparks.parquet", sp[["stock", "date"]].sample(frac=0.1, random_state=1))
    for mth in ("2024-11", "2024-12", "2025-03", "2025-04"):
        d0 = sp[sp["date"].dt.to_period("M").astype(str) == mth][["stock", "date", "close"]]
        bb = pd.concat([d0.assign(ts=d0["date"] + pd.Timedelta(minutes=mm), h=d0["close"] * 1.02, c=d0["close"] * 1.01, v=100.0, vw=d0["close"]) for mm in (600, 965, 1000)])
        w("full_real/intraday5m/%s.parquet" % mth, bb.rename(columns={"stock": "stock_id"}).assign(symbol="X")[["stock_id", "symbol", "ts", "h", "c", "v", "vw"]])
    par = sp[["stock", "date"] + R.A45[:6]].head(2000)
    w("new_model_live_v1/parity/alpaca.parquet", par); w("new_model_live_v1/parity/archive.parquet", par); w("new_model_live_v1/parity/base.parquet", par)
    w("sandbox_backup_2026-11-10/v11c_local/lab/s4/daily_features.parquet", U[["stock_id", "date"]])
    w("v11c/stage5/scores_daily.parquet", U[["stock_id", "date"]].assign(float=U["shares"] * 0.6, float_basis="estimated"))


if __name__ == "__main__":
    root, out = tempfile.mkdtemp(), tempfile.mkdtemp()
    make(root)
    env = dict(os.environ, DET_ROOT=root, DET_OUT=out, HF_TOKEN="")
    r = subprocess.run([sys.executable, os.path.join(HERE, "run.py"), "hyp,rules,rebuildc,bars,live,exam"], env=env, capture_output=True, text=True)
    print(r.stdout, r.stderr[-3000:])
    err = json.load(open(os.path.join(out, "errors_hyp_rules_rebuildc_bars_live_exam.json")))
    print(json.dumps(err, indent=1)[:6000])
    need = {"hyp.json", "rules.json", "rebuild3.json", "bars.json", "live.json", "exam.json"}
    assert need <= set(os.listdir(out)), sorted(need - set(os.listdir(out)))
    assert not [k for k in err if not k.startswith('exam_')], list(err)
    print(json.dumps(json.load(open(os.path.join(out, "bars.json"))))[:1500])
    print(json.load(open(os.path.join(out, "rebuild3.json")))[:8])
