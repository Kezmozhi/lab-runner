"""Weekly Chronos-3 research table (14 Dec 2026 open-model plan, step 4). Research only, not trading advice: NOT a model input until the
lab's normal registered test path; nothing here changes a list, ranking or alert. amazon/chronos-3-small (Apache-2.0; training cutoff
2025-01-15 per its card), zero-shot, CPU. TimesFM is not used (non-commercial licence).
Per stock with >= 120 sessions: context = the last 512 sessions (ending at the latest date in the archive) of log(1+volume) and of daily
range volatility log(high/low) (|log return| when high/low are missing); forecast the next 5 sessions, quantiles 0.1/0.5/0.9.
Output studies/chronos3_v1/<context end date>.parquet: symbol, context_end, horizon, target, q10, q50, q90, model, model_cutoff,
in_sample (context_end <= cutoff; forward forecasts are out of sample). Line CHRONOS_RESULT {...}.
"""
import os, glob, json, time, subprocess
T0 = time.time()
REPO, RT, OUT = "Kemo2026/microcap-research-archive", "dataset", "studies/chronos3_v1/"
MODEL, CUTOFF = "amazon/chronos-3-small", "2025-01-15"
subprocess.run('pip install -q -U huggingface_hub hf_xet pandas pyarrow "chronos-forecasting>=3.0"', shell=True)
import numpy as np, pandas as pd
from huggingface_hub import HfApi, hf_hub_download
def token():
    for pat in ("/kaggle/input/*/hf_token.txt", "/kaggle/input/*/*/hf_token.txt", "/kaggle/input/*/*/*/hf_token.txt"):
        f = sorted(glob.glob(pat))
        if f: return open(f[0]).read().strip()
    raise SystemExit("no token file")
TOK = token(); API = HfApi(token=TOK); FILES = API.list_repo_files(REPO, repo_type=RT)
get = lambda p: hf_hub_download(REPO, p, repo_type=RT, token=TOK)
def pick(cols, *names):
    low = {c.lower(): c for c in cols}
    return next((low[n] for n in names if n in low), None)
frames = []
for f in ["full_real/hist18/daily_hist.parquet"] + sorted(x for x in FILES if x.startswith(("full_real/prices_merged/", "full_real/prices_topup/")) and x.endswith(".parquet")):
    try:
        d = pd.read_parquet(get(f))
    except Exception as e:
        print("skip", f, type(e).__name__); continue
    s, t, v, h, l, c = (pick(d.columns, *n) for n in (("symbol", "ticker", "sym"), ("date", "day", "session", "timestamp"), ("volume", "v", "vol"),
                                                       ("high", "h"), ("low", "l"), ("close", "c", "adj_close")))
    print(f, "columns ->", s, t, v, h, l, c, "rows", len(d))
    if not (s and t and v): continue
    keep = {s: "symbol", t: "date", v: "volume"}
    for a, b in ((h, "high"), (l, "low"), (c, "close")):
        if a: keep[a] = b
    frames.append(d[list(keep)].rename(columns=keep))
# (21 Dec 2026) the merged and top-up price files end 19 Nov 2026; the days after it are only in the daily intake's chunks
# (full_real/updates/daily_*/prices/chunk_*.parquet: rows "adj", "rows" = JSON records of symbol, date, o, h, l, c, v, n, vw). Without them the
# context end stayed 19 Nov, the run found that file done and exited with success and no new file.
def chunk_frame(path):
    import json as _j
    x = pd.read_parquet(path, columns=["adj", "rows"])
    parts = [pd.DataFrame(_j.loads(js), columns=["symbol", "date", "o", "h", "l", "c", "v", "n", "vw"]) for a, js in zip(x["adj"], x["rows"]) if a == "split"]
    if not parts: return None
    d = pd.concat(parts, ignore_index=True)
    return d[["symbol", "date", "v", "h", "l", "c"]].rename(columns={"v": "volume", "h": "high", "l": "low", "c": "close"})
CHUNKS = sorted(x for x in FILES if x.startswith("full_real/updates/daily_") and "/prices/chunk_" in x and x.endswith(".parquet"))
for f in CHUNKS:
    try:
        d = chunk_frame(get(f))
    except Exception as e:
        print("skip", f, type(e).__name__); continue
    if d is not None and len(d):
        for k in ("volume", "high", "low", "close"): d[k] = pd.to_numeric(d[k], errors="coerce")
        frames.append(d)
print("daily intake chunks read:", len(CHUNKS))
px = pd.concat(frames, ignore_index=True)
px["date"] = pd.to_datetime(px["date"], errors="coerce").dt.tz_localize(None).dt.normalize()
px = px.dropna(subset=["date"]).drop_duplicates(["symbol", "date"], keep="last").sort_values(["symbol", "date"])
end = px["date"].max(); p_out = f"{OUT}{end.date()}.parquet"
if p_out in FILES:
    print("CHRONOS_RESULT " + json.dumps({"finished": True, "note": "already done for " + str(end.date())})); raise SystemExit
px["lv"] = np.log1p(px["volume"].clip(lower=0))
if "high" in px and "low" in px:
    px["vol"] = np.log((px["high"] / px["low"]).where((px["low"] > 0) & (px["high"] >= px["low"])))
else:
    px["vol"] = px.groupby("symbol")["close"].transform(lambda s: np.log(s).diff().abs())
n = px.groupby("symbol").size(); last = px.groupby("symbol")["date"].max()
ok = n[(n >= 120)].index.intersection(last[last >= end - pd.Timedelta(days=10)].index)
px = px[px["symbol"].isin(ok)].groupby("symbol").tail(512)
from chronos import Chronos3Pipeline
pipe = Chronos3Pipeline.from_pretrained(MODEL, device_map="cpu")
out = []
for target in ("lv", "vol"):
    ctx = px[["symbol", "date", target]].dropna().rename(columns={"symbol": "id", "date": "timestamp", target: "target"})
    ctx["timestamp"] = ctx.groupby("id").cumcount()   # sessions, not calendar days (no weekend gaps)
    ctx["timestamp"] = pd.Timestamp("2000-01-01") + pd.to_timedelta(ctx["timestamp"], unit="D")
    pr = pipe.predict_df(ctx, prediction_length=5, quantile_levels=[0.1, 0.5, 0.9], id_column="id", timestamp_column="timestamp", target="target")
    pr["horizon"] = pr.groupby("id").cumcount() + 1
    pr = pr.rename(columns={"id": "symbol", "0.1": "q10", "0.5": "q50", "0.9": "q90"})
    pr["target"] = {"lv": "log1p_volume", "vol": "log_high_low_range"}[target]
    out.append(pr[["symbol", "horizon", "target"] + [c for c in ("q10", "q50", "q90") if c in pr.columns]])
res = pd.concat(out, ignore_index=True).assign(context_end=str(end.date()), model=MODEL, model_cutoff=CUTOFF, in_sample=str(end.date()) <= CUTOFF,
                                               note="research table only; not a model input until a registered test")
res.to_parquet("/tmp/c.parquet", index=False)
for k in range(6):   # one commit per weekly run; long back-off on 429 (archive commit limit shared by all lab jobs)
    try:
        API.upload_file(path_or_fileobj="/tmp/c.parquet", path_in_repo=p_out, repo_id=REPO, repo_type=RT, commit_message="Chronos-3 research forecasts (research only, not trading advice)"); break
    except Exception as e:
        code = getattr(getattr(e, "response", None), "status_code", None); print("retry", type(e).__name__, code, flush=True); time.sleep(600 if code == 429 else 60)
print("CHRONOS_RESULT " + json.dumps({"finished": True, "symbols": int(res["symbol"].nunique()), "context_end": str(end.date()), "rows": len(res),
                                      "minutes": round((time.time() - T0) / 60, 1)}))
