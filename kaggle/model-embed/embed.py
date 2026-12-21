"""Weekly embeddings (14 Dec 2026 open-model plan, step 3). Display and research only, not trading advice; never a list, ranking or alert input.
Model google/embeddinggemma-2 (text encoder only, 256-d MRL; fallback Qwen/Qwen3-Embedding-0.6B), CPU. Texts: news (first-seen headlines,
StockTitan headlines, archive news headline+summary), filings (8-K exhibit headline + first 1,500 characters) and Reddit posts.
Units: source x month, newest first, resumable (studies/embeddings_v1/vectors/<source>/<YYYY-MM>.parquet; a month is redone only while it
is the current or last month). Every row: id, source, item_date, ticker, model, model_cutoff, in_sample (item_date <= cutoff: display
and descriptive research only). Outputs after the vectors: near_dup_news.parquet (news within 3 days and cosine >= 0.92 grouped) and
lookalike_stocks.parquet (per ticker, mean vector of its last 180 days of text, 10 nearest tickers). Stops by 11 h. Line EMBED_RESULT {...}.
"""
import os, glob, json, time, subprocess, datetime as dt
T0 = time.time(); STOP = 10.8 * 3600
REPO, RT, OUT = "Kemo2026/microcap-research-archive", "dataset", "studies/embeddings_v1/"
subprocess.run("pip install -q -U huggingface_hub hf_xet sentence-transformers pandas pyarrow", shell=True)
import numpy as np, pandas as pd
from huggingface_hub import HfApi, hf_hub_download
def token():
    for pat in ("/kaggle/input/*/hf_token.txt", "/kaggle/input/*/*/hf_token.txt", "/kaggle/input/*/*/*/hf_token.txt"):
        f = sorted(glob.glob(pat))
        if f: return open(f[0]).read().strip()
    raise SystemExit("no token file")
TOK = token(); API = HfApi(token=TOK); FILES = API.list_repo_files(REPO, repo_type=RT)
get = lambda p: hf_hub_download(REPO, p, repo_type=RT, token=TOK)
PENDING, LAST = {}, [0.0]
def flush(force=False):
    """Batched commits (the archive answers 429 past about 100 commits an hour, shared by all lab jobs): one commit with every pending
    file, at most one every 10 minutes, long back-off on 429."""
    from huggingface_hub import CommitOperationAdd
    if not PENDING or (not force and time.time() - LAST[0] < 600): return
    ops = [CommitOperationAdd(path_in_repo=k, path_or_fileobj=v) for k, v in sorted(PENDING.items())]
    for k in range(6):
        try:
            API.create_commit(REPO, operations=ops, repo_type=RT, commit_message="embeddings: %d files (research only, not trading advice)" % len(ops))
            PENDING.clear(); LAST[0] = time.time(); return
        except Exception as e:
            code = getattr(getattr(e, "response", None), "status_code", None); w = 600 if code == 429 else 60 * (k + 1)
            print("commit retry", type(e).__name__, code, w, flush=True); time.sleep(w)
    raise RuntimeError("commit failed")
def put(local, path, force=False):
    PENDING[path] = open(local, "rb").read(); flush(force)

from sentence_transformers import SentenceTransformer
try:
    MODEL, CUTOFF = "google/embeddinggemma-2", "2025-01-31"   # model card: training data cutoff January 2025
    m = SentenceTransformer(MODEL, device="cpu", token=TOK, truncate_dim=256, config_kwargs={"vision_config": None, "audio_config": None})
    enc = lambda xs: m.encode(xs, prompt_name="Document", batch_size=32, normalize_embeddings=True)
except Exception as e:
    print("embeddinggemma-2 not loaded:", type(e).__name__, str(e)[:200])
    MODEL, CUTOFF = "Qwen/Qwen3-Embedding-0.6B", "2025-06-05"  # not stated on the card; release date used as upper bound
    m = SentenceTransformer(MODEL, device="cpu", truncate_dim=256)
    enc = lambda xs: m.encode(xs, batch_size=32, normalize_embeddings=True)
m.max_seq_length = 256

def rows_news():
    out = []
    for f in sorted(x for x in FILES if x.startswith("full_real/updates/news_first_seen/") and x.endswith(".parquet")):
        for r in pd.read_parquet(get(f)).to_dict("records"):
            out.append(("nfs:" + str(r["id"]), str(r.get("first_seen_utc", ""))[:10], str(r.get("ticker") or ""), str(r.get("title") or "")))
    for f in sorted(x for x in FILES if x.startswith("press_stream/stocktitan/") and x.endswith(".parquet")):
        for r in pd.read_parquet(get(f)).to_dict("records"):
            out.append(("st:" + str(r["id"]), str(r.get("pub_utc") or r.get("seen_utc") or "")[:10], str(r.get("sym") or ""), str(r.get("title") or "")))
    for r in pd.read_parquet(get("full_real/news/news.parquet"), columns=["id", "created_at", "headline", "summary", "symbols"]).to_dict("records"):
        out.append(("an:" + str(r["id"]), str(r.get("created_at") or "")[:10], str(r.get("symbols") or ""), (str(r.get("headline") or "") + ". " + str(r.get("summary") or ""))[:1500]))
    return out
def rows_filings():
    """(22 Dec 2026) the archive's exhibits file ends in October 2026; the daily intake folders hold the later ones (as tagger.py exhibit_files, #88)"""
    out, cols = [], ["cik", "accession", "accepted_et", "file", "headline", "text"]
    fs = [x for x in FILES if x == "full_real/sec/exhibits.parquet"] + sorted(x for x in FILES if x.startswith("full_real/updates/daily_") and x.endswith("/sec/exhibits.parquet"))
    for f in fs:
        for r in pd.read_parquet(get(f), columns=cols).to_dict("records"):
            out.append(("ex:%s:%s" % (r["accession"], r.get("file") or ""), str(r.get("accepted_et") or "")[:10], "cik:" + str(r.get("cik") or ""),
                        (str(r.get("headline") or "") + " | " + str(r.get("text") or ""))[:1500]))
    return out
def rows_reddit():
    out = []
    for f in sorted(x for x in FILES if x.startswith("social_stream/reddit/") and x.endswith(".parquet")):
        for r in pd.read_parquet(get(f)).to_dict("records"):
            out.append(("rs:" + str(r["id"]), str(r.get("t_utc") or "")[:10], str(r.get("symbol") or ""), (str(r.get("title") or "") + "\n" + str(r.get("text") or ""))[:1500]))
    return out

today = dt.date.today(); recent = {today.strftime("%Y-%m"), (today.replace(day=1) - dt.timedelta(days=1)).strftime("%Y-%m")}
done = set(f for f in FILES if f.startswith(OUT)); n_units = 0; finished = True
for src, fn in (("news", rows_news), ("filings", rows_filings), ("reddit", rows_reddit)):
    try: rows = [r for r in fn() if r[1] and len(r[3]) >= 20]
    except Exception as e: print(src, "load failed", type(e).__name__, str(e)[:200]); continue
    df = pd.DataFrame(rows, columns=["id", "item_date", "ticker", "text"]).drop_duplicates("id")
    df["month"] = df["item_date"].str[:7]
    for mo in sorted(df["month"].unique(), reverse=True):
        p = f"{OUT}vectors/{src}/{mo}.parquet"
        if p in done and mo not in recent: continue
        if time.time() - T0 > STOP: finished = False; break
        g = df[df["month"] == mo]
        v = enc(g["text"].tolist()).astype(np.float16)
        o = g.drop(columns=["text", "month"]).assign(source=src, model=MODEL, model_cutoff=CUTOFF, in_sample=g["item_date"] <= CUTOFF, vec=list(v))
        o.to_parquet("/tmp/v.parquet", index=False); put("/tmp/v.parquet", p); n_units += 1
        print(src, mo, len(g), flush=True)

# derived outputs, from all vectors on the archive
flush(force=True)
files = [f for f in API.list_repo_files(REPO, repo_type=RT) if f.startswith(OUT + "vectors/")]
allv = pd.concat([pd.read_parquet(get(f)) for f in files], ignore_index=True)
news = allv[allv["source"] == "news"].sort_values("item_date").reset_index(drop=True)
news = news[news["item_date"] >= (today - dt.timedelta(days=400)).isoformat()].reset_index(drop=True)
X = np.stack(news["vec"].values).astype(np.float32) if len(news) else np.zeros((0, 256), np.float32)
d = pd.to_datetime(news["item_date"], errors="coerce").values.astype("datetime64[D]").astype(np.int64) if len(news) else np.array([])
parent = list(range(len(news)))
def find(i):
    while parent[i] != i: parent[i] = parent[parent[i]]; i = parent[i]
    return i
for i in range(len(news)):
    j = np.searchsorted(d, d[i] + 4)
    if j <= i + 1: continue
    s = X[i + 1:j] @ X[i]
    for k in np.nonzero(s >= 0.92)[0]: parent[find(i + 1 + k)] = find(i)
news["dup_group"] = [find(i) for i in range(len(news))]
grp = news[news.groupby("dup_group")["id"].transform("size") > 1][["dup_group", "id", "item_date", "ticker", "model", "model_cutoff", "in_sample"]]
grp.to_parquet("/tmp/nd.parquet", index=False); put("/tmp/nd.parquet", OUT + "near_dup_news.parquet")
rec = allv[allv["item_date"] >= (today - dt.timedelta(days=180)).isoformat()].copy()
rec["tk"] = rec["ticker"].astype(str).str.split(r"[,\s]+").str[0].str.upper()
rec = rec[rec["tk"].str.len().between(1, 12)]
cent = rec.groupby("tk")["vec"].apply(lambda s: np.mean(np.stack(s.values).astype(np.float32), axis=0))
cent = cent[rec.groupby("tk").size() >= 3]
la = []
if len(cent) > 1:
    C = np.stack(cent.values); C /= np.linalg.norm(C, axis=1, keepdims=True) + 1e-9; S = C @ C.T; np.fill_diagonal(S, -1)
    for i, tk in enumerate(cent.index):
        for j in np.argsort(-S[i])[:10]:
            la.append({"ticker": tk, "lookalike": cent.index[j], "cosine": round(float(S[i, j]), 4)})
pd.DataFrame(la).assign(model=MODEL, window_days=180, note="display/research only").to_parquet("/tmp/la.parquet", index=False)
put("/tmp/la.parquet", OUT + "lookalike_stocks.parquet", force=True)
print("EMBED_RESULT " + json.dumps({"finished": finished, "units": n_units, "model": MODEL, "near_dup_rows": int(len(grp)), "lookalike_rows": len(la),
                                    "minutes": round((time.time() - T0) / 60, 1)}))
