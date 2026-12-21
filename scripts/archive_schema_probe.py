"""Prints column names, types, row counts and date ranges (no text content) of archive files the open-model jobs read.
Research only, not trading advice. env: HF_TOKEN (never printed)."""
import os, sys, fnmatch
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download
REPO, RT = "Kemo2026/microcap-research-archive", "dataset"
PATTERNS = sys.argv[1:] or ["full_real/news/news.parquet", "full_real/news/news_symbols.parquet", "full_real/sec/filings.parquet",
    "full_real/sec/exhibits.parquet", "press_stream/stocktitan/2026-12-1*.parquet", "social_stream/reddit/2026-12-07.parquet",
    "full_real/reddit_raw/daily/*", "full_real/reddit_raw/posts/*", "reddit_extra/history/Microcap/*", "full_real/micro_hist/*",
    "full_real/daily/*", "full_real/prices_merged/*", "full_real/updates/news_first_seen/20261213T220524Z.parquet", "full_real/radar/*"]
tok = os.environ["HF_TOKEN"]
if PATTERNS[0] == "--hashes":
    # (22 Dec 2026) the archive's own record of each file: SHA-256, exact bytes, row count and column names; no value is read
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem(token=tok)
    for i in HfApi(token=tok).get_paths_info(REPO, PATTERNS[1:], repo_type=RT):
        print("%s\n  bytes %d sha256 %s" % (i.path, i.size, i.lfs.sha256 if getattr(i, "lfs", None) else "(not LFS)"))
        if i.path.endswith(".parquet"):
            with fs.open("datasets/%s/%s" % (REPO, i.path), "rb") as f:
                m = pq.ParquetFile(f)
                print("  rows %d columns %d: %s" % (m.metadata.num_rows, len(m.schema_arrow.names), ", ".join(m.schema_arrow.names)[:1500]))
    sys.exit(0)
if PATTERNS[0] == "--coef":
    # (22 Dec 2026, amendment 87) is the frozen screen100 pickle the same fit as one stored by the v11r run? coefficients and intercepts only: no score,
    # no row and no label is read; prints yes / no and the largest difference, never a coefficient
    import subprocess, pickle, hashlib, warnings
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "scikit-learn", "lightgbm"], check=True)
    import numpy as np
    warnings.filterwarnings("ignore")
    def fits(o, path="", seen=None):
        seen = set() if seen is None else seen
        if id(o) in seen: return
        seen.add(id(o))
        if hasattr(o, "coef_"): yield path, np.asarray(o.coef_, float).ravel(), np.asarray(o.intercept_, float).ravel(); return
        kids = o.items() if isinstance(o, dict) else enumerate(o) if isinstance(o, (list, tuple)) else vars(o).items() if hasattr(o, "__dict__") else []
        for k, v in kids: yield from fits(v, "%s/%s" % (path, k), seen)
    got = []
    for f in PATTERNS[1:]:
        b = open(hf_hub_download(REPO, f, repo_type=RT, token=tok), "rb").read()
        L = list(fits(pickle.loads(b))); got.append(L)
        print("%s bytes %d sha256 %s linear fits %d" % (f, len(b), hashlib.sha256(b).hexdigest(), len(L)))
        for q, c, i in L: print("   ", q[:80], "coefficients", len(c), "hash", hashlib.sha256(c.tobytes() + i.tobytes()).hexdigest()[:16])
    for q, c, i in got[0]:
        for q2, c2, i2 in got[1]:
            if c.shape == c2.shape:
                print("COMPARE %s vs %s: byte-identical %s; largest difference %.3g" % (q or "/", q2, bool(c.tobytes() == c2.tobytes() and i.tobytes() == i2.tobytes()), max(abs(c - c2).max(), abs(i - i2).max())))
    sys.exit(0)
files = HfApi(token=tok).list_repo_files(REPO, repo_type=RT)
for pat in PATTERNS:
    hits = sorted(f for f in files if fnmatch.fnmatch(f, pat))
    print(f"\n## {pat}: {len(hits)} files; first {hits[:2]} last {hits[-2:]}")
    for f in ([hits[-1]] if hits else []):
        if not f.endswith(".parquet"):
            print("  (not parquet)"); continue
        df = pd.read_parquet(hf_hub_download(REPO, f, repo_type=RT, token=tok))
        print(f"  {f}: rows {len(df)}")
        for c in df.columns:
            s = df[c]; extra = ""
            if "date" in c.lower() or "time" in c.lower() or c.lower() in ("ts", "created", "created_utc", "day"):
                try: extra = f" range {s.min()} .. {s.max()}"
                except Exception: pass
            if s.dtype == object:
                try: extra += f" avg_len {s.astype(str).str.len().mean():.0f}"
                except Exception: pass
            print(f"   - {c}: {s.dtype}{extra}")
