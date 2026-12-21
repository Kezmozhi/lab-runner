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
