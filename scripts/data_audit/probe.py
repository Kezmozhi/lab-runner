"""Structure only: the folders of the archive, and the columns and row numbers of the first and last file of each input folder."""
import collections, pyarrow.parquet as pq
from box import allowed

ROOTS = ("v11r/stage1", "v11r/stage2", "v11/stage1", "v11/stage2", "stage1", "full_real/alpaca", "full_real/daily", "full_real/daily_run", "full_real/events", "full_real/finra", "full_real/ftd", "full_real/intraday5m",
         "full_real/micro_hist", "full_real/nasdaq", "full_real/news", "full_real/prices_", "full_real/prospectus_counts", "full_real/sec", "full_real/share_counts", "full_real/stated_counts", "full_real/susp", "full_real/updates",
         "full_real/forward", "full_real/f144", "full_real/hist18", "full_real/restated", "full_real/intraday/", "contract_clocks", "press_stream", "feature_gate_v1", "feature_wave1_v1", "a115_v1", "new_model_live_v1", "a72/inputs",
         "gap_fill", "missing_tickers", "connected", "older_s2", "of52_older/", "a113_v1/run", "full_real/extraA", "full_real/free", "full_real/risk", "v11c", "models")


def main(box, mode=""):
    info = list(box.api.list_repo_tree("Kemo2026/microcap-research-archive", repo_type="dataset", recursive=True))
    files = [(x.path, getattr(x, "size", 0) or 0) for x in info if hasattr(x, "size")]
    dirs = collections.defaultdict(list)
    for p, s in files:
        dirs[p.rsplit("/", 1)[0] if "/" in p else ""].append((p.rsplit("/", 1)[-1], s))
    tree = {d: {"n": len(v), "bytes": sum(s for _, s in v), "first": min(v)[0], "last": max(v)[0], "kinds": dict(collections.Counter(n.rsplit(".", 1)[-1] for n, _ in v))} for d, v in dirs.items()}
    box.keep("tree.json", tree)
    print("COUNT folders", len(tree), "files", len(files))
    out, n = {}, 0
    roots = ("v11r/stage1", "v11r/stage2", "v11/stage1", "v11/stage2", "stage1", "stage2", "press_stream", "new_model_live_v1", "older_s2", "gap_fill", "missing_tickers", "feature_gate_v1/card", "models", "v11c", "of52_older/", "full_real/susp", "full_real/free", "full_real/daily/", "full_real/intraday/", "a113_v1") if mode.startswith("core") else ROOTS
    for d in sorted(dirs):
        if not d.startswith(roots) or not allowed(d):
            continue
        pqs = sorted(x for x, _ in dirs[d] if x.endswith(".parquet"))
        pick = pqs if len(pqs) <= 40 and d.startswith(("v11r/stage1", "v11r/stage2", "v11/stage1", "full_real/nasdaq", "full_real/news", "full_real/sec", "contract_clocks", "feature_", "full_real/share_counts")) else sorted({pqs[0], pqs[-1]}) if pqs else []
        for x in pick:
            p = d + "/" + x
            if n > 700:
                break
            try:
                f = pq.ParquetFile(box.open(p)); n += 1
                cols = {c.name: str(c.type) for c in f.schema_arrow}
                out[p] = {"rows": f.metadata.num_rows, "columns": cols, "files_in_folder": len(pqs)}
                print("SCHEMA", p, f.metadata.num_rows, " ".join(k + ":" + v.replace(" ", "") for k, v in cols.items())[:1500])
            except Exception as e:
                out[p] = "unreadable " + type(e).__name__; print("FAULT unreadable", p)
    box.keep("probe_core.json" if mode.startswith("core") else "probe.json", out)
    if not mode.endswith("log"):
        box.store()
