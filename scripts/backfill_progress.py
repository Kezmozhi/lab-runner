"""Back-fill progress readout (proposal, 24 Nov 2026): sessions done per window from the archive's micro_hist/ files and worker heartbeats.
Writes data/ops/backfill_progress.json (path given by --out). Needs HF_TOKEN (read) in the environment; never prints it.
python3 backfill_progress.py --out data/ops/backfill_progress.json"""
import argparse, json, os, datetime as dt
from huggingface_hub import HfApi, hf_hub_download
REPO, OUT = "Kemo2026/microcap-research-archive", "full_real/micro_hist"
WINDOWS = {"dev_A": ("2023-10-02", "2024-09-30"), "dev_B": ("2024-10-01", "2025-05-30")}   # amendment 72
def sessions(a, b):
    """NYSE sessions a..b: the lab's own calendar when the mirror's code can be read, else weekdays (then expected counts are upper bounds)"""
    try:
        import sys; sys.path[:0] = [os.path.dirname(hf_hub_download(REPO, "full_real/colab/code/collect/fill/micro_history.py", repo_type="dataset"))]
        import micro_history as MH; return MH.market_sessions(a, b), "lab calendar"
    except Exception:
        d, x, o = dt.date.fromisoformat(a), dt.date.fromisoformat(b), []
        while d <= x:
            if d.weekday() < 5: o.append(d.isoformat())
            d += dt.timedelta(1)
        return o, "weekdays (upper bound)"
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    api = HfApi(); have = {os.path.basename(f.path)[6:16] for f in api.list_repo_tree(REPO, path_in_repo=OUT, repo_type="dataset") if f.path.endswith(".parquet")}
    marked = set()
    try: marked = {os.path.basename(f.path)[:10] for f in api.list_repo_tree(REPO, path_in_repo=OUT + "/_names", repo_type="dataset")}
    except Exception: pass
    res = {"at_utc": dt.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"), "windows": {}, "workers": {}}
    for k, (lo, hi) in WINDOWS.items():
        ss, cal = sessions(lo, hi); done = [d for d in ss if d in have]
        res["windows"][k] = {"from": lo, "to": hi, "sessions": len(ss), "done": len(done), "with_delisted_names": len([d for d in ss if d in marked]),
                             "oldest_done": min(done) if done else None, "newest_done": max(done) if done else None, "calendar": cal}
    for w in ("colab", "kaggle"):
        try: res["workers"][w] = json.load(open(hf_hub_download(REPO, "%s/_workers/%s.json" % (OUT, w), repo_type="dataset", force_download=True)))
        except Exception: res["workers"][w] = None
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True); json.dump(res, open(a.out, "w"), indent=1)
main()
