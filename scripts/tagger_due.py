"""Exit 0 when the open-model tagger should be pushed: the bake-off has results with a model at >= 85% on the yes/no tags (or winner.json
exists) and this ISO week's tagger hours are below the budget. Research only, not trading advice. env: HF_TOKEN (never printed)."""
import os, sys, json, datetime as dt
from huggingface_hub import HfApi, hf_hub_download
REPO, RT, BUDGET = "Kemo2026/microcap-research-archive", "dataset", float(os.environ.get("TAGGER_WEEK_HOURS", "10"))
tok = os.environ.get("HF_TOKEN") or sys.exit(1)
files = set(HfApi(token=tok).list_repo_files(REPO, repo_type=RT))
res = [f for f in files if f.startswith("studies/model_bakeoff_2026-12-14/results/")]
ok = "studies/model_bakeoff_2026-12-14/winner.json" in files
for f in res:
    r = json.load(open(hf_hub_download(REPO, f, repo_type=RT, token=tok)))
    if "/api-" in f or not r.get("new200") or str(r.get("status", "")).startswith("too_slow"):
        continue
    ok = ok or min(r["new200"][k]["strict_acc"] for k in ("dilution_words", "going_concern_words", "reverse_split_words")) >= 0.85
y, w, _ = dt.date.today().isocalendar()
p = f"studies/model_tags_v1/_budget/{y}-W{w:02d}.json"
used = json.load(open(hf_hub_download(REPO, p, repo_type=RT, token=tok)))["hours"] if p in files else 0.0
print("tagger due:", ok and used < BUDGET - 0.5, "(winner ready: %s, week hours used %.1f of %.0f)" % (ok, used, BUDGET))
sys.exit(0 if ok and used < BUDGET - 0.5 else 1)
