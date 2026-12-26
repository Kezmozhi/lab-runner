"""Form 144 of one day: does the SEC's daily index list the day, and which filing dates do the archive's folders hold? Counts only. Not trading advice."""
import os, re, time
import pandas as pd, requests
from huggingface_hub import hf_hub_download
REPO, PRE = "Kemo2026/microcap-research-archive", "full_real/updates"
UA, tok = os.environ["SEC_USER_AGENT"], os.environ["HF_TOKEN"]
r = requests.get("https://www.sec.gov/Archives/edgar/daily-index/2026/QTR4/index.json", headers={"User-Agent": UA}, timeout=60)
print("file list answers", r.status_code)
names = sorted(re.findall(r"form\.(2026(?:11|12)\d\d)\.idx", r.text)) if r.ok else []
print("listed days from 23 Nov:", " ".join(sorted({n for n in names if n >= "20261123"})))
for d in ("20261224", "20261225"):
    time.sleep(0.5); q = requests.get("https://www.sec.gov/Archives/edgar/daily-index/2026/QTR4/form.%s.idx" % d, headers={"User-Agent": UA}, timeout=60)
    print(d, "answers", q.status_code, "AccessDenied" if "AccessDenied" in q.text else "undeclared" if "Undeclared" in q.text else "other")
for f in ("daily_2026-12-17", "daily_2026-12-18", "daily_2026-12-22", "daily_2026-12-23_r3", "daily_2026-12-24"):
    t = pd.read_parquet(hf_hub_download(REPO, "%s/%s/sec/filings.parquet" % (PRE, f), repo_type="dataset", token=tok), columns=["accession", "form", "filing_date"]).drop_duplicates("accession")
    t["d"] = t.filing_date.astype(str).str[:10]; s = t[t.form.isin(["144", "144/A"])]
    print("%s: all forms by filing date %s; Form 144 %s" % (f, t.d.value_counts().sort_index().to_dict(), s.d.value_counts().sort_index().to_dict()), flush=True)
