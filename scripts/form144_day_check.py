"""Form 144 of one day: the SEC's own daily index against the lab's archive. Counts only. Research only, not trading advice."""
import io, os, re, time
import pandas as pd, requests
from huggingface_hub import HfApi, hf_hub_download
REPO, PRE = "Kemo2026/microcap-research-archive", "full_real/updates"
DAYS = ["2026-12-%02d" % d for d in (14, 15, 16, 17, 18, 21, 22, 23, 24)]
UA, tok = os.environ["SEC_USER_AGENT"], os.environ["HF_TOKEN"]
api = HfApi(token=tok)
folders = [x.path for x in api.list_repo_tree(REPO, path_in_repo=PRE, repo_type="dataset") if re.search(r"/daily_2026-12-(1[4-9]|2\d)", x.path)]
have, ciks, rows = set(), set(), {}
for f in sorted(folders):
    names = {x.path for x in api.list_repo_tree(REPO, path_in_repo=f, recursive=True, repo_type="dataset")}
    get = lambda n: hf_hub_download(REPO, f + n, repo_type="dataset", token=tok) if f + n in names else None
    p, m, q = get("/sec/form144.parquet"), get("/sec/cik_map.csv"), get("/sec/filings.parquet")
    a = pd.read_parquet(p) if p else pd.DataFrame(columns=["accession", "note"])
    have |= set(a.accession.astype(str).str.replace("-", ""))
    if m:
        c = pd.read_csv(m, dtype=str)
        ciks |= {str(int(x)) for x in c[[k for k in c.columns if k.lower() == "cik"][0]].dropna() if str(x).isdigit()}
    n144 = 0
    if q:
        t = pd.read_parquet(q, columns=["accession", "form", "cik"]); n144 = t[t.form.isin(["144", "144/A"])].accession.nunique()
        ciks |= {str(int(x)) for x in t.cik.dropna()}
    print("folder %s: form144 rows %d, filings %d, unreadable %d; listed in its filings file %d; map %s" % (f.rsplit("/", 1)[1], len(a), a.accession.nunique(), int((a.get("note", pd.Series(dtype=str)).fillna("") != "").sum()), n144, bool(m)), flush=True)
print("lab companies %d" % len(ciks))
for d in DAYS:
    r = requests.get("https://www.sec.gov/Archives/edgar/daily-index/2026/QTR4/form.%s.idx" % d.replace("-", ""), headers={"User-Agent": UA}, timeout=60)
    time.sleep(0.5)
    if r.status_code != 200:
        print(d, "index answers", r.status_code); continue
    x = [(m.group(1), m.group(2), m.group(3).replace("-", "")) for m in re.finditer(r"^(\S+(?: \S+)*)\s{2,}.*edgar/data/(\d+)/([\d-]+)\.txt\s*$", r.text, re.M)]
    t = pd.DataFrame(x, columns=["form", "cik", "acc"]); s = t[t.form.isin(["144", "144/A"])]
    mine = set(s[s.cik.isin(ciks)].acc)
    print("%s: all forms %d; Form 144 at the SEC %d; of lab companies %d; of these in the archive %d, not in it %d" % (d, t.acc.nunique(), s.acc.nunique(), len(mine), len(mine & have), len(mine - have)), flush=True)
