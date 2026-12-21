"""Data gap back-fills of 21 Dec 2026 (zero-gap guard, open gaps of the 19 Dec state). Research only, not trading advice. US micro and nano caps.

Input files only: no outcome, list, ranking or performance column is read (the night file only for stock_id, symbol, cik, shares_asof).
Sub-commands (each one archive commit at most, with --write; without it a read-only report):
  news      Alpaca news history (/v1beta1/news) for New York days 14 Nov - 9 Dec 2026 against the items the intake stored; items the
            archive does not hold go to full_real/updates/refill/news_alpaca/<day>__refill_<stamp>/{news,news_symbols}.parquet
            (collected_utc, late_collected=true). Per-day counts by vendor source in the log.
  sec       EDGAR (data.sec.gov submissions of every target CIK) for 3 Nov - 7 Dec 2026: 8-K, Schedule 13D/G and Form 25 filings, rows (same columns as the intake's sec/filings.parquet); filings the archive does not hold go to
            full_real/updates/refill/sec_filings/<stamp>/filings.parquet; backfill manifests ops/manifests/{sec_8k_items,sec_13dg,
            sec_form25}/<stamp>_backfill.jsonl per SEC day (archive + back-filled filings). SEC fair access: a generic User-Agent
            without an e-mail address, at most 8 requests a second.
  auctions  Run manifests for the November sessions from the archive's month file full_real/alpaca/auctions/2026-11.parquet (the writer's
            own day_manifests format); sessions with no print are pulled again from Alpaca /v2/stocks/auctions (SIP) first.
  covers    The SEC cover-page share-count reader: for every night-file stock whose count is older than 120 days, the latest
            10-K/10-Q/20-F/40-F (and amendments) filed after its stored count: dei:EntityCommonStockSharesOutstanding from the inline
            XBRL cover page (tax dei, the context date as end), else the cover text count (tax cover_text, kept apart). Output in the
            lab's share-count format (stock_id, cik, end, filed, form, tax, value) to full_real/share_counts/cover_reader/<stamp>/.
Keys from the environment only (HF_TOKEN, ALPACA_BACKFILL_KEY/ALPACA_BACKFILL_SECRET or ALPACA_KEY_ID/ALPACA_SECRET); never printed.
usage: python3 -I scripts/gaps1221_backfill.py {news|sec|auctions|covers} --lab <checkpoint1 checkout> --out out [--write]
"""
import os, io, re, sys, json, time, argparse, datetime as dt
import pandas as pd
import requests

REPO = "Kemo2026/microcap-research-archive"
R = "datasets/%s/" % REPO
NY = "America/New_York"
UA = os.environ.get("GAPS_SEC_UA") or "microcap-research-client"   # generic, no e-mail (www.sec.gov may refuse it: see covers)
STAMP = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%MZ")
NOW_ISO = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
SEC_HOLIDAYS = {"2026-11-11", "2026-11-26", "2026-12-25"}


def hf():
    from huggingface_hub import HfApi, HfFileSystem
    tok = os.environ.get("HF_TOKEN", "")
    return HfApi(token=tok), HfFileSystem(token=tok)


def ls(api, prefix):
    try:
        return [f.path for f in api.list_repo_tree(REPO, path_in_repo=prefix, repo_type="dataset", recursive=True)]
    except Exception:
        return []


def read_pq(fs, path, cols=None):
    import pyarrow.parquet as pq
    with fs.open(R + path, "rb", block_size=1 << 20) as fh:
        pf = pq.ParquetFile(fh)
        have = [c for c in cols if c in pf.schema_arrow.names] if cols else None
        return pf.read(columns=have).to_pandas()


def pq_bytes(df):
    b = io.BytesIO()
    df.to_parquet(b, index=False)
    return b.getvalue()


def commit(api, adds, msg):
    from huggingface_hub import CommitOperationAdd
    ops = [CommitOperationAdd(path_in_repo=p, path_or_fileobj=(b.encode() if isinstance(b, str) else b)) for p, b in adds.items()]
    for k in range(4):
        try:
            api.create_commit(REPO, repo_type="dataset", operations=ops, commit_message=msg + " (research only, not trading advice)")
            print("archive: one commit, %d files" % len(ops), flush=True)
            return True
        except Exception as e:
            print("archive commit failed (%s), try %d" % (type(e).__name__, k + 1), flush=True)
            time.sleep(30 * (k + 1))
    return False


def manifest_line(src, unit, path, rows, run, exp=None, read=None, zero_ok=True, note=""):
    st = "ok"
    if (rows == 0 and not zero_ok) or (exp and read is not None and read < exp):
        st = "short"
    return {"source": src, "unit": unit, "path": path, "rows": int(rows), "cols": None, "names_expected": exp, "names_read": read, "cut": [],
            "status": st, "run_id": run, "writer": "gaps1221 back-fill (lab-runner)", "collected_utc": NOW_ISO, "late_collected": True,
            "supersedes": None, "note": note}


def jsonl(es):
    return "".join(json.dumps(e, sort_keys=True, default=str) + "\n" for e in es)


def intake_folders(api, lo, hi):
    """daily_<day>[_rN] folders of the intake with lo <= day <= hi"""
    out = set()
    for x in api.list_repo_tree(REPO, path_in_repo="full_real/updates", repo_type="dataset"):
        n = str(x.path).split("/")[-1]
        m = re.match(r"daily_(\d{4}-\d{2}-\d{2})", n)
        if m and lo <= m.group(1) <= hi:
            out.add(n)
    return sorted(out)


# ================================================================== news
class Alpaca:
    def __init__(self):
        k = os.environ.get("ALPACA_BACKFILL_KEY") or os.environ.get("ALPACA_KEY_ID", "")
        s = os.environ.get("ALPACA_BACKFILL_SECRET") or os.environ.get("ALPACA_SECRET", "")
        self.s = requests.Session()
        self.s.headers.update({"APCA-API-KEY-ID": k, "APCA-API-SECRET-KEY": s})
        self.next, self.n = 0.0, 0

    def get(self, url, params):
        for k in range(10):
            w = self.next - time.time()
            if w > 0:
                time.sleep(w)
            self.next = time.time() + 0.4                         # 150 a minute: under the plan's 200
            try:
                r = self.s.get(url, params=params, timeout=90)
            except requests.RequestException:
                time.sleep(5 * (k + 1))
                continue
            self.n += 1
            if r.status_code == 200:
                return r.json()
            if r.status_code in (429,) or r.status_code >= 500:
                time.sleep(min(90, 15 * (k + 1)))
                continue
            raise SystemExit("Alpaca HTTP %d on %s (the run stops; no key printed)" % (r.status_code, url.split("?")[0]))
        raise SystemExit("Alpaca: 10 tries failed on %s" % url.split("?")[0])


def strip_html(h):
    t = re.sub(r"<[^>]+>", " ", h or "")
    return re.sub(r"\s+", " ", t).strip()


def ny_day(s):
    return pd.to_datetime(s, utc=True, errors="coerce").dt.tz_convert(NY).dt.strftime("%Y-%m-%d")


def cmd_news(a, api, fs):
    lo, hi = "2026-11-14", "2026-12-09"
    syms = sorted(set(pd.read_parquet(os.path.join(a.lab, "data/live/slow_inputs.parquet"), columns=["symbol"]).symbol.dropna().astype(str)))
    folders = intake_folders(api, "2026-11-13", "2026-12-12")
    S = []
    for f in folders:
        try:
            d = read_pq(fs, "full_real/updates/%s/news/news.parquet" % f, ["id", "created_at", "source", "symbols"])
            S.append(d)
        except Exception:
            pass
    S = pd.concat(S, ignore_index=True).drop_duplicates("id") if S else pd.DataFrame(columns=["id", "created_at", "source", "symbols"])
    S["day"] = ny_day(S.created_at)
    have = set(S.id.astype(str))
    print("news: %d target symbols; %d intake folders; %d stored items" % (len(syms), len(folders), len(S)), flush=True)
    cl = Alpaca()
    rows = []
    start = pd.Timestamp(lo).tz_localize(NY).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    end = (pd.Timestamp(hi) + pd.Timedelta(days=1)).tz_localize(NY).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    for i in range(0, len(syms), 20):
        p = {"symbols": ",".join(syms[i:i + 20]), "start": start, "end": end, "limit": 50, "sort": "asc", "include_content": "true",
             "exclude_contentless": "false"}
        while True:
            d = cl.get("https://data.alpaca.markets/v1beta1/news", p)
            for x in d.get("news") or []:
                rows.append(dict(id=x.get("id"), created_at=x.get("created_at"), updated_at=x.get("updated_at"), headline=x.get("headline") or "",
                                 summary=(x.get("summary") or "")[:600], author=x.get("author") or "", source=x.get("source") or "",
                                 url=x.get("url") or "", symbols=",".join(x.get("symbols") or []), content=strip_html(x.get("content") or "")[:2500]))
            if not d.get("next_page_token"):
                break
            p["page_token"] = d["next_page_token"]
    A = pd.DataFrame(rows, columns=["id", "created_at", "updated_at", "headline", "summary", "author", "source", "url", "symbols", "content"])
    A = A.drop_duplicates("id")
    A["day"] = ny_day(A.created_at)
    A["stored"] = A.id.astype(str).isin(have)
    print("news: Alpaca served %d items now (%d requests); %d not on the archive" % (len(A), cl.n, int((~A.stored).sum())), flush=True)
    days = pd.date_range(lo, hi).strftime("%Y-%m-%d")
    T = []
    for u in days:
        s, x = S[S.day == u], A[A.day == u]
        T.append({"day": u, "stored": len(s), "alpaca_now": len(x), "new": int((~x.stored).sum()),
                  "stored_sources": json.dumps(s.source.value_counts().to_dict()), "alpaca_sources": json.dumps(x.source.value_counts().to_dict())})
    T = pd.DataFrame(T)
    print(T.to_string(index=False), flush=True)
    T.to_csv(os.path.join(a.out, "news_days.csv"), index=False)
    N = A[~A.stored].drop(columns=["stored"])
    if a.write and len(N):
        adds, keep = {}, set(syms)
        for u, g in N.groupby("day"):
            g = g.drop(columns=["day"]).copy()
            g["published_et"] = pd.to_datetime(g.created_at, utc=True).dt.tz_convert(NY).dt.strftime("%Y-%m-%d %H:%M:%S")
            g["updated_et"] = pd.to_datetime(g.updated_at, utc=True).dt.tz_convert(NY).dt.strftime("%Y-%m-%d %H:%M:%S")
            g["n_symbols"] = g.symbols.str.count(",") + 1
            g["collected_utc"], g["late_collected"] = NOW_ISO, True
            L = g[["id", "symbols"]].assign(symbol=g.symbols.str.split(",")).explode("symbol")
            L = L[L.symbol.isin(keep)][["id", "symbol"]]
            dest = "full_real/updates/refill/news_alpaca/%s__refill_%s" % (u, STAMP)
            adds[dest + "/news.parquet"] = pq_bytes(g)
            adds[dest + "/news_symbols.parquet"] = pq_bytes(L)
            adds["ops/completeness/attempts/%s__news_alpaca__%s.json" % (STAMP, u)] = json.dumps(
                {"ok": True, "reason": "filled", "rows": len(g), "path": dest + "/news.parquet", "note": "Alpaca news history re-pulled 21 Dec "
                 "2026; items the intake did not store (late_collected, no first-seen time)", "writer": "gaps1221 back-fill"})
        adds["ops/completeness/refill_1221/news_alpaca_days.csv"] = T.to_csv(index=False)
        commit(api, adds, "news_alpaca re-pull 14 Nov - 9 Dec 2026: %d items the intake did not store" % len(N))
    elif a.write:
        commit(api, {"ops/completeness/refill_1221/news_alpaca_days.csv": T.to_csv(index=False)},
               "news_alpaca re-pull 14 Nov - 9 Dec 2026: Alpaca serves no item the archive lacks (counts only)")
    print("NEWS_RESULT " + json.dumps({"served": len(A), "new": len(N), "days_with_new": int(N.day.nunique()) if len(N) else 0, "requests": cl.n}))


# ================================================================== SEC
class Sec:
    def __init__(self):
        self.s = requests.Session()
        self.s.headers.update({"User-Agent": UA, "Accept-Encoding": "gzip, deflate"})
        self.next, self.n, self.refused, self.doc_refused = 0.0, 0, 0, 0

    def get(self, url, kind="json"):
        for k in range(6):
            w = self.next - time.time()
            if w > 0:
                time.sleep(w)
            self.next = time.time() + 0.125                       # 8 a second: under SEC's 10
            try:
                r = self.s.get(url, timeout=90)
            except requests.RequestException:
                time.sleep(3 + 5 * k)
                continue
            self.n += 1
            if r.status_code == 200:
                try:
                    return r.json() if kind == "json" else r.content
                except ValueError:
                    return None
            if r.status_code == 404:
                return None
            if r.status_code == 403 and "www.sec.gov" in url:          # the document host refuses an undeclared User-Agent: do not insist
                self.doc_refused += 1
                return None
            if r.status_code == 403:
                self.refused += 1
                if self.refused >= 20:
                    raise SystemExit("SEC refused 20 requests (HTTP 403): the run stops")
            time.sleep(10 + 10 * k)
        return None


def sec_kind(form):
    f = str(form or "").upper().replace("SCHEDULE ", "SC ")
    if f in ("8-K", "8-K/A"):
        return "8k"
    if "13D" in f or "13G" in f:
        return "13dg"
    if f in ("25", "25-NSE", "25/A", "25-NSE/A"):
        return "25"
    return ""


def category(form):
    k = sec_kind(form)
    return {"8k": "8-K current report", "13dg": "large holder (13D/13G)", "25": "delisting (Form 25)"}.get(k, "other")


def rows_from_submissions(cik, j, want):
    rec = ((j or {}).get("filings") or {}).get("recent") or {}
    D = pd.DataFrame(rec)
    if D.empty or "accessionNumber" not in D:
        return pd.DataFrame()
    D = D[D.accessionNumber.isin(want)].copy()
    if D.empty:
        return D
    utc = pd.to_datetime(D.acceptanceDateTime, utc=True, errors="coerce")
    D["cik"] = cik
    D["accepted_utc"] = utc.dt.strftime("%Y-%m-%d %H:%M:%S")
    D["accepted_et"] = utc.dt.tz_convert(NY).dt.strftime("%Y-%m-%d %H:%M:%S")
    D["category"] = D.form.map(category)
    D["items_text"] = ""
    acc = D.accessionNumber.str.replace("-", "", regex=False)
    D["url"] = "https://www.sec.gov/Archives/edgar/data/" + str(int(cik)) + "/" + acc + "/" + D.primaryDocument.fillna("")
    keep = ["cik", "form", "category", "filingDate", "accepted_et", "accepted_utc", "items", "items_text", "primaryDocDescription", "size",
            "accessionNumber", "fileNumber", "url"]
    return D[[c for c in keep if c in D.columns]].rename(columns={"filingDate": "filing_date", "primaryDocDescription": "description",
                                                                  "accessionNumber": "accession", "fileNumber": "file_number"})


def cmd_sec(a, api, fs):
    lo, hi = "2026-11-03", "2026-12-07"                           # every SEC day before the intake's first manifest line (8 Dec)
    folders = intake_folders(api, "2026-11-01", "2026-12-12")
    F = []
    for f in folders:
        try:
            d = read_pq(fs, "full_real/updates/%s/sec/filings.parquet" % f)
            F.append(d)
        except Exception:
            pass
    F = pd.concat(F, ignore_index=True) if F else pd.DataFrame(columns=["cik", "form", "filing_date", "items", "accession"])
    F["filing_date"] = F.filing_date.astype(str).str[:10]
    F = F.drop_duplicates("accession", keep="last")
    targets = set(pd.to_numeric(F.cik, errors="coerce").dropna().astype(int))
    stored = set(F.accession.astype(str))
    cols = list(F.columns)
    print("sec: %d intake folders, %d stored filings, %d target CIKs" % (len(folders), len(F), len(targets)), flush=True)
    import glob
    night = sorted(glob.glob(os.path.join(a.lab, "data/live/night/*.csv.gz")))
    if night:
        targets |= set(pd.to_numeric(pd.read_csv(night[-1], usecols=["cik"]).cik, errors="coerce").dropna().astype(int))
    sec = Sec()
    days = [d.strftime("%Y-%m-%d") for d in pd.bdate_range(lo, hi) if d.strftime("%Y-%m-%d") not in SEC_HOLIDAYS]
    NEW, seen = [], 0
    for n, c in enumerate(sorted(targets)):                        # data.sec.gov submissions: the subject company's list holds the
        j = sec.get("https://data.sec.gov/submissions/CIK%010d.json" % c)   # 13D/G and Form 25 filed about it too
        D = pd.DataFrame((((j or {}).get("filings") or {}).get("recent") or {}))
        if D.empty or "form" not in D:
            continue
        D = D[D.form.map(sec_kind).astype(bool) & D.filingDate.astype(str).between(lo, hi)]
        seen += len(D)
        miss = set(D.accessionNumber) - stored
        if miss:
            NEW.append(rows_from_submissions(c, j, miss))
        if (n + 1) % 500 == 0:
            print("  %d of %d companies, %d 8-K/13D/G/25 filings in the window, %d new" % (n + 1, len(targets), seen, sum(map(len, NEW))), flush=True)
    idx_missing = []
    NEW = pd.concat(NEW, ignore_index=True) if NEW else pd.DataFrame(columns=cols)
    print("sec: %d companies read; %d 8-K/13D/G/25 filings of them in the window; %d back-filled (%d requests)" % (
        len(targets), seen, len(NEW), sec.n), flush=True)
    ALL = pd.concat([F[["form", "filing_date", "items", "accession"]], NEW[["form", "filing_date", "items", "accession"]] if len(NEW) else None],
                    ignore_index=True).drop_duplicates("accession")
    ALL["filing_date"] = ALL.filing_date.astype(str).str[:10]
    ALL["k"] = ALL.form.map(sec_kind)
    run = STAMP + "_backfill"
    man = {"sec_8k_items": [], "sec_13dg": [], "sec_form25": []}
    T = []
    path = "full_real/updates/refill/sec_filings/%s/filings.parquet" % STAMP
    for u in days:
        if u in idx_missing:
            continue
        g = ALL[ALL.filing_date == u]
        k8 = g[g.k == "8k"]
        k8i = int((k8["items"].fillna("").astype(str).str.strip() != "").sum())
        n13, n25 = int((g.k == "13dg").sum()), int((g.k == "25").sum())
        nn = NEW[NEW.filing_date.astype(str).str[:10] == u] if len(NEW) else NEW
        T.append({"day": u, "8k": len(k8), "8k_items": k8i, "13dg": n13, "form25": n25, "backfilled": len(nn)})
        note = "archive + EDGAR back-fill 21 Dec 2026 (data.sec.gov submissions of the target CIKs)"
        man["sec_8k_items"].append(manifest_line("sec_8k_items", u, path, len(k8), run, exp=len(k8), read=k8i, note=note + "; names_read = with item numbers"))
        man["sec_13dg"].append(manifest_line("sec_13dg", u, path, n13, run, note=note))
        man["sec_form25"].append(manifest_line("sec_form25", u, path, n25, run, note=note))
    T = pd.DataFrame(T)
    print(T.to_string(index=False), flush=True)
    T.to_csv(os.path.join(a.out, "sec_days.csv"), index=False)
    if a.write:
        adds = {"ops/manifests/%s/%s.jsonl" % (s, run): jsonl(es) for s, es in man.items() if es}
        if len(NEW):
            N2 = NEW.copy()
            for c in cols:
                if c not in N2.columns:
                    N2[c] = None
            N2 = N2[cols + [c for c in N2.columns if c not in cols]]
            for c in N2.columns:
                if N2[c].dtype == object:
                    N2[c] = N2[c].map(lambda v: "" if v is None or (isinstance(v, float) and pd.isna(v)) else str(v))
            N2["collected_utc"], N2["late_collected"] = NOW_ISO, True
            adds[path] = pq_bytes(N2)
        adds["ops/completeness/refill_1221/sec_days.csv"] = T.to_csv(index=False)
        commit(api, adds, "SEC 8-K items, 13D/G, Form 25 back-fill 3 Nov - 7 Dec 2026 from EDGAR: %d filings, manifests per SEC day" % len(NEW))
    print("SEC_RESULT " + json.dumps({"days": len(T), "backfilled": len(NEW), "index_missing": idx_missing, "requests": sec.n}))


# ================================================================== auctions
def cmd_auctions(a, api, fs):
    month, lo, hi = "2026-11", "2026-11-02", "2026-11-30"
    p = "full_real/alpaca/auctions/%s.parquet" % month
    A = read_pq(fs, p, ["date", "symbol", "side"])
    A["day"] = pd.to_datetime(A.date).dt.strftime("%Y-%m-%d")
    sess = [d.strftime("%Y-%m-%d") for d in pd.bdate_range(lo, hi) if d.strftime("%Y-%m-%d") not in ("2026-11-26",)]
    g = A.groupby("day").agg(prints=("symbol", "size"), names=("symbol", "nunique"))
    med = float(g.names.median()) if len(g) else 0
    T = pd.DataFrame({"day": sess})
    T["prints"] = T.day.map(g.prints).fillna(0).astype(int)
    T["names"] = T.day.map(g.names).fillna(0).astype(int)
    T["under_90pct_median"] = T.names < 0.9 * med
    print("auctions %s: %d prints, median names a session %.0f" % (month, len(A), med), flush=True)
    print(T.to_string(index=False), flush=True)
    T.to_csv(os.path.join(a.out, "auctions_days.csv"), index=False)
    short = list(T[T.under_90pct_median].day)
    adds, run = {}, STAMP + "_auctions_backfill"
    if short:                                                      # pull those sessions again (SIP) for the month's names
        cl = Alpaca()
        syms = sorted(set(A.symbol.astype(str)))
        rows = []
        for d in short:
            s0 = pd.Timestamp(d).tz_localize(NY).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
            s1 = (pd.Timestamp(d) + pd.Timedelta(days=1)).tz_localize(NY).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
            for i in range(0, len(syms), 200):
                prm = {"symbols": ",".join(syms[i:i + 200]), "start": s0, "end": s1, "limit": 10000, "feed": "sip"}
                while True:
                    j = cl.get("https://data.alpaca.markets/v2/stocks/auctions", prm)
                    for sym, ds in (j.get("auctions") or {}).items():
                        for x in ds or []:
                            for side in ("o", "c"):
                                for y in x.get(side) or []:
                                    rows.append((x.get("d"), sym, side, y.get("t"), y.get("x"), y.get("p"), y.get("s"), y.get("c")))
                    if not j.get("next_page_token"):
                        break
                    prm["page_token"] = j["next_page_token"]
        Rf = pd.DataFrame(rows, columns=["date", "symbol", "side", "t", "x", "p", "s", "c"]).drop_duplicates()
        print("auctions: re-pulled %s: %d prints" % (",".join(short), len(Rf)), flush=True)
        if len(Rf):
            Rf["collected_utc"], Rf["late_collected"] = NOW_ISO, True
            rp = "full_real/alpaca/auctions/%s__refill_%s_%s.parquet" % (month, short[0], STAMP)
            adds[rp] = pq_bytes(Rf)
            for d, gg in Rf.groupby(pd.to_datetime(Rf.date).dt.strftime("%Y-%m-%d")):
                T.loc[T.day == d, "names"] = max(int(T.loc[T.day == d, "names"].iloc[0]), int(gg.symbol.nunique()))
    es = [manifest_line("auctions", r.day, p, int(r.prints), run, read=int(r.names), zero_ok=False,
                        note="from the archived month file, 21 Dec 2026 back-fill (names with an auction print)") for r in T.itertuples()]
    if a.write:
        adds["ops/manifests/auctions/%s.jsonl" % run] = jsonl(es)
        commit(api, adds, "auctions November 2026 run manifests from the month file (back-fill 21 Dec)")
    print("AUCTIONS_RESULT " + json.dumps({"sessions": len(T), "short": short, "median_names": med}))


# ================================================================== covers
IX = re.compile(r"<ix:nonfraction\b([^>]*)>(.*?)</ix:nonfraction>", re.I | re.S)
ATTR = re.compile(r'([\w:\-]+)\s*=\s*"([^"]*)"')
CTX = re.compile(r"<xbrli:context\b[^>]*\bid=\"([^\"]+)\"[^>]*>(.*?)</xbrli:context>", re.I | re.S)
INSTANT = re.compile(r"<xbrli:(?:instant|enddate)>\s*([0-9\-]{10})", re.I)
PERIODIC = ("10-K", "10-Q", "10-K/A", "10-Q/A", "10-KT", "20-F", "20-F/A", "40-F", "40-F/A")
MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
TXT = [re.compile(r"(?:as of|at)\s+((?:%s)\s+\d{1,2},?\s+\d{4}),?\s+(?:there were|the registrant had|the registrant has|the company had|we had)\s+"
                  r"([\d,]{5,})\s+(?:shares|ordinary shares|common shares)" % MONTHS, re.I),
       re.compile(r"([\d,]{5,})\s+(?:shares of (?:the registrant's |our )?(?:class a )?common stock|ordinary shares|common shares)[^.]{0,80}?"
                  r"outstanding,?\s+(?:as of|at|on)\s+((?:%s)\s+\d{1,2},?\s+\d{4})" % MONTHS, re.I)]


def ix_count(html):
    """(value, context date, dimensional) from the inline XBRL cover: the non-dimensional dei:EntityCommonStockSharesOutstanding, else the
    sum over the classes (dimensional contexts of one date); None when the page has none"""
    ctx = {}
    for cid, body in CTX.findall(html):
        m = INSTANT.search(body)
        ctx[cid] = (m.group(1) if m else None, "segment" in body.lower())
    plain, dims = [], {}
    for attrs, inner in IX.findall(html):
        at = {k.lower(): v for k, v in ATTR.findall(attrs)}
        if at.get("name", "").lower() != "dei:entitycommonstocksharesoutstanding":
            continue
        txt = re.sub(r"<[^>]+>", "", inner).strip()
        fmt = at.get("format", "").lower()
        if "zerodash" in fmt or "fixed-zero" in fmt:
            v = 0.0
        else:
            digits = re.sub(r"[^\d.,]", "", txt)
            if "numcommadecimal" in fmt or "num-comma-decimal" in fmt:
                digits = digits.replace(".", "").replace(",", ".")
            else:
                digits = digits.replace(",", "")
            try:
                v = float(digits)
            except ValueError:
                continue
        v *= 10 ** int(at.get("scale", "0") or 0)
        d, dim = ctx.get(at.get("contextref", ""), (None, False))
        if d is None:
            continue
        (dims.setdefault(d, []) if dim else plain).append((v, d))
    if plain:
        v, d = max(plain, key=lambda z: z[1])
        return v, d, False
    if dims:
        d = max(dims)
        return sum(v for v, _ in dims[d]), d, True
    return None


def text_count(html):
    t = re.sub(r"<[^>]+>", " ", html[:400000])
    t = re.sub(r"&nbsp;|&#160;|&#xa0;", " ", t, flags=re.I)
    t = re.sub(r"\s+", " ", t)[:60000]
    for i, rx in enumerate(TXT):
        m = rx.search(t)
        if m:
            dd, num = (m.group(1), m.group(2)) if i == 0 else (m.group(2), m.group(1))
            try:
                return float(num.replace(",", "")), pd.Timestamp(dd.replace(",", "")).strftime("%Y-%m-%d")
            except Exception:
                continue
    return None


def cmd_covers(a, api, fs):
    import glob
    today = pd.Timestamp(a.today)
    lim = today - pd.Timedelta(days=120)
    night = sorted(glob.glob(os.path.join(a.lab, "data/live/night/*.csv.gz")))[-1]
    N = pd.read_csv(night, usecols=["stock_id", "symbol", "cik", "shares_asof"])
    N["cnt_asof"] = pd.to_datetime(N.shares_asof, errors="coerce")
    st = N[N.cnt_asof < lim].copy()
    store = os.path.join(a.lab, "data/live/slow_store")
    C = pd.concat([pd.read_parquet(f) for f in [os.path.join(store, "base/counts.parquet")] + sorted(glob.glob(os.path.join(store, "weeks/*/counts.parquet")))],
                  ignore_index=True)
    newest = C.assign(filed=pd.to_datetime(C.filed)).groupby("stock_id").filed.max()
    print("covers: night file %s: %d stocks, %d with a count older than 120 days (before %s)" % (os.path.basename(night), len(N), len(st),
                                                                                                lim.date()), flush=True)
    sec = Sec()
    out, txt, rec = [], [], []
    for r in st.itertuples(index=False):
        base = dict(stock_id=r.stock_id, symbol=r.symbol, count_asof=str(r.cnt_asof.date()) if pd.notna(r.cnt_asof) else "")
        cik = pd.to_numeric(r.cik, errors="coerce")
        if pd.isna(cik):
            rec.append(dict(base, result="no CIK")); continue
        cik = int(cik)
        j = sec.get("https://data.sec.gov/submissions/CIK%010d.json" % cik)
        D = pd.DataFrame((((j or {}).get("filings") or {}).get("recent") or {}))
        if D.empty:
            rec.append(dict(base, result="no SEC submissions")); continue
        D["filingDate"] = pd.to_datetime(D.filingDate, errors="coerce")
        nf = max(newest.get(r.stock_id, pd.Timestamp("1900-01-01")), r.cnt_asof if pd.notna(r.cnt_asof) else pd.Timestamp("1900-01-01"))
        P = D[D.form.isin(PERIODIC) & (D.filingDate > nf)].sort_values("filingDate", ascending=False)
        last6k = D[D.form.isin(("6-K", "6-K/A")) & (D.filingDate > nf)]
        if P.empty:
            lastp = D[D.form.isin(PERIODIC)].filingDate.max()
            why = "no periodic report filed after the stored count (last %s %s)" % (
                "periodic" if pd.notna(lastp) else "none", str(lastp.date()) if pd.notna(lastp) else "")
            if len(last6k):
                why += "; %d 6-K since (6-K covers carry no share count)" % len(last6k)
            rec.append(dict(base, result=why)); continue
        f = P.iloc[0]
        url = "https://www.sec.gov/Archives/edgar/data/%d/%s/%s" % (cik, f.accessionNumber.replace("-", ""), f.primaryDocument)
        raw = sec.get(url, kind="bytes") if sec.doc_refused < 3 else None
        if not raw:
            why = "newer periodic report, document not read (www.sec.gov refuses the generic User-Agent)" if sec.doc_refused else "document not readable"
            rec.append(dict(base, result=why, form=f.form, filed=str(f.filingDate.date()), url=url)); continue
        html = raw.decode("utf-8", "replace")
        got = ix_count(html)
        if got:
            v, d, dim = got
            out.append(dict(stock_id=r.stock_id, cik=cik, end=pd.Timestamp(d), filed=f.filingDate, form=f.form, tax="dei", value=float(v)))
            rec.append(dict(base, result="dei cover count" + (" (sum of classes)" if dim else ""), form=f.form, filed=str(f.filingDate.date()),
                            end=d, value=v, url=url))
            continue
        t = text_count(html)
        if t:
            v, d = t
            txt.append(dict(stock_id=r.stock_id, cik=cik, end=pd.Timestamp(d), filed=f.filingDate, form=f.form, tax="cover_text", value=float(v)))
            rec.append(dict(base, result="cover text count", form=f.form, filed=str(f.filingDate.date()), end=d, value=v, url=url))
        else:
            rec.append(dict(base, result="no count on the cover (no inline XBRL fact, no cover sentence matched)", form=f.form,
                            filed=str(f.filingDate.date()), url=url))
    cols = ["stock_id", "cik", "end", "filed", "form", "tax", "value"]
    O = pd.DataFrame(out, columns=cols)
    X = pd.DataFrame(txt, columns=cols)
    Rc = pd.DataFrame(rec)
    for df in (O, X):
        df["end"], df["filed"] = pd.to_datetime(df.end).astype("datetime64[us]"), pd.to_datetime(df.filed).astype("datetime64[us]")
        df["cik"] = df.cik.astype("int64")
    fresh_dei = set(O[O.end >= lim].stock_id)
    fresh_txt = set(X[X.end >= lim].stock_id) - fresh_dei
    res = {"night_file": os.path.basename(night), "night_names": len(N), "stale_before": len(st), "dei_counts": len(O), "text_counts": len(X),
           "fresh_by_dei": len(fresh_dei), "fresh_by_text_only": len(fresh_txt), "stale_after_dei": len(st) - len(fresh_dei),
           "stale_after_dei_and_text": len(st) - len(fresh_dei) - len(fresh_txt), "requests": sec.n, "documents_refused": sec.doc_refused,
           "results": Rc.result.str.split(" \\(| after| on the").str[0].value_counts().to_dict() if len(Rc) else {}}
    os.makedirs(a.out, exist_ok=True)
    O.to_parquet(os.path.join(a.out, "counts_cover_dei.parquet"), index=False)
    X.to_parquet(os.path.join(a.out, "counts_cover_text.parquet"), index=False)
    Rc.to_csv(os.path.join(a.out, "covers_record.csv"), index=False)
    print(Rc.result.value_counts().head(20).to_string(), flush=True)
    if a.write:
        d = "full_real/share_counts/cover_reader/%s" % STAMP
        commit(api, {d + "/counts_cover_dei.parquet": pq_bytes(O), d + "/counts_cover_text.parquet": pq_bytes(X), d + "/record.csv": Rc.to_csv(index=False),
                     d + "/summary.json": json.dumps(res, indent=1, default=str)},
               "share counts: SEC cover-page reader, %d dei and %d text counts for %d stale stocks" % (len(O), len(X), len(st)))
    print("COVERS_RESULT " + json.dumps(res, default=str))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["news", "sec", "auctions", "covers"])
    ap.add_argument("--lab", default="lab")
    ap.add_argument("--out", default="out")
    ap.add_argument("--today", default=dt.date.today().isoformat())
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    api, fs = hf()
    {"news": cmd_news, "sec": cmd_sec, "auctions": cmd_auctions, "covers": cmd_covers}[a.cmd](a, api, fs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
