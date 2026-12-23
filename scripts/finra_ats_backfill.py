"""FINRA OTC Transparency (weekly, by stock and by venue) and the consolidated daily off-exchange volume files -> private archive. Inputs only, no outcome.
Research only, not trading advice. Source: FINRA (api.finra.org otcMarket weeklySummary / weeklySummaryHistoric; cdn.finra.org CNMSshvol). FINRA's terms for
equity data: non-commercial personal use through its API, no account needed. One request at a time, a pause between requests, no key.
  python finra_ats_backfill.py weekly 2023-07-31 2026-11-30      python finra_ats_backfill.py daily 2023-07-31 2026-12-22
Units already on the archive are skipped, so a stopped run goes on. This log is public: counts only."""
import csv, datetime as dt, gzip, io, json, os, sys, time, urllib.error, urllib.request
import pandas as pd
from huggingface_hub import HfApi

REPO, ROOT = "Kemo2026/microcap-research-archive", "full_real/finra_ats"
API = "https://api.finra.org/data/group/otcMarket/name/%s"
PAGE, PAUSE, BUDGET = 5000, 0.35, 5.2 * 3600
T0 = time.time()
KEEP = ["issueSymbolIdentifier", "summaryTypeCode", "MPID", "firmCRDNumber", "marketParticipantName", "totalWeeklyShareQuantity", "totalWeeklyTradeCount",
        "totalNotionalSum", "weekStartDate", "initialPublishedDate", "lastUpdateDate"]
api = HfApi(token=os.environ["HF_TOKEN"])


def call(req, tries=5):
    for k in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=90) as r:
                b = r.read()
                return (gzip.decompress(b) if r.headers.get("Content-Encoding") == "gzip" else b), r.headers
        except urllib.error.HTTPError as e:
            if e.code in (400, 403, 404):
                return None, {"code": str(e.code)}
            err = "HTTP %d" % e.code
        except Exception as e:
            err = type(e).__name__
        time.sleep(5 * (k + 1))
    raise RuntimeError("no answer after %d tries (%s)" % (tries, err))


def week(name, monday):
    rows, off, total = [], 0, None
    while total is None or off < total:
        body = {"limit": PAGE, "offset": off, "compareFilters": [{"compareType": "EQUAL", "fieldName": "weekStartDate", "fieldValue": monday},
                                                                {"compareType": "EQUAL", "fieldName": "tierIdentifier", "fieldValue": "T2"}]}
        b, h = call(urllib.request.Request(API % name, data=json.dumps(body).encode(), headers={"Content-Type": "application/json", "Accept": "application/json", "Accept-Encoding": "gzip"}))
        if b is None or not b.strip():
            return None
        part = json.loads(b)
        if not isinstance(part, list):
            return None
        total = int(h.get("record-total") or 0)
        rows += [[r.get(k) for k in KEEP] for r in part]
        if not part:
            break
        off += len(part)
        time.sleep(PAUSE)
    if not rows:
        return None
    if len(rows) != total:
        raise RuntimeError("%s: %d rows read of %d" % (monday, len(rows), total))
    d = pd.DataFrame(rows, columns=KEEP)
    for c in KEEP[5:8]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    return d


def put(files, msg):
    from huggingface_hub import CommitOperationAdd
    api.create_commit(REPO, [CommitOperationAdd(p, b) for p, b in files], commit_message=msg, repo_type="dataset")


def pq(d):
    f = io.BytesIO(); d.to_parquet(f, index=False, compression="zstd"); return f.getvalue()


def main(kind, lo, hi):
    lo, hi = dt.date.fromisoformat(lo), dt.date.fromisoformat(hi)
    have = {f for f in api.list_repo_files(REPO, repo_type="dataset") if f.startswith(ROOT + "/")}
    out, got, none, stop = [], 0, [], False
    if kind == "weekly":
        d = lo - dt.timedelta(days=lo.weekday())
        while d <= hi:
            p = "%s/weekly/%s.parquet" % (ROOT, d)
            if p not in have:
                if time.time() - T0 > BUDGET:
                    stop = True; break
                x = week("weeklySummaryHistoric", str(d))
                if x is None:
                    x = week("weeklySummary", str(d))
                if x is None:
                    none.append(str(d))
                else:
                    out.append((p, pq(x))); got += 1
                    print("week %d: %d rows, %d stocks, %d s" % (got, len(x), x[KEEP[0]].nunique(), time.time() - T0), flush=True)
                if len(out) >= 13:
                    put(out, "FINRA weekly off-exchange volume by venue: %d weeks (inputs only)" % len(out)); out = []
            d += dt.timedelta(days=7)
    else:
        d, parts = lo, {}
        while d <= hi:
            m = d.strftime("%Y-%m"); p = "%s/daily/%s.parquet" % (ROOT, m)
            if d.weekday() < 5 and p not in have:
                b, _ = call(urllib.request.Request("https://cdn.finra.org/equity/regsho/daily/CNMSshvol%s.txt" % d.strftime("%Y%m%d"), headers={"User-Agent": "research"}))
                if b is not None:
                    r = [x for x in csv.reader(io.StringIO(b.decode("latin-1")), delimiter="|") if len(x) >= 6 and x[0].isdigit()]
                    parts.setdefault(m, []).append(pd.DataFrame([x[:6] for x in r], columns=["date", "symbol", "short", "short_exempt", "total", "market"])); got += 1
                else:
                    none.append(str(d))
                time.sleep(PAUSE)
            d += dt.timedelta(days=1)
        for m, v in parts.items():
            if m == hi.strftime("%Y-%m"):
                continue                                       # the month is not over: read again later
            x = pd.concat(v, ignore_index=True)
            for c in ("short", "short_exempt", "total"):
                x[c] = pd.to_numeric(x[c], errors="coerce")
            out.append(("%s/daily/%s.parquet" % (ROOT, m), pq(x)))
    if out:
        put(out, "FINRA %s off-exchange volume: %d files (inputs only)" % (kind, len(out)))
    print("FINRA_ATS_RESULT " + json.dumps({"kind": kind, "read": got, "no_file": len(none), "last_no_file": none[-3:], "finished": not stop, "minutes": round((time.time() - T0) / 60, 1)}))


if __name__ == "__main__":
    main(*sys.argv[1:4])
