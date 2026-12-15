"""Zero-gap guard blind spots, one-off audit (14 Dec 2026). Research only, not trading advice.

Reads INPUT files only (no outcome, list or performance file) from the private archive and counts, per unit:
  sec_8k_items   SEC day (filing_date): 8-Ks and 8-K/As of the target names, and how many carry their item numbers
  sec_13dg       SEC day: Schedule 13D / 13G filings (and amendments)
  sec_form25     SEC day: Form 25 / 25-NSE (delisting notices)
  short_interest FINRA settlement date: rows (target names) in any intake folder's finra/short_interest.parquet
  news_first_seen New York day: stamps, and the largest gap between stamps 04:00-20:00 New York
Filings are read from every intake folder full_real/updates/daily_*/sec/filings.parquet and de-duplicated by accession (a day's filings
can sit in two folders: the intake overlaps three days).
Output: a table on stdout (counts only), out/blindspots.json, and with --write the backfill manifests
ops/manifests/<source>/<stamp>_backfill.jsonl (code/live/ops/manifest.py format; sources sec_8k_items, sec_13dg, sec_form25,
short_interest_settlement) in ONE archive commit, so the completeness guard can evaluate the history (news first-seen is read from file
names by the guard: report only). HF_TOKEN from the environment only; never printed.
usage: python3 -I scripts/blindspots_audit.py out [--write] [--from 2026-11-02] [--to 2026-12-11]
"""
import os, io, sys, json, argparse, datetime as dt
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem, CommitOperationAdd

REPO = "Kemo2026/microcap-research-archive"
R = "datasets/%s/" % REPO
NY = "America/New_York"


def forms_of(f, kind):
    f = str(f or "").upper().replace("SCHEDULE ", "SC ")
    if kind == "8k":
        return f in ("8-K", "8-K/A")
    if kind == "13dg":
        return "13D" in f or "13G" in f
    if kind == "25":
        return f in ("25", "25-NSE", "25/A", "25-NSE/A")
    return False


def read_cols(fs, path, cols):
    with fs.open(R + path, "rb", block_size=1 << 20) as fh:
        pf = pq.ParquetFile(fh)
        have = [c for c in cols if c in pf.schema_arrow.names]
        return pf.read(columns=have).to_pandas()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--from", dest="frm", default="2026-11-02")
    ap.add_argument("--to", default="2026-12-11")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    tok = os.environ.get("HF_TOKEN", "")
    api, fs = HfApi(token=tok), HfFileSystem(token=tok)
    paths = [f.path for f in api.list_repo_tree(REPO, path_in_repo="full_real/updates", repo_type="dataset", recursive=True)
             if not f.path.startswith("full_real/updates/chatter/")]
    fil = sorted(p for p in paths if p.startswith("full_real/updates/daily_") and p.endswith("/sec/filings.parquet"))
    si = sorted(p for p in paths if p.startswith("full_real/updates/daily_") and p.endswith("/finra/short_interest.parquet"))
    nfs = sorted(p for p in paths if p.startswith("full_real/updates/news_first_seen/") and p.endswith(".parquet"))
    print("files: filings %d, short interest %d, news first-seen %d" % (len(fil), len(si), len(nfs)), flush=True)

    F = []
    for p in fil:
        try:
            d = read_cols(fs, p, ["form", "filing_date", "items", "accession"])
            d["folder"] = p.split("/")[2]
            F.append(d)
        except Exception as e:
            print("unreadable %s: %s" % (p, type(e).__name__), flush=True)
    F = pd.concat(F, ignore_index=True) if F else pd.DataFrame(columns=["form", "filing_date", "items", "accession", "folder"])
    F["filing_date"] = F.filing_date.astype(str).str[:10]
    F = F.drop_duplicates("accession", keep="last")
    S = []
    for p in si:
        try:
            d = read_cols(fs, p, ["settlement_date", "symbol"])
            d["folder"] = p.split("/")[2]
            S.append(d)
        except Exception as e:
            print("unreadable %s: %s" % (p, type(e).__name__), flush=True)
    S = pd.concat(S, ignore_index=True) if S else pd.DataFrame(columns=["settlement_date", "symbol", "folder"])
    S["settlement_date"] = S.settlement_date.astype(str).str[:10]
    N = []
    for p in nfs:
        try:
            d = read_cols(fs, p, ["first_seen_utc", "source"])
            N.append(d)
        except Exception as e:
            print("unreadable %s: %s" % (p, type(e).__name__), flush=True)
    N = pd.concat(N, ignore_index=True) if N else pd.DataFrame(columns=["first_seen_utc", "source"])

    fed = {"2026-11-11", "2026-11-26", "2026-12-25"}                     # SEC (federal) holidays in the window: EDGAR closed
    days = [d for d in pd.bdate_range(a.frm, a.to) if d.strftime("%Y-%m-%d") not in fed]
    rows, man = [], {"sec_8k_items": [], "sec_13dg": [], "sec_form25": [], "short_interest_settlement": []}
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%MZ")
    run = stamp + "_backfill"
    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    def ent(src, unit, rows_, exp=None, read=None, note="", zero_ok=False, path=""):
        st = "ok"
        if rows_ == 0 and not zero_ok:
            st = "short"
        if exp and read is not None and read < exp:
            st = "short"
        return {"source": src, "unit": unit, "path": path, "rows": int(rows_), "cols": None, "names_expected": exp, "names_read": read,
                "cut": [], "status": st, "run_id": run, "writer": "blindspots backfill (counts from the archive)", "collected_utc": now,
                "late_collected": True, "supersedes": None, "note": note}

    for d in days:
        u = d.strftime("%Y-%m-%d")
        x = F[F.filing_date == u]
        k8 = x[x.form.map(lambda f: forms_of(f, "8k"))]
        k8i = int((k8["items"].fillna("").astype(str).str.strip() != "").sum()) if len(k8) else 0
        dg = int(x.form.map(lambda f: forms_of(f, "13dg")).sum()) if len(x) else 0
        f25 = int(x.form.map(lambda f: forms_of(f, "25")).sum()) if len(x) else 0
        rows.append({"unit": u, "filings": len(x), "8k": len(k8), "8k_items": k8i, "13dg": dg, "form25": f25,
                     "folders": ",".join(sorted(set(x.folder)))})
        if len(x):
            man["sec_8k_items"].append(ent("sec_8k_items", u, len(k8), len(k8), k8i, "8-Ks with item numbers / 8-Ks"))
            man["sec_13dg"].append(ent("sec_13dg", u, dg, zero_ok=True))
            man["sec_form25"].append(ent("sec_form25", u, f25, zero_ok=True))
    T = pd.DataFrame(rows)
    print("\nSEC per filing date (target names; de-duplicated across intake folders)")
    print(T.to_string(index=False), flush=True)

    sc = S.groupby("settlement_date").agg(rows=("symbol", "size"), names=("symbol", "nunique"),
                                          folders=("folder", lambda s: ",".join(sorted(set(s))))).reset_index()
    print("\nShort interest per settlement date")
    print(sc.to_string(index=False), flush=True)
    for _, r in sc.iterrows():
        if r.settlement_date >= "2026-10-01":
            man["short_interest_settlement"].append(ent("short_interest_settlement", r.settlement_date, int(r.names), note="names with a row for the settlement date"))

    nrows = []
    if len(N):
        t = pd.to_datetime(N.first_seen_utc, utc=True, errors="coerce").dropna().dt.tz_convert(NY).sort_values()
        for day, g in t.groupby(t.dt.strftime("%Y-%m-%d")):
            lo = pd.Timestamp(day).tz_localize(NY) + pd.Timedelta(hours=4)
            hi = pd.Timestamp(day).tz_localize(NY) + pd.Timedelta(hours=20)
            w = sorted(set(g[(g >= lo) & (g <= hi)]))
            pts = [lo] + w + [hi]
            gap = max((pts[i + 1] - pts[i]).total_seconds() / 60 for i in range(len(pts) - 1))
            nrows.append({"unit": day, "stamps": len(g), "distinct_times": len(set(g)), "in_window": len(w),
                          "first": g.min().strftime("%H:%M"), "last": g.max().strftime("%H:%M"), "max_gap_min_04_20": int(gap)})
    print("\nNews first-seen per New York day")
    print(pd.DataFrame(nrows).to_string(index=False), flush=True)

    json.dump({"sec": rows, "short_interest": sc.to_dict("records"), "news_first_seen": nrows}, open(os.path.join(a.out, "blindspots.json"), "w"),
              indent=1, default=str)
    if a.write:
        ops = [CommitOperationAdd(path_in_repo="ops/manifests/%s/%s.jsonl" % (s, run),
                                  path_or_fileobj="".join(json.dumps(e, sort_keys=True, default=str) + "\n" for e in es).encode())
               for s, es in man.items() if es]
        api.create_commit(REPO, repo_type="dataset", operations=ops,
                          commit_message="backfill manifests %s: SEC 8-K items, 13D/G, Form 25, short interest by settlement (research only)" % run)
        print("\nwrote %d manifest files in one commit" % len(ops), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
