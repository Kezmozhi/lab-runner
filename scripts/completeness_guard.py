"""Data completeness guard (Zero-Gap Data Plan, 9 Dec 2026, steps 1 to 3). Research only, not trading advice.

Checks every tracked data source against its daily target and writes one ledger, data/ops/completeness.json, in the lab repo
(checkpoint1). It reads file listings, the intake's own manifests (MANIFEST_ci.json, written by code/collect/daily/ci_intake.py after
each pull) and parquet footers or symbol columns. It never reads an outcome, label or return column, and never writes to the archive.

A session is complete for a source when its file is present, its count is at least FLOOR x the median of the source's previous 20
counted sessions, and it arrived before the deadline. Verdicts: complete, short, missing, pending (deadline not passed yet),
unrecoverable (declared in data/ops/completeness_declared.json with a reason), not_tracked (before the source's tracked_from date).

Counts already read are kept in data/ops/completeness_cache.json (keyed by archive path and size), so a run downloads only new files.
Step 3 (repair): when a recent session of an intake source is missing past its deadline, the guard starts the runner's daily intake for
it (workflow_dispatch with since=), at most 3 attempts, 6 hours apart, recorded in data/ops/completeness_repair.json. The intake only
writes new daily folders, never over an old one. Other sources are reported with the worker that owns their refill.

usage: python3 completeness_guard.py --lab <lab repo checkout> [--full] [--now ISO] [--no-repair]
"""
import argparse, datetime as dt, io, json, os, re, statistics, sys, time
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
REPO = "Kemo2026/microcap-research-archive"
RUNNER = "Kezmozhi/lab-runner"
WINDOW = 30                      # sessions checked every run
REPAIR_RECENT = 5                # the intake is restarted only for gaps among the last 5 sessions
REPAIR_MAX, REPAIR_GAP_H = 3, 6
MEDIAN_N = 20

# NYSE full closures 2023-2027 (weekends are always closed). 5 Dec 2018 and 9 Jan 2025 were special closures.
HOLIDAYS = set("""
2023-01-02 2023-01-16 2023-02-20 2023-04-07 2023-05-29 2023-06-19 2023-07-04 2023-09-04 2023-11-23 2023-12-25
2024-01-01 2024-01-15 2024-02-19 2024-03-29 2024-05-27 2024-06-19 2024-07-04 2024-09-02 2024-11-28 2024-12-25
2025-01-01 2025-01-09 2025-01-20 2025-02-17 2025-04-18 2025-05-26 2025-06-19 2025-07-04 2025-09-01 2025-11-27 2025-12-25
2026-01-01 2026-01-19 2026-02-16 2026-04-03 2026-05-25 2026-06-19 2026-07-03 2026-09-07 2026-11-26 2026-12-25
2027-01-01 2027-01-18 2027-02-15 2027-03-26 2027-05-31 2027-06-18 2027-07-05 2027-09-06 2027-11-25 2027-12-24
""".split())

# Each source: unit 'session' (NYSE days) or 'day' (calendar days); deadline in hours after 16:00 New York on that day (sessions) or
# after midnight New York at the end of that day (days); floor = share of the median of the previous 20 counted sessions.
# tracked_from = first date the current store holds; earlier dates belong to frozen layers and are not this guard's business.
SOURCES = [
    dict(id="prices", label="Daily bars", unit="session", tracked_from="2026-11-03", deadline_h=16, floor=0.90, measure="tickers",
         repair="intake"),
    dict(id="micro_hist", label="Trade and quote summaries", unit="session", tracked_from="2023-10-02", deadline_h=96, floor=0.90,
         measure="tickers", repair="Kaggle back-fill chain (every 4 h) and Colab"),
    dict(id="news", label="News", unit="session", tracked_from="2026-11-03", deadline_h=16, floor=0.60, measure="rows", repair="intake"),
    dict(id="sec", label="SEC filings", unit="session", tracked_from="2026-11-03", deadline_h=16, floor=0.90, measure="rows",
         repair="intake"),
    dict(id="short_volume", label="FINRA short volume", unit="session", tracked_from="2026-11-03", deadline_h=16, floor=0.90,
         measure="rows", repair="intake"),
    dict(id="halts", label="Halts", unit="session", tracked_from="2026-11-03", deadline_h=16, floor=None, measure="files",
         repair="intake"),
    dict(id="reddit", label="Reddit", unit="session", tracked_from="2026-10-26", deadline_h=24, floor=0.70, measure="rows",
         repair="intake for recent days; Reddit gap fill (Arctic Shift) for older"),
    dict(id="stocktwits", label="StockTwits", unit="day", tracked_from="2026-11-18", deadline_h=24, floor=0.70, measure="rows",
         repair="StockTwits collector (no back-fill: live feed only)"),
    dict(id="borrow", label="Borrow", unit="session", tracked_from="2026-10-19", deadline_h=8, floor=None, measure="files",
         repair="none possible: live snapshot only"),
]
INTAKE_FEED = {"news": "news", "sec": "filings", "short_volume": "short"}


def is_session(d):
    return d.weekday() < 5 and d.isoformat() not in HOLIDAYS


def dates_between(a, b, unit):
    out, d = [], a
    while d <= b:
        if unit == "day" or is_session(d):
            out.append(d)
        d += dt.timedelta(days=1)
    return out


def deadline_utc(d, src):
    if src["unit"] == "session":
        base = dt.datetime.combine(d, dt.time(16, 0), ET)
    else:
        base = dt.datetime.combine(d + dt.timedelta(days=1), dt.time(0, 0), ET)
    return (base + dt.timedelta(hours=src["deadline_h"])).astimezone(dt.timezone.utc)


def load_json(path, default):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return default


def dump_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True, default=str)
        f.write("\n")
    os.replace(tmp, path)


class Archive:
    """Listing and small reads of the private archive. Counts are cached by (path, size)."""

    def __init__(self, token, cache):
        from huggingface_hub import HfApi
        self.api, self.token, self.cache = HfApi(token=token), token, cache
        self.sizes = {}

    def list(self, prefix):
        try:
            items = self.api.list_repo_tree(REPO, repo_type="dataset", path_in_repo=prefix, recursive=True)
            out = []
            for i in items:
                if hasattr(i, "size"):
                    self.sizes[i.path] = i.size
                    out.append(i.path)
            return out
        except Exception as e:                       # a missing prefix is an empty listing, not an error of the guard
            if "404" in str(e) or "not found" in str(e).lower():
                return []
            raise

    def _key(self, path):
        return "%s|%s" % (path, self.sizes.get(path))

    def _download(self, path):
        from huggingface_hub import hf_hub_download
        return hf_hub_download(REPO, path, repo_type="dataset", token=self.token, local_dir=os.environ.get("RUNNER_TEMP", "/tmp") + "/cg")

    def json(self, path):
        k = self._key(path)
        if k not in self.cache:
            p = self._download(path)
            with open(p) as f:
                self.cache[k] = {"json": json.load(f)}
            os.remove(p)
        return self.cache[k]["json"]

    def parquet_counts(self, path, symbol_col=True):
        """rows and distinct symbols of one parquet file (footer + the symbol column only)."""
        k = self._key(path)
        if k not in self.cache:
            import pyarrow.parquet as pq
            p = self._download(path)
            pf = pq.ParquetFile(p)
            rows = pf.metadata.num_rows
            tick = None
            if symbol_col:
                names = pf.schema_arrow.names
                col = next((c for c in names if c.lower() in ("symbol", "ticker", "sym")), None)
                if col:
                    tick = int(pf.read(columns=[col]).column(0).unique().__len__())
            self.cache[k] = {"rows": int(rows), "tickers": tick}
            os.remove(p)
        return self.cache[k]

    def chunk_tickers(self, path):
        """distinct symbols per date in a forward daily price chunk (raw adjustment rows only; prices are not read)."""
        k = self._key(path)
        if k not in self.cache:
            import pyarrow.parquet as pq
            p = self._download(path)
            t = pq.read_table(p, columns=["adj", "rows"]).to_pylist()
            per = {}
            for r in t:
                if r["adj"] != "raw":
                    continue
                data = json.loads(r["rows"]) if isinstance(r["rows"], str) else list(r["rows"])
                for x in data:
                    per.setdefault(str(x[1])[:10], set()).add(x[0])
            self.cache[k] = {"by_date": {d: len(s) for d, s in per.items()}}
            os.remove(p)
        return self.cache[k]["by_date"]


def measure_all(arch, lab, first, last, borrow_names=None):
    """{source id: {date iso: {"present": bool, "rows": n|None, "tickers": n|None, "note": str}}}"""
    m = {s["id"]: {} for s in SOURCES}
    upd = arch.list("full_real/updates")
    folders = {}
    for p in upd:
        mm = re.match(r"full_real/updates/daily_(\d{4}-\d{2}-\d{2})/(.+)$", p)
        if mm:
            folders.setdefault(mm.group(1), []).append(mm.group(2))
    lo, hi = first.isoformat(), last.isoformat()
    # intake manifests: prices, news, sec, short volume, halts, reddit (daily folders)
    chunk_by_date = {}
    for day, files in sorted(folders.items()):
        if "MANIFEST_ci.json" in files:
            try:
                man = arch.json("full_real/updates/daily_%s/MANIFEST_ci.json" % day)
            except Exception as e:
                man = {"_error": repr(e)[:120]}
        else:
            man = {}
        feeds = man.get("feeds", {}) if isinstance(man, dict) else {}
        if lo <= day <= hi:
            for sid, feed in INTAKE_FEED.items():
                f = feeds.get(feed)
                if f is not None:
                    m[sid][day] = {"present": True, "rows": f.get("rows"), "tickers": None,
                                   "note": "manifest; %s refused calls" % f.get("refused_calls", 0)}
            hp = "nasdaq/halts.parquet"
            if hp in files:
                m["halts"][day] = {"present": True, "rows": None, "tickers": None, "note": "halts.parquet"}
            rr, notes = 0, []
            for rp in ("reddit/posts.parquet", "reddit/comments.parquet", "reddit_extra/posts.parquet", "reddit_extra/comments.parquet"):
                if rp in files:
                    rr += arch.parquet_counts("full_real/updates/daily_%s/%s" % (day, rp), symbol_col=False)["rows"]
                    notes.append(rp.split("/")[0])
            if notes:
                m["reddit"][day] = {"present": rr > 0, "rows": rr, "tickers": None, "note": "daily folder"}
        for f in files:
            if re.match(r"prices/chunk_[^/]+\.parquet$", f):
                for d, n in arch.chunk_tickers("full_real/updates/daily_%s/%s" % (day, f)).items():
                    chunk_by_date[d] = max(chunk_by_date.get(d, 0), n)
        pf = feeds.get("prices")
        if pf and lo <= day <= hi:
            m["prices"].setdefault(day, {"present": True, "rows": pf.get("rows"), "tickers": None, "note": "manifest"})
    for d, n in chunk_by_date.items():
        if lo <= d <= hi:
            e = m["prices"].setdefault(d, {"present": True, "rows": None, "tickers": None, "note": "chunk"})
            e["tickers"], e["present"] = n, n > 0
    # trade and quote summaries
    for p in arch.list("full_real/micro_hist"):
        mm = re.match(r"full_real/micro_hist/micro_(\d{4}-\d{2}-\d{2})\.parquet$", p)
        if mm and lo <= mm.group(1) <= hi:
            c = arch.parquet_counts(p)
            m["micro_hist"][mm.group(1)] = {"present": c["rows"] > 0, "rows": c["rows"], "tickers": c["tickers"], "note": ""}
    # Reddit: the forward store and any gap-fill folder that names the date
    for prefix in ("social_stream/reddit", "reddit_raw", "gap_fill"):
        for p in arch.list(prefix):
            for d in set(re.findall(r"(\d{4}-\d{2}-\d{2})", p)):
                if lo <= d <= hi and p.endswith(".parquet") and d not in m["reddit"]:
                    c = arch.parquet_counts(p, symbol_col=False)
                    m["reddit"][d] = {"present": c["rows"] > 0, "rows": c["rows"], "tickers": None, "note": p.split("/")[0]}
    for p in arch.list("social_stream/stocktwits"):
        mm = re.match(r"social_stream/stocktwits/(\d{4}-\d{2}-\d{2})\.parquet$", p)
        if mm and lo <= mm.group(1) <= hi:
            c = arch.parquet_counts(p, symbol_col=False)
            m["stocktwits"][mm.group(1)] = {"present": c["rows"] > 0, "rows": c["rows"], "tickers": None, "note": ""}
    # borrow snapshots live in the lab repo (branch main, data/borrow/YYYY-MM/YYYY-MM-DD_HHMM*.csv.gz)
    for name in (borrow_names if borrow_names is not None else borrow_files(lab)):
        d = name[:10]
        if lo <= d <= hi:
            e = m["borrow"].setdefault(d, {"present": True, "rows": 0, "tickers": None, "note": "files"})
            e["rows"] += 1
    return m


def borrow_files(lab):
    import subprocess
    try:
        subprocess.run(["git", "-C", lab, "fetch", "-q", "--depth=1", "origin", "+refs/heads/main:refs/remotes/origin/main"],
                       check=True, capture_output=True, timeout=120)
        out = subprocess.run(["git", "-C", lab, "ls-tree", "-r", "--name-only", "origin/main", "data/borrow"],
                             check=True, capture_output=True, text=True).stdout.split()
        return sorted(os.path.basename(p) for p in out if p.endswith(".csv.gz"))
    except Exception:
        return []


def judge(src, dates, meas, declared, now):
    """verdict per date for one source, in date order."""
    out, history = [], {}
    key = src["measure"]
    for d in dates:
        iso = d.isoformat()
        e = meas.get(iso)
        row = {"date": iso, "rows": None, "tickers": None, "floor": None}
        if iso < src["tracked_from"]:
            row["verdict"] = "not_tracked"
        elif iso in declared:
            row.update(verdict="unrecoverable", note=declared[iso])
        elif e and e["present"]:
            row.update(rows=e["rows"], tickers=e["tickers"], note=e.get("note", ""))
            kind = "tickers" if key == "tickers" and e["tickers"] is not None else "rows"
            val, hist = e[kind], history.setdefault(kind, [])
            row["measured"] = kind
            if src["floor"] is not None and val is not None and len(hist) >= 5:
                med = statistics.median(hist[-MEDIAN_N:])
                row["floor"] = int(src["floor"] * med)
                row["verdict"] = "complete" if val >= row["floor"] else "short"
            else:
                row["verdict"] = "complete"
            if val is not None and row["verdict"] == "complete":
                hist.append(val)
        else:
            row["verdict"] = "pending" if now < deadline_utc(d, src) else "missing"
        out.append(row)
    return out


def dispatch_intake(since, token):
    import urllib.request
    req = urllib.request.Request("https://api.github.com/repos/%s/actions/workflows/lab_daily_intake.yml/dispatches" % RUNNER,
                                 data=json.dumps({"ref": "main", "inputs": {"since": since}}).encode(), method="POST",
                                 headers={"Authorization": "Bearer " + token, "Accept": "application/vnd.github+json"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status
    except Exception as e:
        return getattr(e, "code", -1)


def plan_repairs(ledger, repair_state, now, sessions, allow, token):
    """step 3: restart the intake for a recent missing session (at most 3 tries, 6 h apart); others are listed with their owner."""
    actions, recent = [], {d.isoformat() for d in sessions[-REPAIR_RECENT:]}
    dispatched = False
    for s in SOURCES:
        for r in ledger[s["id"]]:
            if r["verdict"] not in ("missing", "short"):
                continue
            k = "%s|%s" % (s["id"], r["date"])
            st = repair_state.setdefault(k, {"attempts": 0, "first_seen": now.isoformat(), "last": None})
            act = {"source": s["id"], "date": r["date"], "verdict": r["verdict"], "attempts": st["attempts"], "owner": s["repair"]}
            if s["repair"] == "intake" and r["date"] in recent and st["attempts"] < REPAIR_MAX:
                last = dt.datetime.fromisoformat(st["last"]) if st["last"] else None
                if last is None or now - last >= dt.timedelta(hours=REPAIR_GAP_H):
                    if allow and token and not dispatched:
                        prev = [d for d in sessions if d.isoformat() < r["date"]]
                        since = prev[-1].isoformat() if prev else r["date"]
                        code = dispatch_intake(since, token)
                        st["attempts"] += 1
                        st["last"] = now.isoformat()
                        act.update(action="intake restarted (since %s), HTTP %s" % (since, code), attempts=st["attempts"])
                        dispatched = True
                    else:
                        act["action"] = "intake restart due" + ("" if allow else " (repair off)")
            elif s["repair"] == "intake" and st["attempts"] >= REPAIR_MAX:
                act["action"] = "attempts used up: open gap"
            else:
                act["action"] = "reported; refill owner: %s" % s["repair"]
            age_h = (now - dt.datetime.fromisoformat(st["first_seen"])).total_seconds() / 3600
            act["open_hours"] = round(age_h, 1)
            actions.append(act)
    return actions


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--lab", required=True)
    ap.add_argument("--full", action="store_true", help="every date since each source's tracked_from (Sunday run)")
    ap.add_argument("--now", default="")
    ap.add_argument("--no-repair", action="store_true")
    ap.add_argument("--borrow-names", default="", help="a file with one borrow file name per line (when the lab repo has no git remote)")
    a = ap.parse_args(argv)
    t0 = time.time()
    now = dt.datetime.fromisoformat(a.now) if a.now else dt.datetime.now(dt.timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=dt.timezone.utc)
    ops = os.path.join(a.lab, "data", "ops")
    cache = load_json(os.path.join(ops, "completeness_cache.json"), {})
    declared = load_json(os.path.join(ops, "completeness_declared.json"), {})
    repair_state = load_json(os.path.join(ops, "completeness_repair.json"), {})
    today = now.astimezone(ET).date()
    all_sessions = dates_between(dt.date(2023, 10, 2), today, "session")
    window = all_sessions[-WINDOW:]
    first = min(dt.date.fromisoformat(s["tracked_from"]) for s in SOURCES) if a.full else window[0] - dt.timedelta(days=45)
    arch = Archive(os.environ.get("HF_TOKEN"), cache)
    bn = [l.strip() for l in open(a.borrow_names) if l.strip()] if a.borrow_names else None
    meas = measure_all(arch, a.lab, first, today, bn)
    ledger, older = {}, {}
    for s in SOURCES:
        start = max(first, dt.date.fromisoformat(s["tracked_from"]))
        dates = dates_between(start, today, s["unit"])
        rows = judge(s, dates, meas[s["id"]], declared.get(s["id"], {}), now)
        keep_from = window[0].isoformat()
        ledger[s["id"]] = [r for r in rows if r["date"] >= keep_from]
        bad = [r["date"] for r in rows if r["date"] < keep_from and r["verdict"] in ("missing", "short")]
        if bad:
            older[s["id"]] = bad
    actions = plan_repairs(ledger, repair_state, now, all_sessions[-WINDOW:], not a.no_repair,
                           os.environ.get("RUNNER_DISPATCH_TOKEN") or os.environ.get("GITHUB_TOKEN"))
    open_gaps = actions
    counts = {}
    for s in SOURCES:
        for r in ledger[s["id"]]:
            counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
    out = {
        "what": "Data completeness ledger (Zero-Gap Data Plan). Counts only; no outcome, label or return is read. Research only.",
        "generated_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "heartbeat_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode": "full" if a.full else "window",
        "window": [window[0].isoformat(), window[-1].isoformat()],
        "seconds": int(time.time() - t0),
        "counts": counts,
        "open_gaps": open_gaps,
        "older_gaps": older,
        "sources": [dict({k: s[k] for k in ("id", "label", "unit", "tracked_from", "deadline_h", "floor", "measure", "repair")},
                         sessions=ledger[s["id"]]) for s in SOURCES],
    }
    if not a.full:
        prev = load_json(os.path.join(ops, "completeness.json"), {})
        if prev.get("older_gaps") and prev.get("mode") == "full":
            out["older_gaps"] = prev["older_gaps"]
            out["older_gaps_from"] = prev.get("generated_utc")
    dump_json(os.path.join(ops, "completeness.json"), out)
    dump_json(os.path.join(ops, "completeness_cache.json"), cache)
    dump_json(os.path.join(ops, "completeness_repair.json"), repair_state)
    print("COMPLETENESS_RESULT " + json.dumps({"counts": counts, "open_gaps": len(open_gaps), "older": {k: len(v) for k, v in older.items()},
                                               "seconds": out["seconds"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
