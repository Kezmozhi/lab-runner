"""Reddit part of the social stream, on the runner (15 Dec 2026). Research only, not trading advice.

Why: Arctic Shift refuses the site Worker's Cloudflare address (HTTP 429 even at 2 requests an hour since 7 Dec; last good poll
2026-12-07T06:59Z), while it answers this runner. This reads the same 25 subreddits (webapp/worker/social_config.json), posts and comments,
upward from each part's watermark, builds the rows with the Worker's own rules (rows.mjs runs webapp/worker/src/social_text.js) and merges
them into the private archive in the nightly export's format: social_stream/reddit/<UTC day of the item>.parquet (the store's columns plus
t_utc; key symbol, t, source, id; rows already there are kept). One Hugging Face commit per run (state + the touched days).
Modes:
  live      every part from its watermark (state social_stream/_runner/reddit_state.json) to now; polite pacing, stops on 429 and keeps
            the cursors; a time budget per run (a part cut keeps its cursor for the next run)
  backfill  --from/--to UTC days: the items come from the daily Reddit intake already in the archive (full_real/updates/daily_*/reddit and
            reddit_extra, the same Arctic Shift items with full text), so no extra load on Arctic Shift
Prints counts only. usage: HF_TOKEN=... python3 -I reddit_stream.py live|backfill --lab-src DIR [--from D --to D] [--budget-s N]
"""
import os, sys, io, json, time, argparse, subprocess, datetime as dt, tempfile

ARCHIVE = "Kemo2026/microcap-research-archive"
WEB = "Kemo2026/spike-radar-web"
STATE = "social_stream/_runner/reddit_state.json"
AS = "https://arctic-shift.photon-reddit.com/api/%s/search"
UA = "SpikeRadarResearch/1.0 (personal research; runner social stream)"
KEY = ["symbol", "t", "source", "id"]
HERE = os.path.dirname(os.path.abspath(__file__))


RAW_COLS = ["kind", "id", "subreddit", "created_utc", "author_h", "title", "text", "score", "num_comments", "captured_utc", "link_id", "parent_id",
            "permalink", "first_seen_utc", "seen_via", "text_sha"]
HEX64 = __import__("re").compile(r"^[0-9a-f]{64}$")


def ahash(a):
    """(15 Dec, plan audit) authors only as sha256('reddit:' + name), pseudonymous; never the name"""
    import hashlib
    if a is None or (isinstance(a, float) and a != a) or a == "":
        return None
    a = str(a)
    return a if HEX64.match(a) else hashlib.sha256(("reddit:" + a).encode()).hexdigest()


def raw_rows(items, seen_utc, via):
    """every item (no ticker filter): one row per version of its text. score / num_comments only with their capture time"""
    import hashlib
    out = []
    for kind, sub, d in items:
        isp = kind == "posts"
        title = (d.get("title") or "") if isp else None
        text = (d.get("selftext") if isp else d.get("body")) or ""
        lid = d.get("link_id")
        link = ("https://www.reddit.com/r/%s/comments/%s/" % (sub, d["id"])) if isp else \
            ("https://www.reddit.com/r/%s/comments/%s/_/%s/" % (sub, str(lid or "").replace("t3_", ""), d["id"]))
        sc = d.get("score") if seen_utc else None
        nc = d.get("num_comments") if (seen_utc and isp) else None
        out.append({"kind": "post" if isp else "comment", "id": str(d["id"]), "subreddit": sub, "created_utc": int(d["created_utc"]),
                    "author_h": ahash(d.get("author")), "title": title, "text": text,
                    "score": None if sc is None or sc != sc else int(sc), "num_comments": None if nc is None or nc != nc else int(nc),
                    "captured_utc": seen_utc if seen_utc and (sc is not None or nc is not None) else None,
                    "link_id": None if isp else lid, "parent_id": None if isp else d.get("parent_id"), "permalink": link,
                    "first_seen_utc": seen_utc, "seen_via": d.get("_via") or via,
                    "text_sha": hashlib.sha256(((title or "") + "\x00" + text).encode()).hexdigest()[:16]})
    return out


def merge_raw(api, tok, raw, existing):
    """social_stream/reddit_raw/<UTC day of created_utc>.parquet: a version (kind, id, text_sha) already stored is kept as it is (never overwritten);
    a changed text is a new row with its own first_seen_utc. -> {path: (op, new, total, per_kind_new)}"""
    import pandas as pd
    from huggingface_hub import hf_hub_download, CommitOperationAdd
    by, ops = {}, {}
    for r in raw:
        by.setdefault(day_of(r["created_utc"]), []).append(r)
    for day, rs in sorted(by.items()):
        path = "social_stream/reddit_raw/%s.parquet" % day
        new = pd.DataFrame(rs, columns=RAW_COLS)
        old = pd.read_parquet(hf_hub_download(ARCHIVE, path, repo_type="dataset", token=tok)) if path in existing else None
        n0 = 0 if old is None else len(old)
        df = new if old is None else pd.concat([old, new], ignore_index=True)
        df = df.drop_duplicates(subset=["kind", "id", "text_sha"], keep="first")
        if len(df) == n0:
            continue
        added = df.iloc[n0:]
        df = df.sort_values(["created_utc", "kind", "id"]).reset_index(drop=True)
        b = io.BytesIO()
        df.to_parquet(b, index=False)
        ops[day] = (CommitOperationAdd(path, b.getvalue()), len(added), len(df), added["kind"].value_counts().to_dict())
    return ops


def day_of(t):
    return dt.datetime.fromtimestamp(int(t), dt.timezone.utc).strftime("%Y-%m-%d")


def config(src):
    txt = open(os.path.join(src, "social_rules.js"), encoding="utf8").read()
    line = [l for l in txt.splitlines() if l.startswith("export const CONFIG = ")][0]
    return json.loads(line[len("export const CONFIG = "):].rstrip().rstrip(";"))


def universe(api, tok, path):
    from huggingface_hub import hf_hub_download
    try:
        j = json.load(open(hf_hub_download(WEB, "latest/movers_ref.json", repo_type="dataset", token=tok)))
        syms = j["sym"]
    except Exception:
        u = json.load(open(hf_hub_download(WEB, "latest/universe.json", repo_type="dataset", token=tok)))
        i = u["cols"].index("sym")
        syms = [r[i] for r in u["rows"]]
    json.dump({"syms": syms}, open(path, "w"))
    return len(syms)


def to_rows(src, items, uni_path, threads):
    """items [(kind, sub, d)] -> (rows, new threads) through rows.mjs (the Worker's rules)"""
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump({k: v[0] for k, v in threads.items()}, f)
        tp = f.name
    def clean(d):                                             # pandas NaN is not JSON: None
        return {k: (None if isinstance(v, float) and v != v else v) for k, v in d.items()}
    inp = "\n".join(json.dumps({"kind": k, "sub": s, "d": clean(d)}, allow_nan=False) for k, s, d in items) + "\n"
    r = subprocess.run(["node", os.path.join(HERE, "rows.mjs"), src, uni_path, tp], input=inp, capture_output=True, text=True)
    if r.returncode:
        print("rows.mjs failed: " + (r.stderr or "")[-600:], flush=True)
        raise SystemExit(1)
    rows, new = [], {}
    for line in r.stdout.splitlines():
        if not line.strip():
            continue
        o = json.loads(line)
        if "_threads" in o:
            new = o["_threads"]
        else:
            rows.append(o)
    return rows, new


def merge_days(api, tok, rows, log):
    """-> {day: (CommitOperationAdd, n_new, n_total)}"""
    import pandas as pd
    from huggingface_hub import hf_hub_download, CommitOperationAdd
    by = {}
    for r in rows:
        by.setdefault(day_of(r["t"]), []).append(r)
    existing = set(api.list_repo_files(ARCHIVE, repo_type="dataset"))
    ops = {}
    for day, rs in sorted(by.items()):
        path = "social_stream/reddit/%s.parquet" % day
        new = pd.DataFrame(rs)
        new["author"] = new["author"].map(ahash)
        old = pd.read_parquet(hf_hub_download(ARCHIVE, path, repo_type="dataset", token=tok)) if path in existing else None
        hashed_old = False
        if old is not None and "author" in old and old["author"].map(lambda a: a is not None and not (isinstance(a, str) and HEX64.match(a))).any():
            old["author"] = old["author"].map(ahash)       # (plan audit) no raw usernames in files this job writes
            hashed_old = True
        n0 = 0 if old is None else len(old)
        df = new if old is None else pd.concat([old, new], ignore_index=True)
        df = df.drop_duplicates(subset=KEY, keep="first")          # a row already in the archive is kept as it is
        if len(df) == n0 and not hashed_old:
            continue
        df["t_utc"] = pd.to_datetime(df["t"], unit="s", utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        df = df.sort_values(["t", "symbol", "id"]).reset_index(drop=True)
        b = io.BytesIO()
        df.to_parquet(b, index=False)
        ops[day] = (CommitOperationAdd(path, b.getvalue()), len(df) - n0, len(df))
    return ops


def get_json(params, kind, timeout=60):
    import requests
    r = requests.get(AS % kind, params=params, headers={"User-Agent": UA, "Accept": "application/json"}, timeout=timeout)
    j = None
    if r.status_code == 200:
        try:
            j = r.json()
        except ValueError:
            j = None
    return r.status_code, j, r.headers, r.text[:200]


def live(args, api, tok, src, cfg, uni_path, log):
    from huggingface_hub import hf_hub_download
    try:
        st = json.load(open(hf_hub_download(ARCHIVE, STATE, repo_type="dataset", token=tok)))
    except Exception:
        st = {"parts": {}, "threads": {}}
    if args.reset:
        st["parts"] = {}                                              # re-read every part from --start (rows already stored are kept, not doubled)
    now = int(time.time())
    start = int(dt.datetime.fromisoformat(args.start).replace(tzinfo=dt.timezone.utc).timestamp()) if args.start else now - 3600
    subs = [s["name"] for s in cfg["reddit"]["subreddits"]]
    fast = {s["name"] for s in cfg["reddit"]["subreddits"] if s.get("every_minute")}
    # the busy parts first, wallstreetbets comments last (it can take the rest of the budget)
    parts = [(s, k) for s in sorted(subs, key=lambda s: (s not in fast, s == "wallstreetbets")) for k in ("posts", "comments")]
    parts.sort(key=lambda p: p == ("wallstreetbets", "comments"))
    t_end = time.time() + args.budget_s
    items, calls, codes, stop429 = [], 0, {}, False
    for sub, kind in parts:
        key = sub + "/" + kind
        p = st["parts"].get(key) or {"c": start, "ids": []}
        c, ids = int(p["c"]), set(p.get("ids") or [])
        window = 6 * 3600
        while time.time() < t_end and c < now:
            before = min(c + window, now + 60)
            time.sleep(args.pause)
            try:
                code, j, h, txt = get_json({"subreddit": sub, "after": c - 1, "before": before, "sort": "asc", "limit": 100,
                                            "fields": "subreddit," + cfg["reddit"]["fields"][kind]}, kind)
            except Exception:
                code, j, h, txt = "net", None, {}, ""
            calls += 1
            if code != 200:
                codes[str(code)] = codes.get(str(code), 0) + 1
            if code == 429:
                stop429 = True
                break
            if code == 422 and "timeout" in (txt or "").lower() and window > 900:
                window = max(900, window // 4)                        # the archive is busy: a shorter window, and slower
                time.sleep(5)
                continue
            if code != 200 or not j or not isinstance(j.get("data"), list):
                break
            data = [d for d in j["data"] if d and d.get("id") and d.get("created_utc") is not None]
            fresh = [d for d in data if int(d["created_utc"]) > c or (int(d["created_utc"]) == c and d["id"] not in ids)]
            items += [(kind, sub, d) for d in fresh]
            if len(data) < 100:
                if before > now:                                      # reached the present: the newest second's ids stay with the cursor
                    if data:
                        top = max(int(d["created_utc"]) for d in data)
                        if top > c:
                            c, ids = top, set()
                        ids |= {d["id"] for d in data if int(d["created_utc"]) == c}
                    break
                c, ids = before, set()                                # this window is read: the next one
                window = min(window * 2, 6 * 3600)
                continue
            top = max(int(d["created_utc"]) for d in data)
            if top > c:
                c, ids = top, set()
            ids |= {d["id"] for d in data if int(d["created_utc"]) == c}
            if not fresh:
                c, ids = c + 1, set()
        st["parts"][key] = {"c": c, "ids": sorted(ids)[-200:], "p": now}
        if stop429:
            break
    log("live: requests %d, non-200 %s, 429 stop %s, items read %d" % (calls, json.dumps(codes, sort_keys=True), stop429, len(items)))
    return st, items


def intake_items(api, tok, d0, d1, log):
    """the daily intake's posts/comments with created_utc in [d0, d1] (UTC days), deduped by kind+id"""
    import pandas as pd
    from huggingface_hub import hf_hub_download
    lo = int(dt.datetime.fromisoformat(d0).replace(tzinfo=dt.timezone.utc).timestamp())
    hi = int(dt.datetime.fromisoformat(d1).replace(tzinfo=dt.timezone.utc).timestamp()) + 86400
    first = (dt.date.fromisoformat(d0) - dt.timedelta(days=1)).isoformat()
    files = [f for f in api.list_repo_files(ARCHIVE, repo_type="dataset")
             if f.startswith("full_real/updates/daily_") and "/reddit" in f and f.endswith(("posts.parquet", "comments.parquet"))
             and f.split("/")[2][6:16] >= first]
    seen, items = set(), []
    for f in sorted(files):
        df = pd.read_parquet(hf_hub_download(ARCHIVE, f, repo_type="dataset", token=tok))
        df = df[(df["created_utc"] >= lo) & (df["created_utc"] < hi)]
        for r in df.to_dict("records"):
            kind = "posts" if r["kind"] == "post" else "comments"
            k = kind + r["id"]
            if k in seen:
                continue
            seen.add(k)
            d = {"id": r["id"], "created_utc": int(r["created_utc"]), "author": r.get("author"), "score": None if pd.isna(r.get("score")) else int(r["score"])}
            if kind == "posts":
                d.update(title=r.get("title") or "", selftext=r.get("text") or "", link_flair_text=r.get("flair"))
            else:
                d.update(body=r.get("text") or "", link_id=r.get("link_id"), parent_id=r.get("parent_id"))
            d["_via"] = "daily_intake:" + f.split("/")[2]
            if kind == "posts":
                d["num_comments"] = None                               # no capture time in the intake: not kept
            items.append((kind, r["subreddit"], d))
    log("backfill: intake files %d, items %d in %s..%s" % (len(files), len(items), d0, d1))
    return items


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["live", "backfill"])
    ap.add_argument("--lab-src", required=True)
    ap.add_argument("--from", dest="d0")
    ap.add_argument("--to", dest="d1")
    ap.add_argument("--start", default="", help="live: where a part with no state starts (ISO UTC); default an hour back")
    ap.add_argument("--reset", action="store_true")
    ap.add_argument("--budget-s", type=int, default=480)
    ap.add_argument("--pause", type=float, default=1.5)
    a = ap.parse_args(argv)
    from huggingface_hub import HfApi, hf_hub_download, CommitOperationAdd
    tok = os.environ["HF_TOKEN"]
    api = HfApi(token=tok)
    cfg = config(a.lab_src)
    uni = os.path.join(tempfile.mkdtemp(), "u.json")
    log = lambda m: print(m, flush=True)
    log("universe: %d tickers" % universe(api, tok, uni))
    if a.mode == "live":
        st, items = live(a, api, tok, a.lab_src, cfg, uni, log)
    else:
        st, items = None, intake_items(api, tok, a.d0, a.d1, log)
    threads = (st or {}).get("threads", {})
    if a.mode == "backfill":
        try:
            threads = json.load(open(hf_hub_download(ARCHIVE, STATE, repo_type="dataset", token=tok))).get("threads", {})
        except Exception:
            threads = {}
    rows, new = to_rows(a.lab_src, items, uni, threads) if items else ([], {})
    ops = merge_days(api, tok, rows, log)
    for day, (_, n_new, n_tot) in sorted(ops.items()):
        log("day %s: rows with a ticker in this run %d, new %d, total in file %d" % (day, sum(1 for r in rows if day_of(r["t"]) == day), n_new, n_tot))
    seen = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") if a.mode == "live" else None
    existing = set(api.list_repo_files(ARCHIVE, repo_type="dataset"))
    rops = merge_raw(api, tok, raw_rows(items, seen, "arctic_shift_runner"), existing)
    for day, (_, n_new, n_tot, per) in sorted(rops.items()):
        log("raw %s: new versions %d (post %d, comment %d), total in file %d" % (day, n_new, per.get("post", 0), per.get("comment", 0), n_tot))
    commit = [o for o, _, _ in ops.values()] + [v[0] for v in rops.values()]
    if st is not None:
        th = {**threads, **new}
        cut = int(time.time()) - 3 * 86400
        st["threads"] = {k: v for k, v in th.items() if v[1] >= cut}
        st["updated_utc"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        commit.append(CommitOperationAdd(STATE, json.dumps(st, separators=(",", ":")).encode()))
    if commit:
        api.create_commit(ARCHIVE, repo_type="dataset", operations=commit,
                          commit_message="Social stream Reddit (runner, %s): %d ticker rows in %d days, %d raw items in %d days (research only, not trading advice)" % (a.mode, sum(v[1] for v in ops.values()), len(ops), sum(v[1] for v in rops.values()), len(rops)))
    log("done: rows %d, days written %d" % (len(rows), len(ops)))


if __name__ == "__main__":
    main()
