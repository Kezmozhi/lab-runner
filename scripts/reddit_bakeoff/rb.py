"""Reddit reading bake-off (15 Dec 2026), runner side. Research only, not trading advice. Inference only: no model is trained on Reddit text.

  draw    draws the items (seed 20261215) from the archive's daily Reddit store (full_real/updates/daily_2026-12-0*/reddit and
          daily_2026-12-1*/reddit, posts + comments), with the lab's ticker rules (code/live/refresh_slow_inputs.py reddit_ticker_rules() /
          mentions(), read from code/colab/run_reddit_G_topup.txt of the lab checkout). 200 main items (about 100 posts, 100 comments, at
          least 40 comments that only make sense with their parent post) plus a 40-item stratum whose ticker is an ambiguous common word or
          short ticker. At most 3 items per ticker. No author or user name is kept. Uploads studies/reddit_bakeoff_2026-12-15/inputs/items.json
          to the archive and copies it to the private lab repo's transfer branch (for the labellers).
  upload  copies a labels file from the private transfer branch to the archive inputs/ (byte for byte) and prints its SHA-256.
  score   scores the Kaggle run (units/<model>.json) against the locked labels; writes summary.json to the archive and to the transfer branch.
Logs print counts and SHA-256 only: never Reddit text, user names or tickers (the runner is public).
"""
import os, re, io, sys, json, zlib, base64, random, hashlib, argparse, urllib.request

ARCHIVE = "Kemo2026/microcap-research-archive"
OUT = "studies/reddit_bakeoff_2026-12-15/"
LAB = "Kemo-Stock/microcap-signal-lab-data"
XFER = "xfer/reddit-bakeoff-2026-12-15"
SEED = 20261215
FIELDS = ["about_company", "stance", "claim", "hype", "coordination", "sarcasm", "rumor"]
REPORT_BAR = {"rumor": 0.85}   # reported against 85%, decides nothing this round
BAR = {"about_company": 0.85, "hype": 0.85, "coordination": 0.85, "stance": 0.75}
LOCK_URL = "https://raw.githubusercontent.com/Kezmozhi/lab-runner/main/docs/reddit_bakeoff_2026-12-15_LOCK.md"


def log(m):
    print(m, flush=True)


def sha(b):
    return hashlib.sha256(b).hexdigest()


# ---------- private transfer branch (GitHub contents API, LAB_REPO_TOKEN) ----------
def gh(method, path, body=None):
    req = urllib.request.Request("https://api.github.com/repos/%s/%s" % (LAB, path), method=method,
                                 data=None if body is None else json.dumps(body).encode(),
                                 headers={"Authorization": "Bearer " + os.environ["LAB_REPO_TOKEN"], "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read() or b"{}")


def xfer_put(name, data):
    try:
        gh("GET", "git/ref/heads/" + XFER)
    except Exception:
        base = gh("GET", "git/ref/heads/live")["object"]["sha"]
        gh("POST", "git/refs", {"ref": "refs/heads/" + XFER, "sha": base})
    blob_sha = None
    try:
        blob_sha = gh("GET", "contents/reddit_bakeoff/%s?ref=%s" % (name, XFER.replace("/", "%2F")))["sha"]
    except Exception:
        pass
    body = {"message": "reddit bake-off transfer: %s (research only, not trading advice)" % name, "branch": XFER,
            "content": base64.b64encode(data).decode()}
    if blob_sha:
        body["sha"] = blob_sha
    gh("PUT", "contents/reddit_bakeoff/" + name, body)


def xfer_get(name):
    meta = gh("GET", "contents/reddit_bakeoff/%s?ref=%s" % (name, XFER.replace("/", "%2F")))
    req = urllib.request.Request("https://api.github.com/repos/%s/git/blobs/%s" % (LAB, meta["sha"]),
                                 headers={"Authorization": "Bearer " + os.environ["LAB_REPO_TOKEN"], "Accept": "application/vnd.github.raw"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


# ---------- archive ----------
def hf():
    from huggingface_hub import HfApi
    return HfApi(token=os.environ["HF_TOKEN"])


def hf_get(path):
    from huggingface_hub import hf_hub_download
    return open(hf_hub_download(ARCHIVE, path, repo_type="dataset", token=os.environ["HF_TOKEN"]), "rb").read()


def hf_put(files, msg):
    from huggingface_hub import CommitOperationAdd
    hf().create_commit(ARCHIVE, repo_type="dataset", commit_message=msg + " (research only, not trading advice)",
                       operations=[CommitOperationAdd(path_in_repo=OUT + k, path_or_fileobj=v) for k, v in files.items()])


# ---------- the lab's ticker rules (copied from code/live/refresh_slow_inputs.py) ----------
def reddit_ticker_rules(lab):
    src = open(os.path.join(lab, "code", "colab", "run_reddit_G_topup.txt")).read()
    tick = set(zlib.decompress(base64.b64decode(re.search(r'^TICKERS = "([^"]+)"', src, flags=re.M).group(1))).decode().split("\n"))
    stop = set(re.search(r'^STOP = set\("""(.*?)"""', src, flags=re.M | re.S).group(1).split())
    return tick, stop


def mentions(text, tick, stop):
    cash = {m.upper() for m in re.findall(r"\$([A-Za-z]{1,5})\b", text or "")}
    cash = {c for c in cash if c in tick or len(c) >= 3}
    bare = {m for m in re.findall(r"\b([A-Z]{2,5})\b", text or "") if m in tick and m not in stop}
    return cash | bare


def amb_mentions(text, amb):
    """ambiguous stratum: a universe ticker that is a stop word (common word) or at most 2 letters, written in capitals or as a cashtag"""
    cash = {m.upper() for m in re.findall(r"\$([A-Za-z]{1,5})\b", text or "")}
    bare = set(re.findall(r"\b([A-Z]{1,5})\b", text or ""))
    return (cash | bare) & amb


def clean(s):
    s = (s or "").strip()
    return "" if s in ("[deleted]", "[removed]") else s


def draw(a):
    import pandas as pd
    tick, stop = reddit_ticker_rules(a.lab)
    tick.discard("")
    amb = {t for t in tick if t in stop or len(t) <= 2}
    files = sorted(f for f in hf().list_repo_files(ARCHIVE, repo_type="dataset")
                   if re.match(r"full_real/updates/daily_2026-12-[01]\d[^/]*/reddit/(posts|comments)\.parquet$", f)
                   and (f.split("/")[2].startswith("daily_2026-12-0") or f.split("/")[2].startswith("daily_2026-12-1")))
    parent_files = sorted(f for f in hf().list_repo_files(ARCHIVE, repo_type="dataset")
                          if re.match(r"full_real/updates/daily_2026-1[12]-\d\d[^/]*/reddit(_extra)?/posts\.parquet$", f))
    posts, comments, parents = {}, {}, {}
    for f in parent_files:
        df = pd.read_parquet(io.BytesIO(hf_get(f)))
        for r in df.to_dict("records"):
            parents.setdefault(r["id"], (clean(r.get("title")), clean(r.get("text"))))
    for f in files:
        df = pd.read_parquet(io.BytesIO(hf_get(f)))
        for r in df.to_dict("records"):
            d = {"id": str(r["id"]), "subreddit": str(r["subreddit"]), "title": clean(r.get("title")), "text": clean(r.get("text")),
                 "link_id": str(r.get("link_id") or ""), "created_utc": int(r["created_utc"])}       # author is never read
            (posts if r["kind"] == "post" else comments).setdefault(d["id"], d)
    log("files %d, posts %d, comments %d, parent posts %d" % (len(files), len(posts), len(comments), len(parents)))

    def ptext(p):
        return (p["title"] + "\n\n" + p["text"]).strip()[:1500]

    def pctx(c):
        pid = c["link_id"][3:] if c["link_id"].startswith("t3_") else c["link_id"]
        if pid not in parents:
            return None
        t, body = parents[pid]
        return (t + " | " + body[:600]).strip(" |")

    pools = {"post": [], "comment_direct": [], "comment_context": [], "amb_post": [], "amb_comment": []}
    for p in sorted(posts.values(), key=lambda x: x["id"]):
        txt = ptext(p)
        if len(txt) < 20:
            continue
        for t in sorted(mentions(txt, tick, stop)):
            pools["post"].append((p, "post", t, txt, ""))
        for t in sorted(amb_mentions(txt, amb) - mentions(txt, tick, stop)):
            pools["amb_post"].append((p, "post", t, txt, ""))
    for c in sorted(comments.values(), key=lambda x: x["id"]):
        txt = c["text"][:1000]
        ctx = pctx(c)
        if len(txt) < 3 or ctx is None:
            continue
        own = mentions(txt, tick, stop)
        for t in sorted(own):
            pools["comment_direct"].append((c, "comment", t, txt, ctx))
        if not own and len(txt) <= 400:
            for t in sorted(mentions(ctx, tick, stop)):
                if len(mentions(ctx, tick, stop)) == 1:
                    pools["comment_context"].append((c, "comment", t, txt, ctx))
        for t in sorted(amb_mentions(txt, amb) - own):
            pools["amb_comment"].append((c, "comment", t, txt, ctx))
    log("pools " + json.dumps({k: len(v) for k, v in pools.items()}))
    rng = random.Random(SEED)
    for k in sorted(pools):
        rng.shuffle(pools[k])
    per_t, used, items = {}, set(), []

    def take(pool, n, stratum):
        got = 0
        for src, kind, t, txt, ctx in pools[pool]:
            if got >= n:
                break
            if per_t.get(t, 0) >= 3 or (kind, src["id"]) in used:
                continue
            per_t[t] = per_t.get(t, 0) + 1; used.add((kind, src["id"])); got += 1
            items.append({"item_id": "rb%03d" % 0, "subreddit": src["subreddit"], "kind": kind, "ticker": t, "text": txt,
                          "parent_context": ctx, "stratum": stratum, "context_dependent": pool == "comment_context"})
        return got

    n = {"amb_post": take("amb_post", 20, "ambiguous"), }
    n["amb_comment"] = take("amb_comment", 40 - n["amb_post"], "ambiguous")
    n["comment_context"] = take("comment_context", 45, "main")
    n["comment_direct"] = take("comment_direct", 100 - n["comment_context"], "main")
    n["post"] = take("post", 200 - n["comment_context"] - n["comment_direct"], "main")
    rng.shuffle(items)
    for i, it in enumerate(items):
        it["item_id"] = "rb%03d" % (i + 1)
    body = json.dumps(items, ensure_ascii=False, indent=1).encode()
    h = sha(body)
    hf_put({"inputs/items_240.json": body, "inputs/items_240.sha256": (h + "  items_240.json\n").encode()}, "reddit bake-off: items drawn, seed %d" % SEED)
    xfer_put("items_240.json", body)
    log("drawn " + json.dumps(n) + " total %d tickers %d max per ticker %d" % (len(items), len(per_t), max(per_t.values())))
    log("ITEMS_SHA256 " + h)


def upload(a):
    body = xfer_get(a.name)
    json.loads(body)
    h = sha(body)
    hf_put({"inputs/" + a.name: body, "inputs/" + a.name.replace(".json", ".sha256"): (h + "  " + a.name + "\n").encode()},
           "reddit bake-off: " + a.name)
    log("UPLOADED %s bytes %d SHA256 %s" % (a.name, len(body), h))


# ---------- scoring ----------
def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return [round(c - h, 4), round(c + h, 4)]


def acc(pairs):
    k, n = sum(x == y for x, y in pairs), len(pairs)
    r = {"n": n, "agree": k, "rate": round(k / n, 4) if n else None, "ci95": wilson(k, n)}
    if any(y == "yes" for _, y in pairs):      # yes/no fields: how many reference "yes" were found (base rates are low)
        r["ref_yes"] = sum(y == "yes" for _, y in pairs); r["yes_found"] = sum(x == y == "yes" for x, y in pairs)
        r["pred_yes"] = sum(x == "yes" for x, _ in pairs)
    return r


def score(a):
    lock = urllib.request.urlopen(LOCK_URL, timeout=60).read().decode()
    items_b = hf_get(OUT + "inputs/items_240.json")
    items = json.loads(items_b)
    lab = {}
    for name in ("labels_claude.json", "labels_second.json"):
        try:
            b = hf_get(OUT + "inputs/" + name)
        except Exception:
            continue
        assert sha(b) in lock, name + " SHA-256 not in the LOCK file"
        lab[name.split("_")[1].split(".")[0]] = json.loads(b)
    assert sha(items_b) in lock, "items SHA-256 not in the LOCK file"
    runs = json.loads(hf_get(OUT + "units/run.json"))
    ids = [it["item_id"] for it in items]
    main_ids = [it["item_id"] for it in items if it["stratum"] == "main"]
    amb_ids = [it["item_id"] for it in items if it["stratum"] == "ambiguous"]
    C, S = lab.get("claude", {}), lab.get("second")
    out = {"n_items": len(items), "n_main": len(main_ids), "n_ambiguous": len(amb_ids), "labellers": sorted(lab),
           "bar": BAR, "note": "agreement with labels, not ground truth; consensus = both labellers give the same value for that field; "
                               "the pass bar is read on the 200 main items' consensus items; ci95 = Wilson; inference only, no training on Reddit text"}
    if S:
        out["labeller_agreement"] = {f: acc([(C[i][f], S[i][f]) for i in main_ids]) for f in FIELDS}
        out["labeller_agreement_ambiguous_about"] = acc([(C[i]["about_company"], S[i]["about_company"]) for i in amb_ids])
    models = {}
    rng = random.Random(SEED)
    boot_idx = [[rng.randrange(len(main_ids)) for _ in main_ids] for _ in range(2000)]
    for key, rows in runs["models"].items():
        R = {r["item_id"]: r for r in rows}
        m = {"sec_per_item": round(sum(R[i]["sec"] for i in ids) / len(ids), 2), "parsed": sum(R[i]["ans"] is not None for i in ids),
             "invented_quotes": sum(R[i]["quote_invented"] for i in ids), "invented_quotes_main": sum(R[i]["quote_invented"] for i in main_ids)}
        for who, L in (("claude", C), ("second", S)):
            if L:
                m["vs_" + who] = {f: acc([((R[i]["ans"] or {}).get(f), L[i][f]) for i in main_ids]) for f in FIELDS}
                m["vs_" + who + "_ambiguous_about"] = acc([((R[i]["ans"] or {}).get("about_company"), L[i]["about_company"]) for i in amb_ids])
        if S:
            cons = {f: [i for i in main_ids if C[i][f] == S[i][f]] for f in FIELDS}
            m["consensus"] = {f: acc([((R[i]["ans"] or {}).get(f), C[i][f]) for i in cons[f]]) for f in FIELDS}
            ca = [i for i in amb_ids if C[i]["about_company"] == S[i]["about_company"]]
            m["consensus_ambiguous_about"] = acc([((R[i]["ans"] or {}).get("about_company"), C[i]["about_company"]) for i in ca])
            ref, basis = m["consensus"], "consensus"
            hit = {f: {i: (R[i]["ans"] or {}).get(f) == C[i][f] for i in cons[f]} for f in BAR}
        else:
            ref, basis = m["vs_claude"], "claude_only (second labels absent)"
            hit = {f: {i: (R[i]["ans"] or {}).get(f) == C[i][f] for i in main_ids} for f in BAR}
        m["bar_basis"] = basis
        m["passes"] = {f: ref[f]["rate"] is not None and ref[f]["rate"] >= BAR[f] for f in BAR}
        m["pass_all"] = all(m["passes"].values())
        m["rumor_reported_bar"] = {"rate": ref["rumor"]["rate"], "meets_85": ref["rumor"]["rate"] is not None and ref["rumor"]["rate"] >= 0.85,
                                   "decides": False}
        m["avg4"] = round(sum(ref[f]["rate"] for f in BAR) / 4, 4)
        bs = []
        for idx in boot_idx:
            pick = [main_ids[j] for j in idx]
            v = []
            for f in BAR:
                h = [hit[f][i] for i in pick if i in hit[f]]
                v.append(sum(h) / len(h) if h else 0)
            bs.append(sum(v) / 4)
        bs.sort()
        m["avg4_ci95"] = [round(bs[49], 4), round(bs[1949], 4)]
        models[key] = m
    out["models"] = models
    keys = sorted(runs["models"])
    if len(keys) == 2:
        A, B = ({r["item_id"]: r["ans"] or {} for r in runs["models"][k]} for k in keys)
        out["model_agreement"] = {f: acc([(A[i].get(f), B[i].get(f)) for i in main_ids]) for f in FIELDS}
    passing = [k for k in models if models[k]["pass_all"]]
    if not passing:
        verdict = "neither"
    else:
        best = max(passing, key=lambda k: models[k]["avg4"])
        ties = [k for k in passing if models[best]["avg4_ci95"][0] <= models[k]["avg4"]]
        verdict = min(ties, key=lambda k: models[k]["sec_per_item"])
        out["tie_set"] = ties
    out["verdict"] = verdict
    body = json.dumps(out, indent=1, sort_keys=True).encode()
    hf_put({"summary.json": body}, "reddit bake-off: summary")
    xfer_put("summary.json", body)
    log("SCORED models %d labellers %d" % (len(models), len(lab)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["draw", "upload", "score"])
    ap.add_argument("--lab", default="lab")
    ap.add_argument("--name", default="labels_claude.json")
    a = ap.parse_args()
    {"draw": draw, "upload": upload, "score": score}[a.action](a)
