"""Model bake-off (14 Dec 2026) inputs. Research only, not trading advice. No model call, no outcome read.

  python3 scripts/bakeoff_prep.py gold <lab checkpoint1 checkout>
      copies data/pilot_a_gold (the 300 Claude-labelled texts of the 8 Dec Pilot A rehearsal) to the archive folder
      studies/model_bakeoff_2026-12-14/inputs/gold300/ (skipped when already there; the texts' SHA-256 is checked first).
  python3 scripts/bakeoff_prep.py new200
      draws 200 NEW items (first seen on or after 2026-12-10 UTC, not in the gold set) from the lab's news store
      (full_real/updates/news_first_seen/*.parquet), fixed seed, and writes inputs/new200_items.json + .sha256. The text of an item is its
      headline plus the feed summary (for 8-K feeds, the item list), at most 600 characters. Never overwrites an existing draw.
Prints counts and hashes only. env: HF_TOKEN (never printed)."""
import os, sys, json, glob, random, hashlib

REPO, RT = "Kemo2026/microcap-research-archive", "dataset"
BASE = "studies/model_bakeoff_2026-12-14/inputs/"
SEED, N8K, NTOTAL, SINCE = 20261214, 80, 200, "2026-12-10"


def api():
    from huggingface_hub import HfApi
    return HfApi(token=os.environ["HF_TOKEN"])


def existing(a):
    return set(f for f in a.list_repo_files(REPO, repo_type=RT) if f.startswith(BASE))


def sha(b):
    return hashlib.sha256(b).hexdigest()


def gold(lab):
    a = api(); have = existing(a)
    d = os.path.join(lab, "data", "pilot_a_gold")
    body = open(os.path.join(d, "texts.json"), "rb").read()
    want = open(os.path.join(d, "texts.sha256")).read().strip()
    assert sha(body) == want, "gold texts differ from their SHA-256"
    files = sorted(glob.glob(os.path.join(d, "labels_claude_*.json"))) + [os.path.join(d, "texts.json"), os.path.join(d, "texts.sha256")]
    n = 0
    for f in files:
        p = BASE + "gold300/" + os.path.basename(f)
        if p in have:
            continue
        a.upload_file(path_or_fileobj=f, path_in_repo=p, repo_id=REPO, repo_type=RT,
                      commit_message="model bake-off inputs: Pilot A gold set copy (research only, not trading advice)")
        n += 1
    labels = {}
    for f in files[:-2]:
        labels.update(json.load(open(f)))
    texts = json.loads(body)
    print("gold texts", len(texts), "labels", len(labels), "labelled texts", len(set(labels) & set(texts)), "sha", want[:16], "uploaded", n)
    return set(texts)


def pick_text(r):
    title = str(r.get("title") or "").strip()
    summ = ""
    for c in ("summary", "description", "body", "text"):
        if r.get(c):
            summ = str(r[c]).strip(); break
    t = title + (" | " + summ if summ else "")
    return " ".join(t.split())[:600]


def new200(lab):
    import pandas as pd
    from huggingface_hub import hf_hub_download
    a = api(); have = existing(a)
    if BASE + "new200_items.json" in have:
        print("new200 already drawn: not redrawn"); return
    gold_ids = set(json.load(open(os.path.join(lab, "data", "pilot_a_gold", "texts.json"))))
    files = sorted(f for f in a.list_repo_files(REPO, repo_type=RT) if f.startswith("full_real/updates/news_first_seen/") and f.endswith(".parquet"))
    files = [f for f in files if os.path.basename(f)[:8] >= SINCE.replace("-", "")]
    df = pd.concat([pd.read_parquet(hf_hub_download(REPO, f, repo_type=RT, token=os.environ["HF_TOKEN"])) for f in files], ignore_index=True)
    print("columns", list(df.columns))
    tcol = next(c for c in ("first_seen_utc", "first_seen", "seen_utc") if c in df.columns)
    df = df[df[tcol].astype(str) >= SINCE].drop_duplicates("id")
    df = df[~df["id"].astype(str).isin(gold_ids)]
    rows = df.to_dict("records")
    for r in rows:
        r["_text"] = pick_text(r)
    rows = [r for r in rows if len(r["_text"]) >= 40]
    k8 = sorted((r for r in rows if r.get("source") == "sec_8k" and "Item" in r["_text"]), key=lambda r: str(r["id"]))
    pr = sorted((r for r in rows if r.get("source") != "sec_8k"), key=lambda r: str(r["id"]))
    random.Random(f"{SEED}:8k").shuffle(k8); random.Random(f"{SEED}:press").shuffle(pr)
    take = k8[:N8K]; take += pr[: NTOTAL - len(take)]
    if len(take) < NTOTAL:
        take += k8[N8K: N8K + NTOTAL - len(take)]
    out = [{"id": str(r["id"]), "source": str(r.get("source", "")), "ticker": str(r.get("ticker", "") or ""),
            "first_seen_utc": str(r[tcol]), "text": r["_text"]} for r in take]
    out.sort(key=lambda r: r["id"])
    body = json.dumps(out, indent=1, sort_keys=True).encode()
    os.makedirs("out", exist_ok=True)
    open("out/new200_items.json", "wb").write(body)
    open("out/new200_items.sha256", "w").write(sha(body) + "\n")
    for f in ("new200_items.json", "new200_items.sha256"):
        a.upload_file(path_or_fileobj="out/" + f, path_in_repo=BASE + f, repo_id=REPO, repo_type=RT,
                      commit_message="model bake-off inputs: 200 new items, drawn before any labels or model run (research only, not trading advice)")
    src = {}
    for r in out:
        src[r["source"]] = src.get(r["source"], 0) + 1
    print("pool", len(rows), "drawn", len(out), src, "sha", sha(body)[:16])


if __name__ == "__main__":
    cmd, lab = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "lab")
    {"gold": gold, "new200": new200}[cmd](lab)
