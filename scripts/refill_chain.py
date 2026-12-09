"""The Kaggle chain's lab-refill entry (Zero-Gap Data Plan, "Auto-repair", 9 Dec 2026). Research only, not trading advice.

  python3 scripts/refill_chain.py due <lab live checkout>             prints "due N" and exits 0 when the archive queue
                                                                      (ops/completeness/queue.json) has an entry to try now inside its key
                                                                      window, else prints "none: <why>" and exits 3
  python3 scripts/refill_chain.py build <lab live checkout> <out dir> writes the kernel folder: lab-refill.py (the bootstrap with the lab
                                                                      code it needs packed inside, so no copy is refreshed by hand) and
                                                                      kernel-metadata.json
The lab code comes from the lab repo's live branch at each push (the chain checks it out with LAB_REPO_TOKEN); the kernel gets no GitHub
token. Keys inside the kernel come from the private Kaggle datasets (HF token: lab-hf-token; Alpaca main key: lab-alpaca-key; the
back-fill key, when the user adds lab-alpaca-backfill-key, is added to dataset_sources by BACKFILL_DATASET=on). Nothing is printed.
"""
import os, sys, io, json, base64, tarfile

BUNDLE = ["code/collect/fill/refill.py", "code/collect/alpaca/alp_common.py", "code/collect/alpaca/pull_minute_bars.py",
          "code/live/radar_common.py", "code/live/ops/source_registry.py", "code/live/ops/manifest.py"]
OPTIONAL = ["code/collect/fill/intraday5m_topup.py", "code/collect/fill/ratelimit.py"]
SLUG = "kareemelsheikh2026/lab-refill"
DATASETS = ["kareemelsheikh2026/lab-hf-token", "kareemelsheikh2026/lab-alpaca-key"]
BACKFILL_DATASET = "kareemelsheikh2026/lab-alpaca-backfill-key"
MAX_MIN = 150

BOOT = r'''# lab-refill: the Zero-Gap refill kernel (built by Kezmozhi/lab-runner scripts/refill_chain.py from the lab's live branch %(sha)s).
# Research only, not trading advice. US micro and nano caps. Reads the archive queue and writes only new unit files, attempt results
# and manifests (code/collect/fill/refill.py). Keys from the private Kaggle datasets, never printed.
import base64, glob, io, json, os, subprocess, sys, tarfile
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub>=0.24", "pyarrow", "pandas", "requests"], check=False)
def first(*pats):
    for p in pats:
        g = sorted(glob.glob(p))
        if g:
            return g[0]
    return None
def say(**k):
    print("REFILL_RESULT " + json.dumps(k), flush=True)
tf = first("/kaggle/input/*/hf_token.txt", "/kaggle/input/*/*/hf_token.txt", "/kaggle/input/*/*/*/hf_token.txt")
if not tf:
    say(ok=False, why="no hf_token.txt (dataset kareemelsheikh2026/lab-hf-token)"); sys.exit(0)
os.environ["HF_TOKEN"] = open(tf).read().strip()
af = first("/kaggle/input/*/alpaca_key.txt", "/kaggle/input/*/*/alpaca_key.txt", "/kaggle/input/*/*/*/alpaca_key.txt")
if af:
    ln = [x.strip() for x in open(af).read().splitlines() if x.strip()]
    if len(ln) >= 2:
        os.environ["ALPACA_KEY_ID"], os.environ["ALPACA_SECRET"] = ln[0], ln[1]
for n in ("ALPACA_BACKFILL_KEY", "ALPACA_BACKFILL_SECRET"):
    os.environ.pop(n, None)
bf = first("/kaggle/input/*/alpaca_backfill.json", "/kaggle/input/*/*/alpaca_backfill.json", "/kaggle/input/*/*/*/alpaca_backfill.json")
if bf:
    try:
        d = json.load(open(bf))
        k = (d.get("ALPACA_BACKFILL_KEY_ID") or d.get("key_id") or "").strip()
        s = (d.get("ALPACA_BACKFILL_SECRET") or d.get("secret") or "").strip()
        if k and s:
            os.environ["ALPACA_BACKFILL_KEY"], os.environ["ALPACA_BACKFILL_SECRET"] = k, s
    except Exception:
        pass
print("keys loaded (not printed); back-fill key: %%s" %% ("yes" if os.environ.get("ALPACA_BACKFILL_KEY") else "no"), flush=True)
W = "/kaggle/working/lab"
os.makedirs(W, exist_ok=True)
_t = tarfile.open(fileobj=io.BytesIO(base64.b64decode(BUNDLE)), mode="r:gz")
try:
    _t.extractall(W, filter="data")
except TypeError:
    _t.extractall(W)
os.environ["ALPACA_WORKER"] = "refill"
sys.path.insert(0, W + "/code/collect/fill")
import refill
refill.main(["--max-min", "%(max_min)d"])
'''


def bundle(lab):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for rel in BUNDLE + [x for x in OPTIONAL if os.path.exists(os.path.join(lab, x))]:
            p = os.path.join(lab, rel)
            if not os.path.exists(p):
                raise SystemExit("missing in the lab checkout: " + rel)
            ti = t.gettarinfo(p, arcname=rel)
            ti.mtime, ti.uid, ti.gid, ti.uname, ti.gname = 0, 0, 0, "", ""
            with open(p, "rb") as f:
                t.addfile(ti, f)
    return base64.b64encode(buf.getvalue()).decode()


def lab_sha(lab):
    try:
        import subprocess
        return subprocess.run(["git", "-C", lab, "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=20).stdout.strip() or "?"
    except Exception:
        return "?"


def build(lab, out, backfill=None):
    os.makedirs(out, exist_ok=True)
    code = BOOT % {"sha": lab_sha(lab), "max_min": MAX_MIN}
    code = code.replace("_t = tarfile.open(", "BUNDLE = %r\n_t = tarfile.open(" % bundle(lab), 1)
    with open(os.path.join(out, "lab-refill.py"), "w") as f:
        f.write(code)
    bf = (os.environ.get("BACKFILL_DATASET", "off").lower() == "on") if backfill is None else backfill
    meta = {"id": SLUG, "title": "lab-refill", "code_file": "lab-refill.py", "language": "python", "kernel_type": "script", "is_private": True,
            "enable_gpu": False, "enable_tpu": False, "enable_internet": True, "dataset_sources": DATASETS + ([BACKFILL_DATASET] if bf else []),
            "kernel_sources": [], "competition_sources": [], "model_sources": []}
    with open(os.path.join(out, "kernel-metadata.json"), "w") as f:
        json.dump(meta, f, indent=1)
    return os.path.join(out, "lab-refill.py")


def due(lab, now=None, read_json=None, ls=None):
    """(n due, why): entries of the archive queue that refill.py would try now"""
    for d in ("code/collect/fill", "code/collect/alpaca", "code/live", "code/live/ops"):
        sys.path.insert(0, os.path.join(lab, d))
    import pandas as pd
    import refill as RF
    import source_registry as SR
    if read_json is None:
        from huggingface_hub import HfApi, HfFileSystem
        tok = os.environ.get("HF_TOKEN", "")
        fs, api = HfFileSystem(token=tok), HfApi(token=tok)
        R = "datasets/%s/" % RF.REPO

        def read_json(p):
            try:
                return json.loads(fs.cat(R + p))
            except Exception:
                return None

        def ls(folder):
            try:
                return sorted(os.path.basename(f.path) for f in api.list_repo_tree(RF.REPO, path_in_repo=folder, repo_type="dataset"))
            except Exception:
                return []
    now = RF.utc(now) if now is not None else RF.utc()
    q, reg = read_json(RF.QUEUE), read_json(RF.REGISTRY)
    if not q or not reg:
        return 0, "no queue or registry copy on the archive yet"
    todo = RF.due(q, reg, now)
    if not todo:
        return 0, "nothing due (%d queued)" % len(q.get("entries", []))
    fin = RF.intake_finished(read_json, ls)
    backfill = os.environ.get("BACKFILL_DATASET", "off").lower() == "on"
    ready = [e for e in todo if backfill or not RF.ENTRIES[e["source"]].get("alpaca") or SR.in_window(SR.source(reg, e["source"]), now, fin)]
    if not ready:
        nxt = min((SR.allowed_slot(SR.source(reg, e["source"]), now, fin) for e in todo), default=None)
        return 0, "%d due, outside the main-key window (next %s)" % (len(todo), nxt)
    return len(ready), "ok"


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "due":
        n, why = due(sys.argv[2])
        print("due %d" % n if n else "none: " + why)
        sys.exit(0 if n else 3)
    if len(sys.argv) >= 4 and sys.argv[1] == "build":
        print("built " + build(sys.argv[2], sys.argv[3]))
        sys.exit(0)
    print(__doc__)
    sys.exit(2)
