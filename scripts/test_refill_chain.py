"""Tests of refill_chain.py (Zero-Gap lab-refill entry of the Kaggle chain). Research only, not trading advice.
Run: python3 scripts/test_refill_chain.py <lab live checkout>   (no network, no keys)"""
import os, sys, io, json, re, base64, tarfile, tempfile, ast
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import refill_chain as C

lab = sys.argv[1] if len(sys.argv) > 1 else "live-code"
bad = []


def chk(name, cond):
    if not cond:
        bad.append(name)


out = tempfile.mkdtemp()
p = C.build(lab, out, backfill=False)
code = open(p).read()
ast.parse(code)
chk("the bootstrap is valid Python", True)
meta = json.load(open(os.path.join(out, "kernel-metadata.json")))
chk("metadata: private script with internet", meta["is_private"] and meta["enable_internet"] and meta["kernel_type"] == "script" and meta["id"] == C.SLUG)
chk("metadata: token datasets, no back-fill dataset until the user adds it", meta["dataset_sources"] == C.DATASETS)
chk("back-fill dataset added when switched on", C.BACKFILL_DATASET in json.load(open(os.path.join(os.path.dirname(C.build(lab, out + "/b", backfill=True)), "kernel-metadata.json")))["dataset_sources"])
b64 = re.search(r"^BUNDLE = '([A-Za-z0-9+/=]+)'$", code, re.M).group(1)
names = tarfile.open(fileobj=io.BytesIO(base64.b64decode(b64)), mode="r:gz").getnames()
chk("every needed lab file is packed: %s" % names, set(C.BUNDLE) <= set(names))
chk("no key material in the kernel", not re.search(r"(hf_[A-Za-z0-9]{20,}|PK[A-Z0-9]{16,}|ghp_|github_pat_)", code))
chk("the bootstrap starts refill.main", "refill.main([\"--max-min\", \"%d\"])" % C.MAX_MIN in code)

# due(): queue and registry on a fake archive
reg = {"version": "t", "sources": [{"id": "minute1", "class": "replayable", "calendar": "nyse", "check_from": "2026-11-01",
                                    "deadline": {"rule": "next_cal_day"}, "refill": {"entry": "minute1", "key_window": "alpaca_main"}}]}
q = {"entries": [{"source": "minute1", "unit": "2026-12-03", "attempt": 0, "next_try_utc": "2026-12-09T06:00:00Z"}]}
files = {"ops/completeness/queue.json": q, "ops/completeness/registry.json": reg,
         "full_real/updates/daily_2026-12-08/MANIFEST_ci.json": {"finished_utc": "2026-12-09T06:12:00Z"}}
rj = lambda pth: files.get(pth)
ls = lambda folder: ["daily_2026-12-08"] if folder == "full_real/updates" else []
os.environ.pop("BACKFILL_DATASET", None)
chk("due inside the window", C.due(lab, "2026-12-09T07:00:00Z", rj, ls)[0] == 1)
chk("not before the intake finished", C.due(lab, "2026-12-09T06:05:00Z", rj, ls)[0] == 0)
chk("not after 03:45 New York", C.due(lab, "2026-12-09T09:00:00Z", rj, ls)[0] == 0)
chk("nothing queued", C.due(lab, "2026-12-09T07:00:00Z", lambda pth: None, ls)[0] == 0)
os.environ["BACKFILL_DATASET"] = "on"
chk("the back-fill key: any time", C.due(lab, "2026-12-09T12:00:00Z", rj, ls)[0] == 1)
os.environ.pop("BACKFILL_DATASET", None)
if bad:
    print("FAILED: " + "; ".join(bad))
    sys.exit(1)
print("all refill chain tests passed")
