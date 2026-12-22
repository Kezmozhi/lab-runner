"""Builds the Kaggle kernels of amendment 93's counts-only run (XT2), inputs only. Research only, not trading advice.

Two steps, each its own kernel:
  flags  code/lab/a93/make_gate_flags.py on the archive (A83's R4 since-listing layer needs Kaggle): writes a93_gate_flags.json
  gate   code/lab/a93/counts_gate.py main() with that JSON (--gate-flags), writing docs/a93_counts.md and docs/a93_counts.json

The counts-only gate needs a git work tree of the lab (A93E1-3: the labeller commit table reads `git log` per labeller file; erratum 2: the route
line is committed before 6.1 items 3 to 5). The kernel gets no GitHub token, so the workflow hands it the lab checkout as a private Kaggle dataset
(KDATA): a full-history, blob-less, sparse clone of the lab branch with its remote removed, packed as lab.tgz. The kernel checks that the checkout's
HEAD is the commit recorded in the script, runs the step, and writes to /kaggle/working/out: the step's files, gate_result.json (passed, or the
exact GateStop message and where it stopped) and, for the gate, route.bundle (the commits the gate made, so the workflow pushes the same commits).
No setting of the gate is changed (default parity pairs; labeller files must be committed). The kernel prints counts and stop messages only.

usage: python3 scripts/xt2_counts_kernel.py build <flags|gate> <lab commit> <out folder>"""
import json, os, sys

KDATA = "kareemelsheikh2026/xt2-lab-checkout"
SLUGS = {"flags": "kareemelsheikh2026/xt2-gate-flags", "gate": "kareemelsheikh2026/xt2-counts-gate"}
FLAGS_REL = "docs/xt2_counts_run/a93_gate_flags.json"

BOOT = r'''"""A93 (XT2) counts-only run, step %(step)s, inputs only. Lab commit %(sha)s. Research only, not trading advice."""
import glob, json, os, shutil, subprocess, sys, tarfile, traceback
STEP, LAB_COMMIT, FLAGS_REL = "%(step)s", "%(sha)s", "%(flags_rel)s"
TAG = "XT2_FLAGS_RESULT" if STEP == "flags" else "XT2_COUNTS_RESULT"
OUT = "/kaggle/working/out"
os.makedirs(OUT, exist_ok=True)
REPO = "/kaggle/tmp/lab"


def result(d):
    with open(os.path.join(OUT, "gate_result.json"), "w") as fh:
        json.dump(d, fh, indent=1)
    print(TAG + " " + json.dumps(d), flush=True)


# the checkout is unpacked with the runner's file owner: git must accept it (safe.directory), for this script and for the gate's own git calls
os.environ.update({"GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "safe.directory", "GIT_CONFIG_VALUE_0": "*"})


def git(*a):
    r = subprocess.run(["git", "-C", REPO] + list(a), capture_output=True, text=True)
    if r.returncode != 0:
        print("git %%s: %%s" %% (a[0], r.stderr.strip()[:300]), flush=True)
    return r.stdout.strip()


# ---- the lab checkout from the private dataset (a .tgz, or a folder if Kaggle unpacked it)
os.makedirs("/kaggle/tmp", exist_ok=True)
tg = sorted(glob.glob("/kaggle/input/**/lab.tgz", recursive=True))
if tg:
    os.makedirs(REPO, exist_ok=True)
    tarfile.open(tg[0], "r:gz").extractall(REPO, numeric_owner=True)
else:
    heads = sorted(glob.glob("/kaggle/input/**/.git/HEAD", recursive=True))
    if not heads:
        result({"step": STEP, "error": "the lab checkout was not found in the dataset"}); sys.exit(0)
    shutil.copytree(os.path.dirname(os.path.dirname(heads[0])), REPO, symlinks=True)
head = git("rev-parse", "HEAD")
if head != LAB_COMMIT:
    result({"step": STEP, "error": "the dataset's checkout is at %%s, not the recorded %%s: not run" %% (head, LAB_COMMIT)}); sys.exit(0)
os.environ.update({"GIT_NO_LAZY_FETCH": "1", "GIT_AUTHOR_NAME": "lab-bot", "GIT_AUTHOR_EMAIL": "lab-bot@users.noreply.github.com",
                   "GIT_COMMITTER_NAME": "lab-bot", "GIT_COMMITTER_EMAIL": "lab-bot@users.noreply.github.com"})
# the labellers of amendments 82 and 84 import talib (TA-Lib wheels carry the C library); Kaggle's image has numba, scipy and sklearn
subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "huggingface_hub", "TA-Lib"], check=False)
try:
    import talib
    print("talib %%s" %% talib.__version__, flush=True)
except Exception as e:
    result({"step": STEP, "error": "talib could not be installed: %%s" %% e}); sys.exit(0)
os.makedirs("/kaggle/tmp/hf", exist_ok=True)
sys.path[:0] = [os.path.join(REPO, "code/lab/a93"), os.path.join(REPO, "code/lab")]
os.chdir(REPO)
print("lab checkout at %%s; dirty files: %%d" %% (head, len([l for l in git("status", "--porcelain").splitlines() if l.strip()])), flush=True)

if STEP == "flags":
    import make_gate_flags as MG
    try:
        fl = MG.main(["--out", os.path.join(OUT, "a93_gate_flags.json")])
        result({"step": "flags", "written": True, "keep_since_listing": bool(fl["keep_since_listing"]), "keep_e3": bool(fl["keep_e3"]),
                "f2_eligible": bool(fl["f2_eligible"]), "f2_reading": fl["f2_reading"], "source_gates": sorted(fl["source_gates"]),
                "f2_covered_by_year_given": fl.get("f2_covered_by_year") is not None})
    except BaseException as e:
        result({"step": "flags", "written": False, "error_type": type(e).__name__, "message": str(e)[:1500],
                "where": traceback.format_exc().strip().splitlines()[-3:]})
else:
    os.environ.setdefault("LAB_JOBS", "1")   # 21 Dec review of #812: serial path for the first real run (the faster algorithms stay on); the process pool waits for its timeout fix
    import counts_gate as CG
    # ---- timing only (16 Dec: attempt 2 ran past Kaggle's 12 h with an empty log). Wrappers record when each heavy step starts and ends; they
    # change no argument and no result. Every 30 min the Python stack goes to the log. At STOP_H hours the kernel prints the steps and the
    # current stack on the result tag and exits WITHOUT gate_result.json or route.bundle, so the collect step pushes nothing ("confirms nothing")
    # and the next attempt starts clean.
    import threading, time as _t, functools, io
    T0, STAGES, STOP_H = _t.time(), [], float(os.environ.get("XT2_STOP_H", "11.3"))
    # (22 Dec) attempt 4 died with a segmentation fault 2 s after a faulthandler.dump_traceback_later dump: that C watchdog walks the frames without
    # the GIL, which is unsafe on Python 3.13. This thread reads sys._current_frames() under the GIL instead; it changes no result.
    _MAIN = threading.main_thread().ident
    def _beat():
        while True:
            _t.sleep(1800)
            try:
                fr = sys._current_frames().get(_MAIN)
                where = " < ".join("%%s:%%d %%s" %% (os.path.basename(f.filename), f.lineno, f.name) for f in reversed(traceback.extract_stack(fr)[-5:])) if fr else "?"
                rss = next((l.split()[1] for l in open("/proc/self/status") if l.startswith("VmRSS")), "0")
                print("XT2_BEAT %%.1f min, %%.1f GB, at %%s" %% ((_t.time() - T0) / 60, int(rss) / 1e6, where), flush=True)
            except Exception as _e:
                print("XT2_BEAT failed: %%s" %% type(_e).__name__, flush=True)
    threading.Thread(target=_beat, daemon=True).start()
    def _timed(owner, name, label):
        f = getattr(owner, name, None)
        if f is None or getattr(f, "_timed", False):
            return
        @functools.wraps(f)
        def g(*a, **k):
            i = len(STAGES); STAGES.append([label, round((_t.time() - T0) / 60, 1), None])
            print("XT2_STAGE start %%s at %%.1f min" %% (label, STAGES[i][1]), flush=True)
            try:
                return f(*a, **k)
            finally:
                STAGES[i][2] = round((_t.time() - T0) / 60, 1)
                print("XT2_STAGE end %%s at %%.1f min" %% (label, STAGES[i][2]), flush=True)
        g._timed = True
        setattr(owner, name, g)
    try:
        import archive_inputs as _AI
        for _n in ("day_rows", "panel", "layers", "lookahead", "layer_dates", "under60"):
            _timed(_AI.ArchiveInputs, _n, "inputs." + _n)
    except Exception as _e:
        print("timing: archive_inputs not wrapped: %%s" %% _e, flush=True)
    # ---- (22 Dec, attempt 6) a finished block's look-ahead report is kept on the private archive, so an attempt stopped for time goes on from there.
    # The key is the hash of every non-test file of code/lab at this commit, the block, the window, the pairs and the seed: other code, other key. The
    # report is stored and given back unchanged (pickle, with its SHA-256 in the file name). It holds test counts, no outcome.
    try:
        import hashlib, pickle
        from huggingface_hub import HfApi, hf_hub_download
        _tok = open(sorted(glob.glob("/kaggle/input/**/hf_token.txt", recursive=True))[0]).read().strip()
        _api, _HR = HfApi(token=_tok), "Kemo2026/microcap-research-archive"
        _tree = "\n".join(l for l in git("ls-tree", "-r", "HEAD", "code/lab").splitlines() if "/test_" not in l)
        if len(_tree) < 1000:
            raise RuntimeError("the code tree could not be listed")
        _look = _AI.ArchiveInputs.lookahead
        def _kept(self, block, w, pairs, seed):
            pre = "xt2_lookahead_kept/%%s/%%s_%%s_" %% (hashlib.sha256((_tree + "|%%s|%%s" %% (pairs, seed)).encode()).hexdigest()[:24], block, w)
            try:
                old = [f for f in _api.list_repo_files(_HR, repo_type="dataset") if f.startswith(pre)]
                if len(old) == 1:
                    raw = open(hf_hub_download(_HR, old[0], repo_type="dataset", token=_tok, local_dir="/kaggle/tmp/kept"), "rb").read()
                    if hashlib.sha256(raw).hexdigest() == old[0][len(pre):-4]:
                        print("XT2_KEPT block %%s: report of an earlier attempt on the same code" %% block, flush=True)
                        return pickle.loads(raw)
            except Exception as _e:
                print("XT2_KEPT not read: %%s" %% type(_e).__name__, flush=True)
            res = _look(self, block, w, pairs, seed)
            try:
                raw = pickle.dumps(res)
                _api.upload_file(path_or_fileobj=raw, path_in_repo=pre + hashlib.sha256(raw).hexdigest() + ".pkl", repo_id=_HR, repo_type="dataset", commit_message="xt2 counts gate: look-ahead report of block " + block)
                print("XT2_KEPT block %%s saved" %% block, flush=True)
            except Exception as _e:
                print("XT2_KEPT not saved: %%s" %% type(_e).__name__, flush=True)
            return res
        _AI.ArchiveInputs.lookahead = functools.wraps(_look)(_kept)
    except Exception as _e:
        print("XT2_KEPT off: %%s" %% type(_e).__name__, flush=True)
    _timed(CG.B, "build_static", "build_static")
    _timed(CG.BG, "timing_tests", "block G timing tests")
    _timed(CG, "_item4_parity", "item 4 parity")
    _timed(CG, "write", "write counts")
    def _stop():
        buf = io.StringIO()
        for th, fr in sys._current_frames().items():
            buf.write("".join(traceback.format_stack(fr)[-6:]))
        print(TAG + " " + json.dumps({"step": "gate", "stopped_for_time": True, "hours": round((_t.time() - T0) / 3600, 2),
                                      "stages_min": STAGES, "stack_tail": buf.getvalue()[-1400:],
                                      "note": "timing stop: no gate_result.json, no route.bundle; this run confirms nothing"}), flush=True)
        os._exit(0)
    _tm = threading.Timer(STOP_H * 3600, _stop); _tm.daemon = True; _tm.start()
    stop, where = None, None
    try:
        CG.main(["--gate-flags", os.path.join(REPO, FLAGS_REL)])
    except BaseException as e:
        stop = "%%s: %%s" %% (type(e).__name__, str(e))
        where = [l.strip() for l in traceback.format_exc().splitlines() if l.strip().startswith("File ")][-4:]
    _tm.cancel()
    print(TAG + " " + json.dumps({"step": "gate", "timing_only": True, "hours": round((_t.time() - T0) / 3600, 2), "stages_min": STAGES}), flush=True)
    commits = git("rev-list", "%%s..HEAD" %% LAB_COMMIT).split()
    if commits:
        subprocess.run(["git", "-C", REPO, "bundle", "create", os.path.join(OUT, "route.bundle"), "%%s..HEAD" %% LAB_COMMIT], check=True, capture_output=True)
    for n in ("a93_counts.md", "a93_counts.json"):
        p = os.path.join(REPO, "docs", n)
        if os.path.exists(p):
            shutil.copy(p, os.path.join(OUT, n))
    full = os.path.exists(os.path.join(REPO, "docs", "a93_counts.json"))
    route = None
    if os.path.exists(os.path.join(REPO, "docs", "a93_counts.md")):
        for line in open(os.path.join(REPO, "docs", "a93_counts.md"), encoding="utf-8"):
            if line.startswith("- **Route:"):
                route = line.strip()
    result({"step": "gate", "passed": stop is None and full, "gate_stop": stop, "stopped_in": where, "route_line": route,
            "route_commit_made": bool(commits), "commits": commits, "counts_json_written": full})
'''


def build(step, sha, out):
    if step not in SLUGS:
        raise SystemExit("step must be flags or gate")
    os.makedirs(out, exist_ok=True)
    slug = SLUGS[step]
    name = slug.split("/")[1]
    code = BOOT % {"step": step, "sha": sha, "flags_rel": FLAGS_REL}
    p = os.path.join(out, name + ".py")
    with open(p, "w") as f:
        f.write(code)
    meta = {"id": slug, "title": name, "code_file": name + ".py", "language": "python", "kernel_type": "script", "is_private": True,
            "enable_gpu": False, "enable_tpu": False, "enable_internet": True, "dataset_sources": ["kareemelsheikh2026/lab-hf-token", KDATA],
            "kernel_sources": [], "competition_sources": [], "model_sources": []}
    with open(os.path.join(out, "kernel-metadata.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print("built: %s, lab commit %s, script %d bytes" % (slug, sha, len(code)))


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "build":
        build(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        print(__doc__)
        sys.exit(2)
