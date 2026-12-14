# The trade and quote summaries back-fill (full_real/micro_hist/) as a second worker on a free Kaggle CPU session (18 Nov 2026).
# Research only, not trading advice. US micro and nano caps.
# What it runs: the same code as the Colab notebook's cell 4 (code/collect/fill/micro_history.py, from the archive's mirror
#  full_real/colab/code/), as worker "kaggle". The two workers share the sessions through claims (full_real/micro_hist/_claims/<day>.json,
#  a commit on the archive's head) and heartbeats (_workers/<worker>.json), so a session is never fetched twice.
# The Alpaca key: ALWAYS the lab's main key (the user's rule, 18 Nov). It is read from a private Kaggle dataset file alpaca_key.txt (line 1
#  the key ID, line 2 the secret), else from Kaggle secrets ALPACA_KEY_ID and ALPACA_SECRET (only when the user runs it from the editor);
#  never printed. Any back-fill key in the environment is removed. Rates: 120 a minute (90 on weekdays 13:00-21:30 UTC), 30 while the
#  Colab worker is active on the main key; the live jobs' windows are paused (code/collect/fill/ratelimit.py).
# The Hugging Face token: the private dataset kareemelsheikh2026/lab-hf-token (hf_token.txt), never printed.
# A session is about 11 hours: it stops at MAX_MIN and prints KAGGLE_MICRO_RESULT {...}; run it again (Claude, or the runner) to go on.
# Writes only full_real/micro_hist/ (one parquet a session, the claim and the heartbeat), through micro_history.py.
import glob, json, os, sys, time, shutil, subprocess

REPO = "Kemo2026/microcap-research-archive"
MAX_MIN = 640              # about 10.7 hours of work; the session cap is 12 hours and one session can take about 30 minutes
OLDER_BACK = "2021-01-04"  # only used when EXTRA_PHASES is True
# (24 Nov 2026, the user: "split backfill") the Kaggle worker takes dev-B ONLY (1 Oct 2024 to 30 May 2025, newest first); Colab takes dev-A
# (2 Oct 2023 to 30 Sep 2024) and 2026. The claims keep the workers apart. To change the range, edit these three lines (the kernel pushes
# only this file, so there is no separate config file). EXTRA_PHASES True gives the old behaviour (last 2.5 years, then older) after the window.
DEV_NEWEST, DEV_BACK, EXTRA_PHASES = "2025-05-30", "2024-10-01", False
T0 = time.time()
W = "/kaggle/working/lab"


def first(*pats):
    for p in pats:
        g = sorted(glob.glob(p))
        if g:
            return g[0]
    return None


def say_result(**k):
    print("KAGGLE_MICRO_RESULT " + json.dumps(k), flush=True)


subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub>=0.24", "pyarrow", "pandas", "requests"], check=False)
tf = first("/kaggle/input/*/hf_token.txt", "/kaggle/input/*/*/hf_token.txt", "/kaggle/input/*/*/*/hf_token.txt")
if not tf:
    say_result(ok=False, why="no hf_token.txt in the inputs (dataset kareemelsheikh2026/lab-hf-token)")
    sys.exit(0)
os.environ["HF_TOKEN"] = open(tf).read().strip()

ak = sk = ""
af = first("/kaggle/input/*/alpaca_key.txt", "/kaggle/input/*/*/alpaca_key.txt", "/kaggle/input/*/*/*/alpaca_key.txt")
if af:
    lines = [x.strip() for x in open(af).read().splitlines() if x.strip()]
    if len(lines) >= 2:
        ak, sk = lines[0], lines[1]
if not (ak and sk):
    try:
        from kaggle_secrets import UserSecretsClient
        c = UserSecretsClient()
        ak, sk = c.get_secret("ALPACA_KEY_ID").strip(), c.get_secret("ALPACA_SECRET").strip()
    except Exception:
        ak = sk = ""
if not (ak and sk):
    say_result(ok=False, why="no Alpaca key: add the private Kaggle dataset lab-alpaca-key with alpaca_key.txt (line 1 key ID, line 2 secret)")
    sys.exit(0)
os.environ["ALPACA_KEY_ID"], os.environ["ALPACA_SECRET"] = ak, sk
for n in ("ALPACA_BACKFILL_KEY", "ALPACA_BACKFILL_SECRET"):
    os.environ.pop(n, None)                                    # the Kaggle worker keeps the main key
os.environ["MICRO_WORKER"] = "kaggle"
print("keys loaded (not printed); Alpaca key: main", flush=True)

from huggingface_hub import hf_hub_download
LIVE = W + "/data/live"
os.makedirs(LIVE, exist_ok=True)
CODE = ["code/collect/fill/ratelimit.py", "code/collect/fill/intraday5m_topup.py", "code/collect/fill/micro_history.py",
        "code/collect/daily/micro.py", "code/live/radar_common.py", "code/lab/config.py"]
for path in CODE:
    p = hf_hub_download(REPO, "full_real/colab/" + path, repo_type="dataset", token=os.environ["HF_TOKEN"], local_dir=W + "/dl", force_download=True)
    dst = W + "/" + path
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.move(p, dst)
p = hf_hub_download(REPO, "full_real/colab/slow_inputs.parquet", repo_type="dataset", token=os.environ["HF_TOKEN"], local_dir=W + "/dl", force_download=True)
shutil.move(p, LIVE + "/slow_inputs.parquet")
for d in ("code/collect/fill", "code/collect/daily", "code/live"):
    sys.path.insert(0, W + "/" + d)
os.environ["RADAR_LIVE_DIR"] = LIVE
import micro_history as MH

left = lambda: MAX_MIN - (time.time() - T0) / 60
res = {"ok": True, "phases": [], "window": [DEV_NEWEST, DEV_BACK]}
# (14 Dec 2026, data gap micro_hist 7-11 Dec) every phase below had a fixed newest day (the last one 2026-11-27), and once the seen-period
# gap was closed (10 Dec) each start found nothing to do and ended COMPLETE in minutes, so no session after 4 Dec was written (the Colab
# worker that wrote 30 Nov to 4 Dec stopped). Now each start first takes the recent sessions, newest first, from RECENT_DAYS calendar days
# back to the last closed session (micro_history's default newest), so every new session is written within a chain tick or two.
RECENT_DAYS = 45
recent_back = time.strftime("%Y-%m-%d", time.gmtime(time.time() - RECENT_DAYS * 86400))
try:
    MH.main(["--live", LIVE, "--back", recent_back, "--max-min", str(max(1, left())), "--worker", "kaggle"])
    res["phases"].append("recent sessions, newest first (from %s to the last closed session)" % recent_back)
    if left() > 30:
        MH.main(["--live", LIVE, "--newest", DEV_NEWEST, "--back", DEV_BACK, "--max-min", str(max(1, left())), "--worker", "kaggle"])
        res["phases"].append("development window %s back to %s" % (DEV_NEWEST, DEV_BACK))
    # (7 Dec 2026, the user: "if kaggle done, make it complete colab tasks") the dev-B window is finished, so this worker now takes the
    # seen-period gap from the OLD end (Colab works the same gap from 8 Oct 2025 downwards; the claims keep them apart), then the 2026 gaps
    # (30 Jan 2026). Stored sessions are skipped; nothing outside full_real/micro_hist/ is written.
    for _lbl, _args in (("seen period gap, oldest first (2025-07-01 to 2025-12-31)", ["--newest", "2025-12-31", "--back", "2025-07-01", "--oldest-first"]),
                        ("2026 gaps (2026-01-02 to 2026-11-27)", ["--newest", "2026-11-27", "--back", "2026-01-02"])):
        if left() > 30:
            MH.main(["--live", LIVE] + _args + ["--max-min", str(max(1, left())), "--worker", "kaggle"])
            res["phases"].append(_lbl)
    if EXTRA_PHASES and left() > 30:
        MH.main(["--live", LIVE, "--max-min", str(max(1, left())), "--worker", "kaggle"])
        res["phases"].append("last 2.5 years")
    if EXTRA_PHASES and left() > 30:
        MH.main(["--live", LIVE, "--back", OLDER_BACK, "--max-min", str(max(1, left())), "--worker", "kaggle"])
        res["phases"].append("older, back to " + OLDER_BACK)
except Exception as e:
    res.update(ok=False, why=("%s: %s" % (type(e).__name__, e))[:300])
res["minutes"] = round((time.time() - T0) / 60, 1)
say_result(**res)
