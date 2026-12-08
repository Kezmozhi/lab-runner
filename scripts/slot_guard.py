"""Missed-slot guard (7 Dec 2026): GitHub drops or delays `schedule` runs in the lab repo (on 7 Dec the Shariah daily, the watchdog,
judge inputs twice and the borrow collector did not fire at all, and the pre-market judge read 2-day-old inputs). Every 15 minutes this
runs from the runner repo: for each slot below whose time has passed by GRACE_MIN minutes with no run of that workflow created since
the slot (minus a small lead), it starts the workflow by workflow_dispatch on main. One dispatch per slot: the new run itself ends
the miss. Never fails the run; prints what it did. Research only, not trading advice.
Usage: slot_guard.py [--dry]   (env LAB_REPO_TOKEN; needs Actions write on the lab repo)"""
import datetime as dt, json, os, sys, urllib.request

REPO = "Kemo-Stock/microcap-signal-lab-data"
RUNNER_REPO = "Kezmozhi/lab-runner"   # (9 Dec, Zero-Gap step 0) "runner:<file>" slots are this repo's own workflows (GITHUB_TOKEN)
GRACE_MIN = 25      # wait this long after the slot before treating it as missed (normal GitHub delay is a few minutes)
LEAD_MIN = 5        # a run created this early before the slot still counts for it
MAX_AGE_H = 12      # never fire for a slot older than this (a very late start would be worse than none)
# (workflow file, "HH:MM" UTC, days of week Mon=0..Sun=6). Times copied from the cron lines on main; DST-switched crons are not listed
# (the lab's morning lists and the extreme-spike watch are started by their own trigger).
SLOTS = [
    ("runner:lab_shariah_daily.yml", "05:23", (0, 1, 2, 3, 4)),   # (9 Dec) moved off the lab account (budget guard paused it)
    ("watchdog.yml", "11:07", (0, 1, 3, 4)),
    ("judge_inputs.yml", "12:05", (0, 1, 2, 3, 4)),
    ("judge_inputs.yml", "13:05", (0, 1, 2, 3, 4)),
    ("runner:lab_borrow.yml", "13:17", (0, 1, 2, 3, 4)),           # (9 Dec) moved off the lab account (budget guard paused it)
    ("runner:lab_borrow.yml", "20:47", (0, 1, 2, 3, 4)),
]


def missed(now, slots, runs):
    """now: aware UTC datetime. runs: {workflow file: [created_at datetimes]}. Returns the workflow files to dispatch (once per file)."""
    out = []
    for wf, hhmm, days in slots:
        if now.weekday() not in days:
            continue
        h, m = map(int, hhmm.split(":"))
        slot = now.replace(hour=h, minute=m, second=0, microsecond=0)
        age = (now - slot).total_seconds() / 60.0
        if age < GRACE_MIN or age > MAX_AGE_H * 60:
            continue
        since = slot - dt.timedelta(minutes=LEAD_MIN)
        if any(c >= since for c in runs.get(wf, [])):
            continue
        if wf not in out:
            out.append(wf)
    return out


def target(wf, lab_token, runner_token):
    """(repo, workflow file, token) for a slot name: "runner:<file>" = this repo's own workflow."""
    if wf.startswith("runner:"):
        return RUNNER_REPO, wf[len("runner:"):], runner_token
    return REPO, wf, lab_token


def _api(path, token, data=None, repo=REPO):
    req = urllib.request.Request("https://api.github.com/repos/%s/%s" % (repo, path), data=data, method="POST" if data is not None else "GET",
                                 headers={"Authorization": "Bearer " + token, "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        b = r.read()
    return json.loads(b) if b else {}


def main(argv):
    dry = "--dry" in argv
    token = os.environ.get("LAB_REPO_TOKEN", "")
    rtoken = os.environ.get("GITHUB_TOKEN", "")
    if not token:
        print("no LAB_REPO_TOKEN: nothing done")
        return 0
    now = dt.datetime.now(dt.timezone.utc)
    runs = {}
    for wf in sorted({s[0] for s in SLOTS}):
        try:
            repo, f, tok = target(wf, token, rtoken)
            js = _api("actions/workflows/%s/runs?per_page=10" % f, tok, repo=repo)
            runs[wf] = [dt.datetime.strptime(r["created_at"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc) for r in js.get("workflow_runs", [])]
        except Exception as e:
            print("could not read runs of %s: %s" % (wf, str(e)[:80]))
            return 0                      # unknown is not missed: never dispatch on a failed read
    todo = missed(now, SLOTS, runs)
    print("%s UTC: missed slots -> %s" % (now.strftime("%Y-%m-%d %H:%M"), todo or "none"))
    for wf in todo:
        if dry:
            print("dry run: would start", wf)
            continue
        try:
            repo, f, tok = target(wf, token, rtoken)
            _api("actions/workflows/%s/dispatches" % f, tok, json.dumps({"ref": "main"}).encode(), repo=repo)
            print("started", wf)
        except Exception as e:
            print("could not start %s: %s (does LAB_REPO_TOKEN have Actions write?)" % (wf, str(e)[:80]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
