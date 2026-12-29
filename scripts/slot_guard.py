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
TICKS = (8, 23, 38, 53)   # the minutes at which the spike-radar Worker starts this guard (the lab's worker/src/lib.js GUARD_MINUTES)
MAX_AGE_H = 12      # never fire for a slot older than this (a very late start would be worse than none)
# (workflow file, "HH:MM" UTC, days of week Mon=0..Sun=6). Times copied from the cron lines on main; DST-switched crons are not listed
# (the lab's morning lists and the extreme-spike watch are started by their own trigger).
SLOTS = [
    ("runner:lab_shariah_daily.yml", "05:23", (0, 1, 2, 3, 4), 0),   # (9 Dec) moved off the lab account (budget guard paused it)
    ("watchdog.yml", "11:07", (0, 1, 3, 4)),
    ("judge_inputs.yml", "12:05", (0, 1, 2, 3, 4)),
    ("judge_inputs.yml", "13:05", (0, 1, 2, 3, 4)),
    ("runner:lab_borrow.yml", "13:17", (0, 1, 2, 3, 4)),           # (9 Dec) moved off the lab account (budget guard paused it)
    ("runner:lab_borrow.yml", "20:47", (0, 1, 2, 3, 4)),
    # (22 Dec 2026) every other timed job of this repo: on 21 Dec GitHub started 1 of about 40 news first-seen runs, no dossier and 1 of about 50 guard
    # runs. The spike-radar Worker now starts this guard every 15 minutes; a 4th field is the slot's own grace in minutes.
    # (23 Dec 2026, one clock) A start by GitHub's timer that comes later now ends at once (once.yml), so the grace no longer waits for it: this
    # guard, on the Worker's clock, starts the job at the first tick, and GitHub's timer is only the backup. The intake keeps 35 minutes (03:53, its
    # usual start until 19 Dec, kept so that it reads what it always read) and the dossier 40 (15:23, as until 18 Dec, after the 10:00 list).
    # The two jobs without a once check (minute history, tagger: each start does the NEXT part) keep their long grace.
    ("runner:lab_daily_intake.yml", "03:17", (1, 2, 3, 4, 5), 35),
    ("runner:lab_night_watch.yml", "05:20", (1, 2, 3, 4, 5), 0),
    ("runner:lab_option_bars.yml", "06:23", (1, 2, 3, 4, 5), 0),
    ("runner:lab_refill.yml", "06:47", (1, 2, 3, 4, 5), 0),
    ("runner:no_list_nightly.yml", "08:15", (1, 2, 3, 4, 5), 0),    # (24 Dec 2026) after the intake, the Shariah screen and the option bars
    ("runner:lab_reach.yml", "09:20", (1, 2, 3, 4, 5), 0),          # (26 Dec 2026) the reach record; a second start does nothing
    # (27 Dec 2026) the noon card from 4:20 New York: 08:20 UTC in summer, 09:20 in winter; 10:20 tries a failed morning again. It checks the hour itself and records a day once
    ("runner:lab_noon_card.yml", "08:20", (0, 1, 2, 3, 4), 0),
    ("runner:lab_noon_card.yml", "09:20", (0, 1, 2, 3, 4), 0),
    ("runner:lab_noon_card.yml", "10:20", (0, 1, 2, 3, 4), 0),
    # (28 Dec 2026) the re-start list after the night file; 05:50 and 07:05 try a failed evening again, all before 4:00 New York; Monday's start is for Friday's list. An evening is written once
    ("runner:lab_restart_list.yml", "02:35", (1, 2, 3, 4, 5), 0),
    ("runner:lab_restart_list.yml", "05:50", (1, 2, 3, 4, 5), 0),
    ("runner:lab_restart_list.yml", "07:05", (0, 1, 2, 3, 4, 5), 0),
    # (29 Dec 2026) PREPARED, NOT ACTIVE: the new model's evening list (amendment 113). The lines are opened together with the schedule of lab_new_model.yml, after the dated note. An evening is written once
    # ("runner:lab_new_model.yml", "03:20", (1, 2, 3, 4, 5), 0),
    # ("runner:lab_new_model.yml", "05:55", (1, 2, 3, 4, 5), 0),
    # ("runner:lab_new_model.yml", "07:10", (0, 1, 2, 3, 4, 5), 0),
    # ("runner:lab_new_model.yml", "11:05", (1, 2, 3, 4, 5), 0),
    # (28 Dec 2026) the weekly live score, on Sunday before the Sunday message of 15:00; 13:05 and 14:05 try a failed run again. A week is written once
    ("runner:lab_week_score.yml", "11:20", (6,), 0),
    ("runner:lab_week_score.yml", "13:05", (6,), 0),
    ("runner:lab_week_score.yml", "14:05", (6,), 0),
    ("runner:lab_dossier.yml", "14:40", (0, 1, 2, 3, 4), 40),
    ("runner:lab_weekly_inputs.yml", "13:17", (5,), 0),
    ("runner:lab_minute_history.yml", "03:23", (6,), 120),
    ("runner:model_tagger_daily.yml", "01:43", (0, 1, 2, 3, 4, 5, 6), 60),
]
# jobs that run again and again: (workflow, UTC hours, days, the longest gap in minutes before this guard starts one)
# (23 Dec 2026, one clock) gap 0 = once per tick of the Worker (every 15 minutes): news and the web build. Before, a gap of 20 with a tick of 15 gave
# one news read in 30 minutes. The other gaps are a little under the job's own rhythm (the CSV copies: every second tick).
WD, WE = (0, 1, 2, 3, 4), (5, 6)
EVERY = [
    ("runner:news_first_seen.yml", range(11, 24), WD, 0),
    ("runner:news_first_seen.yml", range(0, 24), WE, 170),
    ("runner:lab_web_nightly.yml", range(21, 24), WD, 0),
    ("runner:lab_web_nightly.yml", range(0, 6), (1, 2, 3, 4, 5), 0),
    ("runner:catalyst_csv_mirror.yml", range(0, 24), WD, 25),
    ("runner:kaggle_chain.yml", range(0, 24), (0, 1, 2, 3, 4, 5, 6), 420),
]
# the stock page facts follow the weekly inputs by GitHub's workflow_run event, which may not fire when this guard started those (its GITHUB_TOKEN). So
# when the inputs are saved and no run followed within AFTER_MIN minutes, the guard starts it; a second start ends at once (once.yml)
STOCK2, AFTER_MIN = "runner:stock2_facts.yml", 5
WEEKLY_SAVE = "commits?sha=checkpoint1&path=data/live/slow_inputs.parquet&per_page=10&since="
STARTS = ("schedule", "workflow_dispatch", "workflow_run")       # a run by a push to a branch is a trial, not a slot's run


def follow(now, saves, runs):
    """[STOCK2] when the newest save of the weekly inputs is AFTER_MIN minutes to MAX_AGE_H hours old and no run of it started since"""
    t = max(saves, default=None)
    if t is None or not AFTER_MIN <= (now - t).total_seconds() / 60.0 <= MAX_AGE_H * 60 or any(c >= t for c in runs):
        return []
    return [STOCK2]


def utc(s):
    return dt.datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)


def follow_read(now, token, rtoken):
    """follow() from the lab's commits and this repo's run list; an unreadable answer starts nothing"""
    if now.weekday() not in (5, 6):
        return []
    try:
        since = (now - dt.timedelta(hours=MAX_AGE_H)).strftime("%Y-%m-%dT%H:%M:%SZ")
        saves = [utc(c["commit"]["committer"]["date"]) for c in _api(WEEKLY_SAVE + since, token) if c["commit"]["message"].startswith("Spike Radar weekly inputs")]
        if not saves:
            return []
        js = _api("actions/workflows/%s/runs?per_page=20" % STOCK2[7:], rtoken, repo=RUNNER_REPO)
        return follow(now, saves, [utc(r["created_at"]) for r in js["workflow_runs"] if r["event"] in STARTS and "by hand" not in (r.get("display_title") or "")])
    except Exception as e:
        print("could not check the stock page facts: %s" % type(e).__name__)
        return []


def last_tick(now):
    """the newest minute at which the Worker started this guard"""
    t = now.replace(second=0, microsecond=0)
    while t.minute not in TICKS:
        t -= dt.timedelta(minutes=1)
    return t


def missed(now, slots, runs):
    """now: aware UTC datetime. runs: {workflow file: [created_at datetimes]}. Returns the workflow files to dispatch (once per file)."""
    out = []
    for wf, hhmm, days, *g in slots:
        grace = g[0] if g else GRACE_MIN
        if now.weekday() not in days:
            continue
        h, m = map(int, hhmm.split(":"))
        slot = now.replace(hour=h, minute=m, second=0, microsecond=0)
        age = (now - slot).total_seconds() / 60.0
        if age < grace or age > MAX_AGE_H * 60:
            continue
        since = slot - dt.timedelta(minutes=LEAD_MIN)
        if any(c >= since for c in runs.get(wf, [])):
            continue
        if wf not in out:
            out.append(wf)
    return out


def overdue(now, every, runs):
    """the repeated jobs whose newest run (queued, running or finished) is older than their gap (0: than the last tick), in their hours. runs as in
    missed()"""
    out = []
    for wf, hours, days, gap in every:
        if now.weekday() not in days or now.hour not in hours or wf in out:
            continue
        last = max(runs.get(wf, []), default=None)
        if last is None or (last < last_tick(now) if gap == 0 else (now - last).total_seconds() / 60.0 > gap):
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
    for wf in sorted({s[0] for s in SLOTS} | {e[0] for e in EVERY}):
        try:
            repo, f, tok = target(wf, token, rtoken)
            js = _api("actions/workflows/%s/runs?per_page=10" % f, tok, repo=repo)
            runs[wf] = [dt.datetime.strptime(r["created_at"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc) for r in js.get("workflow_runs", [])]
        except Exception as e:
            print("could not read runs of %s: %s" % (wf, str(e)[:80]))
            runs[wf] = [now]              # unknown is not missed: never dispatch this one on a failed read; the others are still checked
    todo = missed(now, SLOTS, runs)
    todo += [w for w in overdue(now, EVERY, runs) if w not in todo]
    todo += follow_read(now, token, rtoken)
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
