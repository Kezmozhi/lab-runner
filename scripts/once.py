"""No double run (23 Dec 2026): is the work of this job's session or slot already saved? Research only, not trading advice.

A job can be started twice for one slot: by the missed-slot guard (on the spike-radar Worker's clock) and, hours later, by GitHub's own timer.
Every such workflow asks here first (.github/workflows/once.yml, a small job in front of the real one) and ends when the answer is "saved".
Only records that exist already are read: the intake log's session, the saved file's commit in the lab repo, the news logger's state, or
this repo's own run list (the guard's record). A failed first start leaves no such record, so it never blocks the second one.
Anything unreadable or unexpected = "not saved" = the job runs (a missed day is worse than a repeated one).
Slots come from slot_guard.SLOTS (one table). Prints words, times and counts only: this repo's logs are public.
usage: once.py JOB   (env LAB_REPO_TOKEN, GITHUB_TOKEN, HF_TOKEN, FORCE; writes go=true|false to GITHUB_OUTPUT)"""
import csv, datetime as dt, io, json, os, sys, time, urllib.error, urllib.parse, urllib.request
from zoneinfo import ZoneInfo

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import slot_guard as SG

UTC, NY = dt.timezone.utc, ZoneInfo("America/New_York")
LAB, RUNNER = SG.REPO, SG.RUNNER_REPO
ARCHIVE = "Kemo2026/microcap-research-archive"
# NYSE full-day closures, as the lab's radar_common.HOLIDAYS. A year that is missing here only means a holiday run happens as before.
HOLIDAYS = {
    2026: "01-01 01-19 02-16 04-03 05-25 06-19 07-03 09-07 11-26 12-25",
    2027: "01-01 01-18 02-15 03-26 05-31 06-18 07-05 09-06 11-25 12-24",
    2028: "01-17 02-21 04-14 05-29 06-19 07-04 09-04 11-23 12-25",
}
# job -> (lab branch, path, how its commit message starts, workflow file whose slots it follows)
COMMITS = {
    "shariah": ("checkpoint1", "data/live/shariah_screen.parquet", "Shariah daily", "lab_shariah_daily.yml"),
    "night_watch": ("checkpoint1", "data/live/ops/night_watch", "night-watch note", "lab_night_watch.yml"),
    "dossier": ("checkpoint1", "data/live/dossier/{day}.md", "dossier (shadow", "lab_dossier.yml"),
    "weekly_inputs": ("checkpoint1", "data/live/slow_inputs.parquet", "Spike Radar weekly inputs", "lab_weekly_inputs.yml"),
    "no_list": ("checkpoint1", "data/live/no_list/on_no_list.json", "On no list yet", "no_list_nightly.yml"),
    "borrow": ("main", "data/borrow", "Borrow data", None),
}
# IBKR's borrow snapshot, New York time: a file saved from 08:12 on is the pre-open one, from 15:40 on the late one (the Worker starts them at
# 08:26 and 15:45, GitHub's timer at 13:17 and 20:47 UTC, both inside the same windows in winter and summer)
BORROW_NY = ((8, 12), (15, 40))
HAND = "by hand"            # run-name of a start for chosen days or units: it says nothing about the slot's own work
BARS_FULL_MIN = 45          # pull_options.py stops itself after 45 minutes and still ends well: such a run may be cut short


def is_session(d):
    return d.weekday() < 5 and d.strftime("%m-%d") not in HOLIDAYS.get(d.year, "").split()


def last_closed_session(now):
    """the newest session whose after-hours (20:00 New York) are over, as the lab's intake counts it, holidays left out"""
    n = now.astimezone(NY)
    d = n.date()
    if n.hour < 20:
        d -= dt.timedelta(days=1)
    while not is_session(d):
        d -= dt.timedelta(days=1)
    return d


def last_slot(wf, now):
    """the newest slot of "runner:<wf>" in the guard's table that has come (LEAD_MIN early counts, as in the guard)"""
    best = None
    for name, hhmm, days, *_ in SG.SLOTS:
        if name != "runner:" + wf:
            continue
        h, m = map(int, hhmm.split(":"))
        for back in range(8):
            t = (now - dt.timedelta(days=back)).replace(hour=h, minute=m, second=0, microsecond=0)
            if back == 0 and t - now <= dt.timedelta(minutes=SG.LEAD_MIN) or back:
                if t.weekday() in days:
                    best = max(best or t, t)
                    break
    if best is None:
        raise ValueError("no slot")
    return best


def borrow_slot(now):
    n = now.astimezone(NY)
    for back in range(8):
        d = n.date() - dt.timedelta(days=back)
        if d.weekday() >= 5:
            continue
        for h, m in reversed(BORROW_NY):
            t = dt.datetime(d.year, d.month, d.day, h, m, tzinfo=NY)
            if t <= n:
                return t.astimezone(UTC)
    raise ValueError("no slot")


def stamp(s):
    return dt.datetime.fromisoformat(str(s).replace("Z", "+00:00")).astimezone(UTC)


def iso(t):
    return t.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---- the checks: each returns (saved?, words)
def intake(now, io_):
    # the session of the newest slot, not of this minute: a start left over from the day before, at 20:30 New York, must not take the new session early
    want = last_closed_session(last_slot("lab_daily_intake.yml", now)).isoformat()
    rows = csv.DictReader(io.StringIO(io_.lab_file("checkpoint1", "data/live/intake_log.csv")))
    ok = [r for r in rows if r.get("status") == "ok" and r.get("session") and stamp(r["run_utc"]) <= now]
    return any(r["session"] >= want for r in ok), "session %s in the intake log" % want


def news(now, io_):
    """a good read of EVERY feed since the Worker's last tick: when one failed, a second start reads again. The guard's own start comes right after a
    tick, so it always reads"""
    t = SG.last_tick(now)
    feeds = json.loads(io_.lab_file("news-state", "data/news_first_seen/state.json")).get("feeds", {})
    return bool(feeds) and all(f.get("last_ok_utc") and t <= stamp(f["last_ok_utc"]) <= now for f in feeds.values()), "a read of every feed since %s" % iso(t)


def committed(job, now, io_):
    branch, path, starts, wf = COMMITS[job]
    t = last_slot(wf, now) if wf else borrow_slot(now)
    since = t - dt.timedelta(minutes=SG.LEAD_MIN if wf else 0)
    for c in io_.lab_commits(branch, path.format(day=t.strftime("%Y-%m-%d")), since, now):
        if c["commit"]["message"].startswith(starts) and since <= stamp(c["commit"]["committer"]["date"]) <= now:
            return True, "the saved file of the slot %s" % iso(t)
    return False, "the saved file of the slot %s" % iso(t)


def good_run(wf, now, io_, max_min=None, after=None):
    """a run of this workflow for its own slot (never a push from a branch, never one started by hand for a chosen part) that ended well"""
    t = after or last_slot(wf, now)
    since = t if after else t - dt.timedelta(minutes=SG.LEAD_MIN)
    for r in io_.runner_runs(wf):
        if r.get("conclusion") != "success" or r.get("event") not in SG.STARTS or HAND in (r.get("display_title") or "") or not since <= stamp(r["created_at"]) <= now:
            continue
        if max_min and (stamp(r["updated_at"]) - stamp(r["run_started_at"])).total_seconds() >= max_min * 60:
            continue
        return True, "a good run since the slot %s" % iso(t)
    return False, "a good run since the slot %s" % iso(t)


def option_bars(now, io_):
    return good_run("lab_option_bars.yml", now, io_, BARS_FULL_MIN)


def refill(now, io_):
    """a good run AND the session's 5-minute file: the top-up step may fail without failing its run"""
    ok, words = good_run("lab_refill.yml", now, io_)
    if not ok:
        return ok, words
    day = last_closed_session(last_slot("lab_refill.yml", now)).isoformat()
    return io_.archive_has("full_real/intraday5m_topup/%s.parquet" % day), words + " and the 5-minute file of %s" % day


def night_card(now, io_):
    """the saved live card of the slot's session"""
    day = last_closed_session(last_slot("night_card_live.yml", now)).isoformat()
    return io_.archive_has("new_model/night_card_v1/live/%s/rows.parquet" % day), "the live card of %s" % day


def stock2(now, io_):
    """it follows the weekly inputs: a good run of its own that started after their newest save of this slot"""
    branch, path, starts, wf = COMMITS["weekly_inputs"]
    since = last_slot(wf, now) - dt.timedelta(minutes=SG.LEAD_MIN)
    saves = [stamp(c["commit"]["committer"]["date"]) for c in io_.lab_commits(branch, path, since, now) if c["commit"]["message"].startswith(starts)]
    if not saves:
        return False, "the weekly inputs of this slot"
    return good_run("stock2_facts.yml", now, io_, after=max(saves))


CHECKS = dict({"intake": intake, "news": news, "option_bars": option_bars, "refill": refill, "stock2": stock2, "night_card": night_card},
              **{j: (lambda now, io_, j=j: committed(j, now, io_)) for j in COMMITS})


class Net:
    """the few small reads: GitHub's API and the archive's file list. Three tries each"""
    def _get(self, url, token, accept="application/vnd.github+json", data=None):
        h = {"Accept": accept, "User-Agent": "lab-runner"}
        if token:
            h["Authorization"] = "Bearer " + token
        if data is not None:
            h["Content-Type"] = "application/json"
        for i in range(3):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=h), timeout=20) as r:
                    return r.read().decode("utf-8")
            except Exception as e:
                if i == 2 or (isinstance(e, urllib.error.HTTPError) and e.code in (401, 404, 422)):
                    raise
                time.sleep(3 * (i + 1))

    def lab_file(self, branch, path):
        return self._get("https://api.github.com/repos/%s/contents/%s?ref=%s" % (LAB, path, branch), os.environ.get("LAB_REPO_TOKEN"),
                         "application/vnd.github.raw+json")

    def lab_commits(self, branch, path, since, until):
        q = urllib.parse.urlencode(dict(sha=branch, path=path, since=iso(since), until=iso(until), per_page=30))
        return json.loads(self._get("https://api.github.com/repos/%s/commits?%s" % (LAB, q), os.environ.get("LAB_REPO_TOKEN")))

    def runner_runs(self, wf):
        return json.loads(self._get("https://api.github.com/repos/%s/actions/workflows/%s/runs?per_page=30" % (RUNNER, wf),
                                    os.environ.get("GITHUB_TOKEN")))["workflow_runs"]

    def archive_has(self, path):
        a = json.loads(self._get("https://huggingface.co/api/datasets/%s/paths-info/main" % ARCHIVE, os.environ.get("HF_TOKEN"), "application/json",
                                 json.dumps({"paths": [path]}).encode()))
        return any(x.get("path") == path for x in a)


def decide(job, now, io_, force=False):
    """(go, words). go is False only when the check says, without any doubt, that the work is saved"""
    if force:
        return True, "started by hand for a chosen part: runs"
    try:
        saved, words = CHECKS[job](now, io_)
    except Exception as e:
        return True, "the record could not be read (%s): runs" % type(e).__name__
    return (not saved), ("already saved (%s): nothing to do" if saved else "not saved yet (%s): runs") % words


def main(argv):
    go, words = decide(argv[0], dt.datetime.now(UTC), Net(), os.environ.get("FORCE", "").lower() == "true")
    print("%s: %s" % (argv[0], words))
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.write("go=%s\n" % ("true" if go else "false"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
