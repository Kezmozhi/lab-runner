"""Runner-account Actions budget guard (9 Dec 2026, Zero-Gap Data Plan audit 3, item 3). Research only, not trading advice.

Projects this account's billable minutes for the month (each run's billable time from the Actions timing API, rounded up to a whole minute
per job as GitHub bills; the rest of the month from each workflow's average per day of the last 7 days) and, when the projection passes
PAUSE_AT, disables the OPTIONAL workflows (display and ops only) until the 1st. It never touches a list job, a data collector or a refill:
priority lists > collectors > this guard > research. On the first run of a new month it enables again every OPTIONAL workflow it finds
disabled. Prints a one-line JSON report; never fails the run.
usage: runner_budget.py [--dry] [--now ISO]   (env GITHUB_TOKEN with actions: write on this repo)
"""
import calendar, datetime as dt, json, math, os, sys, urllib.request

REPO = "Kezmozhi/lab-runner"
FREE_MIN = 2000
PAUSE_AT = 1950
LISTS = ("lab_weekly_inputs.yml",)                                    # inputs of the lab's lists
COLLECTORS = ("lab_daily_intake.yml", "lab_borrow.yml", "lab_shariah_daily.yml", "news_first_seen.yml", "kaggle_chain.yml",
              "slot_guard.yml")                                      # data, refills and the guard that starts missed collector runs
OPTIONAL = ("site_scan.yml", "lab_web_hourly.yml")                    # display only, paused in this order:
STAGES = (("site_scan.yml", 1950), ("lab_web_hourly.yml", 1990))       # the dashboard scan past 1,950; the 10-minute web bridge only if the
                                                                       # projection without the scan is still past 1,990 (the last resort)
WINDOW_D = 7


def api(path, token, data=None, method=None):
    url = "https://api.github.com/repos/%s" % REPO + ("/" + path if path else "")
    req = urllib.request.Request(url, data=data,
                                 method=method or ("POST" if data is not None else "GET"),
                                 headers={"Authorization": "Bearer " + token, "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        b = r.read()
    return json.loads(b) if b else {}


def billed_minutes(timing):
    """whole billed minutes of one run: each job rounds up; the timing API gives billable ms per OS and per job"""
    bill = (timing or {}).get("billable") or {}
    jobs = [j.get("duration_ms", 0) for v in bill.values() for j in (v.get("job_runs") or [])]
    if jobs:
        return sum(math.ceil(ms / 60000) for ms in jobs if ms > 0)
    tot = sum(v.get("total_ms", 0) for v in bill.values())
    return math.ceil(tot / 60000) if tot > 0 else 0


def job_minutes(jobs):
    """whole minutes of a run from its jobs' start and end times (each job rounds up, as GitHub bills); skipped jobs cost nothing"""
    tot = 0
    for j in (jobs or {}).get("jobs") or []:
        s, c = j.get("started_at"), j.get("completed_at")
        if not s or not c or j.get("conclusion") == "skipped":
            continue
        sec = (dt.datetime.fromisoformat(c.replace("Z", "+00:00")) - dt.datetime.fromisoformat(s.replace("Z", "+00:00"))).total_seconds()
        if sec > 0:
            tot += math.ceil(sec / 60)
    return tot


def project(per_wf_day, now):
    """per_wf_day: {workflow: {YYYY-MM-DD: minutes}} for this month. Returns (used, projection, {wf: (used, ahead)})."""
    last = calendar.monthrange(now.year, now.month)[1]
    days_left = last - now.day + (1 - (now.hour * 60 + now.minute) / 1440)
    since = (now - dt.timedelta(days=WINDOW_D)).date().isoformat()
    out, used = {}, 0
    for wf, days in per_wf_day.items():
        u = sum(days.values())
        recent = sum(m for d, m in days.items() if d >= since)
        span = min(WINDOW_D, max(1.0, (now - dt.datetime(now.year, now.month, 1, tzinfo=now.tzinfo)).total_seconds() / 86400))
        ahead = recent / span * days_left
        out[wf] = (u, ahead)
        used += u
    return used, used + sum(a for _, a in out.values()), out


def decide(proj, states, now, paused_before, ahead=None):
    """the enable/disable actions, stage by stage. states: {workflow file: 'active'|'disabled_manually'|...}; ahead: {wf: minutes ahead}"""
    acts = []
    if now.day == 1:                                                  # a new month: whatever this guard paused comes back
        acts += [(wf, "enable") for wf in OPTIONAL if states.get(wf) not in (None, "active")]
        return acts
    p = proj
    for wf, line in STAGES:
        if p <= line:
            break
        if states.get(wf) == "active":
            acts.append((wf, "disable"))
        p -= (ahead or {}).get(wf, 0)
    return acts


def is_public(repo_json):
    """(9 Dec) a public repository has unlimited free Actions minutes: then this guard does nothing"""
    return bool(repo_json) and (repo_json.get("private") is False or repo_json.get("visibility") == "public")


def main(argv):
    dry = "--dry" in argv
    now = dt.datetime.now(dt.timezone.utc)
    if "--now" in argv:
        now = dt.datetime.fromisoformat(argv[argv.index("--now") + 1])
    token = os.environ.get("GITHUB_TOKEN", "")
    if not token:
        print("RUNNER_BUDGET no GITHUB_TOKEN: nothing done")
        return 0
    try:
        try:
            repo = api("", token)
        except Exception as e:                                        # unknown visibility: guard as a private repository
            print("RUNNER_BUDGET visibility not read (%s): guarded as private" % str(e)[:60])
            repo = {}
        if is_public(repo):
            print("RUNNER_BUDGET " + json.dumps({"asof": now.strftime("%Y-%m-%dT%H:%MZ"), "public": True,
                                                 "note": "public repository: unlimited minutes, nothing paused"}))
            return 0
        start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        runs, page = [], 1
        while True:
            js = api("actions/runs?per_page=100&page=%d&created=>=%s" % (page, start.strftime("%Y-%m-%d")), token)
            rs = js.get("workflow_runs") or []
            runs += rs
            if len(rs) < 100:
                break
            page += 1
        per = {}
        for r in runs:
            if r.get("status") != "completed":
                continue
            wf = (r.get("path") or "").split("/")[-1]
            m = billed_minutes(api("actions/runs/%d/timing" % r["id"], token))
            if m == 0:                                               # this account's timing API reports 0 billable: use the jobs' times
                m = job_minutes(api("actions/runs/%d/jobs?per_page=100" % r["id"], token))
            per.setdefault(wf, {}).setdefault(r["created_at"][:10], 0)
            per[wf][r["created_at"][:10]] += m
        used, proj, by = project(per, now)
        wfs = api("actions/workflows?per_page=100", token).get("workflows") or []
        states = {w["path"].split("/")[-1]: w["state"] for w in wfs}
        acts = decide(proj, states, now, [], {k: v[1] for k, v in by.items()})
        done = []
        for wf, a in acts:
            if dry:
                done.append((wf, a, "dry"))
                continue
            try:
                api("actions/workflows/%s/%s" % (wf, a), token, data=b"", method="PUT")
                done.append((wf, a, "ok"))
            except Exception as e:
                done.append((wf, a, str(e)[:60]))
        print("RUNNER_BUDGET " + json.dumps({"asof": now.strftime("%Y-%m-%dT%H:%MZ"), "used": used, "projection": round(proj),
                                             "free": FREE_MIN, "pause_at": PAUSE_AT, "actions": done,
                                             "by_workflow": {k: [v[0], round(v[1])] for k, v in sorted(by.items(), key=lambda kv: -kv[1][0] - kv[1][1])}}))
    except Exception as e:
        print("RUNNER_BUDGET error: %s" % str(e)[:120])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
