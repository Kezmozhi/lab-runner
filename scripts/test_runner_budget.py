"""Tests for runner_budget.py (no network). Research only, not trading advice."""
import datetime as dt, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import runner_budget as B
bad = []
def chk(name, got, want):
    if got != want: bad.append("%s: got %r want %r" % (name, got, want))
UTC = dt.timezone.utc
chk("jobs round up each", B.billed_minutes({"billable": {"UBUNTU": {"total_ms": 70000, "job_runs": [{"duration_ms": 10000}, {"duration_ms": 61000}]}}}), 3)
chk("no job list: total rounds up", B.billed_minutes({"billable": {"UBUNTU": {"total_ms": 61000}}}), 2)
chk("nothing billed", B.billed_minutes({}), 0)
now = dt.datetime(2026, 12, 9, 0, 0, tzinfo=UTC)
per = {"a.yml": {"2026-12-0%d" % d: 10 for d in range(1, 9)}}
used, proj, by = B.project(per, now)
chk("used", used, 80)
chk("projection: 10 a day for the 23 days left", round(proj), 80 + 230)
st = {"site_scan.yml": "active", "lab_web_hourly.yml": "active", "lab_daily_intake.yml": "active", "lab_borrow.yml": "active",
      "lab_weekly_inputs.yml": "active", "kaggle_chain.yml": "active"}
acts = B.decide(2300, st, now, [], {"site_scan.yml": 72, "lab_web_hourly.yml": 250})
chk("far over the line: both optional stages", sorted(acts), [("lab_web_hourly.yml", "disable"), ("site_scan.yml", "disable")])
chk("just over: the scan only (the bridge is the last resort)", B.decide(2000, st, now, [], {"site_scan.yml": 72, "lab_web_hourly.yml": 250}), [("site_scan.yml", "disable")])
chk("never a list job or a collector", [a for a in acts if a[0] in B.LISTS + B.COLLECTORS], [])
chk("under the line: nothing", B.decide(1800, st, now, []), [])
jan = dt.datetime(2027, 1, 1, 0, 30, tzinfo=UTC)
chk("the 1st: paused optional ones come back", B.decide(2300, dict(st, **{"site_scan.yml": "disabled_manually"}), jan, []), [("site_scan.yml", "enable")])
chk("lists, collectors and optional do not overlap", set(B.LISTS) & set(B.COLLECTORS) | set(B.OPTIONAL) & (set(B.LISTS) | set(B.COLLECTORS)), set())
chk("jobs: each rounds up, skipped free", B.job_minutes({"jobs": [{"started_at": "2026-12-08T23:27:37Z", "completed_at": "2026-12-08T23:28:47Z"},
    {"started_at": "2026-12-08T23:30:00Z", "completed_at": "2026-12-08T23:30:20Z"}, {"started_at": "x", "completed_at": "y", "conclusion": "skipped"}]}), 3)
chk("public repo: nothing to guard", B.is_public({"private": False, "visibility": "public"}), True)
chk("private repo: guarded", B.is_public({"private": True, "visibility": "private"}), False)
chk("unknown (failed read): guarded", B.is_public({}), False)
_calls = []
def _fake_api(path, token, data=None, method=None):
    _calls.append(path)
    return {"private": False, "visibility": "public"} if path == "" else (_ for _ in ()).throw(AssertionError("must not be called"))
_real, B.api = B.api, _fake_api
os.environ["GITHUB_TOKEN"] = "x"
B.main([])
chk("public: only the visibility is read, no run, no disable", _calls, [""])
B.api = _real
print("%d failed" % len(bad)); [print(b) for b in bad]; sys.exit(1 if bad else 0)
