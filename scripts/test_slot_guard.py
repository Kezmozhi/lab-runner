import datetime as dt, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import slot_guard as g
U = dt.timezone.utc
def at(d, h, m): return dt.datetime(2026, 12, d, h, m, tzinfo=U)
bad = []
OLD = [x[:3] for x in g.SLOTS if len(x) == 3 or "shariah" in x[0]]          # the slots of 7-9 Dec; the ones of 22 Dec (with their own grace) are tested below
def chk(name, got, want):
    if got != want: bad.append("%s: got %r want %r" % (name, got, want))
mon = 7          # Monday 7 Dec 2026
chk("nothing ran by 13:55 -> all five", g.missed(at(mon, 13, 55), OLD, {}), ["runner:lab_shariah_daily.yml", "watchdog.yml", "judge_inputs.yml", "runner:lab_borrow.yml"])
chk("inside the grace time", g.missed(at(mon, 12, 20), OLD, {"watchdog.yml": [at(mon, 11, 8)], "runner:lab_shariah_daily.yml": [at(mon, 5, 30)]}), [])
chk("a run after the slot counts", g.missed(at(mon, 13, 55), OLD, {"runner:lab_shariah_daily.yml": [at(mon, 6, 0)], "watchdog.yml": [at(mon, 11, 30)],
    "judge_inputs.yml": [at(mon, 13, 10)], "runner:lab_borrow.yml": [at(mon, 13, 20)]}), [])
chk("12:05 run but 13:05 missing", g.missed(at(mon, 13, 40), OLD, {"runner:lab_shariah_daily.yml": [at(mon, 6, 0)], "watchdog.yml": [at(mon, 11, 9)],
    "judge_inputs.yml": [at(mon, 12, 7)], "runner:lab_borrow.yml": [at(mon, 13, 18)]}), ["judge_inputs.yml"])
chk("weekend: nothing", g.missed(at(6, 14, 0), OLD, {}), [])
chk("Wednesday: no watchdog slot", "watchdog.yml" in g.missed(at(9, 12, 0), OLD, {}), False)
chk("older than 12 h: Shariah (05:23) skipped at 18:00, the others not", g.missed(at(mon, 18, 0), OLD, {}), ["watchdog.yml", "judge_inputs.yml", "runner:lab_borrow.yml"])
chk("late borrow slot (20:47) missed at 21:20 though the 13:17 one ran", g.missed(at(mon, 21, 20), OLD, {"runner:lab_borrow.yml": [at(mon, 13, 18)], "watchdog.yml": [at(mon, 11, 8)],
    "judge_inputs.yml": [at(mon, 13, 6)]}), ["runner:lab_borrow.yml"])
chk("runner slots route to the runner repo and its own token", g.target("runner:lab_borrow.yml", "L", "R"), ("Kezmozhi/lab-runner", "lab_borrow.yml", "R"))
chk("lab slots keep the lab token", g.target("watchdog.yml", "L", "R"), ("Kemo-Stock/microcap-signal-lab-data", "watchdog.yml", "L"))
# (22 Dec) the other jobs, with their own grace, and the repeated ones
tue = 8
chk("intake: inside its grace", "runner:lab_daily_intake.yml" in g.missed(at(tue, 3, 38), g.SLOTS, {}), False)
chk("intake: started at the 03:53 tick", "runner:lab_daily_intake.yml" in g.missed(at(tue, 3, 53), g.SLOTS, {}), True)
chk("intake: a late cron run counts", "runner:lab_daily_intake.yml" in g.missed(at(tue, 5, 8), g.SLOTS, {"runner:lab_daily_intake.yml": [at(tue, 4, 58)]}), False)
chk("intake: not on Monday", "runner:lab_daily_intake.yml" in g.missed(at(mon, 6, 0), g.SLOTS, {}), False)
chk("dossier: not before the 10:00 list", "runner:lab_dossier.yml" in g.missed(at(mon, 15, 8), g.SLOTS, {}), False)
chk("dossier at 15:23", "runner:lab_dossier.yml" in g.missed(at(mon, 15, 23), g.SLOTS, {}), True)
J = "judge_inputs.yml"
chk("night judge inputs: missed -> started at the 01:38 tick", J in g.missed(at(tue, 1, 38), g.SLOTS, {}), True)
chk("night judge inputs: the Worker's 01:30 run counts", J in g.missed(at(tue, 1, 38), g.SLOTS, {J: [at(tue, 1, 30)]}), False)
chk("night judge inputs: yesterday's 13:01 run does not count", J in g.missed(at(tue, 1, 38), g.SLOTS, {J: [at(mon, 13, 1)]}), True)
chk("night judge inputs: not before the slot", J in g.missed(at(tue, 1, 23), g.SLOTS, {}), False)
chk("night judge inputs: Saturday yes, Monday no", (J in g.missed(at(12, 1, 38), g.SLOTS, {}), J in g.missed(at(mon, 1, 38), g.SLOTS, {})), (True, False))
fresh = lambda t: {e[0]: [t] for e in g.EVERY}
now = at(tue, 14, 0)
chk("all fresh: nothing", g.overdue(now, g.EVERY, fresh(now - dt.timedelta(minutes=5))), [])
chk("news: at the next tick, 15 minutes after the last start", g.overdue(at(tue, 14, 8), g.EVERY, fresh(at(tue, 13, 53))), ["runner:news_first_seen.yml"])
r = fresh(now - dt.timedelta(minutes=5)); r["runner:news_first_seen.yml"] = [at(tue, 13, 52)]
chk("news: none since the 13:53 tick", g.overdue(now, g.EVERY, r), ["runner:news_first_seen.yml"])
r = fresh(at(tue, 3, 0) - dt.timedelta(minutes=5)); r["runner:news_first_seen.yml"] = []
chk("news outside its hours", g.overdue(at(tue, 3, 0), g.EVERY, r), [])
r = fresh(at(tue, 22, 0) - dt.timedelta(minutes=5)); r["runner:lab_web_nightly.yml"] = [at(tue, 21, 20)]
chk("web build 40 min old at 22:00", g.overdue(at(tue, 22, 0), g.EVERY, r), ["runner:lab_web_nightly.yml"])
r = fresh(at(6, 12, 0) - dt.timedelta(minutes=70))
chk("weekend: slower gaps", g.overdue(at(6, 12, 0), g.EVERY, r), [])
import re, glob
here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".github", "workflows")
for w in sorted({x[0] for x in g.SLOTS + g.EVERY if x[0].startswith("runner:")}):
    f = os.path.join(here, w[len("runner:"):])
    chk("exists and can be dispatched: " + w, os.path.exists(f) and "workflow_dispatch" in open(f).read(), True)
print("%d failed" % len(bad)); [print(b) for b in bad]; sys.exit(1 if bad else 0)
