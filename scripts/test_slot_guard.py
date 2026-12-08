import datetime as dt, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import slot_guard as g
U = dt.timezone.utc
def at(d, h, m): return dt.datetime(2026, 12, d, h, m, tzinfo=U)
bad = []
def chk(name, got, want):
    if got != want: bad.append("%s: got %r want %r" % (name, got, want))
mon = 7          # Monday 7 Dec 2026
chk("nothing ran by 13:55 -> all five", g.missed(at(mon, 13, 55), g.SLOTS, {}), ["runner:lab_shariah_daily.yml", "watchdog.yml", "judge_inputs.yml", "runner:lab_borrow.yml"])
chk("inside the grace time", g.missed(at(mon, 12, 20), g.SLOTS, {"watchdog.yml": [at(mon, 11, 8)], "runner:lab_shariah_daily.yml": [at(mon, 5, 30)]}), [])
chk("a run after the slot counts", g.missed(at(mon, 13, 55), g.SLOTS, {"runner:lab_shariah_daily.yml": [at(mon, 6, 0)], "watchdog.yml": [at(mon, 11, 30)],
    "judge_inputs.yml": [at(mon, 13, 10)], "runner:lab_borrow.yml": [at(mon, 13, 20)]}), [])
chk("12:05 run but 13:05 missing", g.missed(at(mon, 13, 40), g.SLOTS, {"runner:lab_shariah_daily.yml": [at(mon, 6, 0)], "watchdog.yml": [at(mon, 11, 9)],
    "judge_inputs.yml": [at(mon, 12, 7)], "runner:lab_borrow.yml": [at(mon, 13, 18)]}), ["judge_inputs.yml"])
chk("weekend: nothing", g.missed(at(6, 14, 0), g.SLOTS, {}), [])
chk("Wednesday: no watchdog slot", "watchdog.yml" in g.missed(at(9, 12, 0), g.SLOTS, {}), False)
chk("older than 12 h: Shariah (05:23) skipped at 18:00, the others not", g.missed(at(mon, 18, 0), g.SLOTS, {}), ["watchdog.yml", "judge_inputs.yml", "runner:lab_borrow.yml"])
chk("late borrow slot (20:47) missed at 21:20 though the 13:17 one ran", g.missed(at(mon, 21, 20), g.SLOTS, {"runner:lab_borrow.yml": [at(mon, 13, 18)], "watchdog.yml": [at(mon, 11, 8)],
    "judge_inputs.yml": [at(mon, 13, 6)]}), ["runner:lab_borrow.yml"])
chk("runner slots route to the runner repo and its own token", g.target("runner:lab_borrow.yml", "L", "R"), ("Kezmozhi/lab-runner", "lab_borrow.yml", "R"))
chk("lab slots keep the lab token", g.target("watchdog.yml", "L", "R"), ("Kemo-Stock/microcap-signal-lab-data", "watchdog.yml", "L"))
print("%d failed" % len(bad)); [print(b) for b in bad]; sys.exit(1 if bad else 0)
