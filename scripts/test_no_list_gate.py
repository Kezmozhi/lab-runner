"""Tests of no_list_gate.py (no network). usage: python3 scripts/test_no_list_gate.py"""
import datetime as dt, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import no_list_gate as G
U, bad = dt.timezone.utc, []
def chk(name, got, want):
    if got != want: bad.append("%s: got %r want %r" % (name, got, want))
at = lambda m, d, h, mi: dt.datetime(2026, m, d, h, mi, tzinfo=U)
for t, w in ((at(12, 22, 8, 23), False), (at(12, 22, 13, 19), False), (at(12, 22, 13, 20), True), (at(12, 22, 14, 44), True), (at(12, 22, 14, 45), False), (at(12, 22, 0, 40), True), (at(12, 22, 2, 29), True),
             (at(12, 22, 2, 30), False), (at(7, 7, 12, 20), True), (at(7, 7, 13, 45), False), (at(7, 7, 8, 23), False)):
    chk("closed at %s" % t, G.closed(t), w)
idle = lambda wf: [{"status": "completed"}]
chk("idle", G.busy(idle), None)
chk("the intake is at work", G.busy(lambda wf: [{"status": "in_progress" if "intake" in wf else "completed"}]), "lab_daily_intake.yml")
chk("its own run does not block it", G.busy(lambda wf: [{"status": "in_progress" if wf == "night_card_live.yml" else "completed"}], "night_card_live.yml"), None)
def broken(wf): raise OSError()
chk("an unreadable list counts as busy", G.busy(broken), "lab_daily_intake.yml")


def play(start, read):
    now = [start]
    def sleep(s): now[0] += dt.timedelta(seconds=s)
    return G.wait(lambda: now[0], lambda wf: read(wf, now[0]), sleep)[0], now[0]
chk("free at once", play(at(12, 22, 8, 23), lambda wf, t: idle(wf)), (True, at(12, 22, 8, 23)))
chk("a late start before the morning lists waits until 9:45 New York", play(at(12, 22, 13, 30), lambda wf, t: idle(wf)), (True, at(12, 22, 14, 45)))
chk("a late intake is waited for", play(at(12, 22, 8, 23), lambda wf, t: [{"status": "completed" if t >= at(12, 22, 9, 0) else "in_progress"}]), (True, at(12, 22, 9, 0)))
chk("never free: no start", play(at(12, 22, 8, 23), lambda wf, t: broken(wf))[0], False)
wf = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".github", "workflows")
for w in G.SHARED:
    chk("exists: " + w, os.path.exists(os.path.join(wf, w)), True)
print("%d failed" % len(bad)); [print(b) for b in bad]; sys.exit(1 if bad else 0)
