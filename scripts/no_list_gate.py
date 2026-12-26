"""May the count of the stocks on no list start now? (24 Dec 2026) It shares the Alpaca key with the lists and the declared SEC contact with the intake, so it waits
while New York is in or shortly before the night list (20:20 to 21:30) or the morning lists (9:00 to 9:45), and while a job that reads SEC with the same contact is at
work. A full count takes about 20 minutes, so the hours close 40 minutes early. It looks again every minute; after MAX_MIN minutes it gives up and the next night makes
it up. An unreadable run list counts as busy. Prints words and times only: this repo's logs are public. Research only, not trading advice.
usage: no_list_gate.py [the caller's own workflow file]   (env GITHUB_TOKEN; writes go=true|false to GITHUB_OUTPUT)"""
import datetime as dt, json, os, sys, time, urllib.request
from zoneinfo import ZoneInfo

NY = ZoneInfo("America/New_York")
CLOSED = (((8, 20), (9, 45)), ((19, 40), (21, 30)))
SHARED = ("lab_daily_intake.yml", "lab_shariah_daily.yml", "lab_weekly_inputs.yml", "night_card_live.yml")          # missing_tickers.yml has the same concurrency group: the queue keeps the two apart
MAX_MIN = 120


def closed(now):
    n = now.astimezone(NY)
    return any(a <= (n.hour, n.minute) < b for a, b in CLOSED)


def busy(read, me=""):
    """the first job of SHARED that is at work or cannot be read, or None"""
    for wf in SHARED:
        if wf == me:                                                                 # its own run is at work, of course
            continue
        try:
            if any(r["status"] != "completed" for r in read(wf)):
                return wf
        except Exception:
            return wf
    return None


def runs(wf):
    q = urllib.request.Request("https://api.github.com/repos/Kezmozhi/lab-runner/actions/workflows/%s/runs?per_page=5" % wf,
                               headers={"Authorization": "Bearer " + os.environ.get("GITHUB_TOKEN", ""), "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(q, timeout=20) as r:
        return json.loads(r.read())["workflow_runs"]


def wait(clock, read, sleep, me=""):
    """(go, words)"""
    t0, why = clock(), ""
    while (clock() - t0).total_seconds() <= MAX_MIN * 60:
        why = "the lists' hours in New York" if closed(clock()) else busy(read, me)
        if not why:
            return True, "free after %d minutes" % ((clock() - t0).total_seconds() // 60)
        sleep(60)
    return False, "not free for %d minutes (%s): the next night makes it up" % (MAX_MIN, why)


def main():
    go, words = wait(lambda: dt.datetime.now(dt.timezone.utc), runs, time.sleep, sys.argv[1] if len(sys.argv) > 1 else "")
    print(words)
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.write("go=%s\n" % ("true" if go else "false"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
