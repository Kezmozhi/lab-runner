"""Tests of once.py and of the one clock (no network): for every job, the first start works, the second ends at once, a failed first start does not
block the second; the workflow files are wired; and a replay of 21-23 Dec 2026 with GitHub's real start times. usage: python3 scripts/test_once.py [--replay]"""
import datetime as dt, glob, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import once as o, slot_guard as g
U = dt.timezone.utc
def at(d, h, m, s=0): return dt.datetime(2026, 12, d, h, m, s, tzinfo=U)
bad, n = [], 0
def chk(name, got, want):
    global n
    n += 1
    if got != want: bad.append("%s: got %r want %r" % (name, got, want))


class Fake:
    """what each job leaves behind: only a good run leaves it"""
    def __init__(self): self.log, self.feeds, self.saved, self.runs, self.arch, self.broken = [], {}, [], {}, set(), False
    def _ok(self):
        if self.broken: raise OSError("no answer")
    def lab_file(self, branch, path):
        self._ok()
        if path.endswith("intake_log.csv"):
            assert branch == "checkpoint1"
            return "run_utc,session,status\n" + "".join("%s,%s,%s\n" % (o.iso(t), s, st) for t, s, st in self.log)
        assert (branch, path) == ("news-state", "data/news_first_seen/state.json")
        return json.dumps({"seen": [], "feeds": self.feeds})
    def lab_commits(self, branch, path, since, until):
        self._ok()
        return [{"commit": {"message": m, "committer": {"date": o.iso(t)}}} for t, b, p, m in self.saved if b == branch and p.startswith(path) and since <= t <= until]
    def runner_runs(self, wf): self._ok(); return self.runs.get(wf, [])
    def archive_has(self, path): self._ok(); return path in self.arch
    # ---- one run of a job, from t0 to t1
    def work(self, job, t0, t1, good=True, title="x", event="workflow_dispatch"):
        wf = {"option_bars": "lab_option_bars.yml", "refill": "lab_refill.yml", "stock2": "stock2_facts.yml"}.get(job)
        if wf:
            self.runs.setdefault(wf, []).insert(0, {"conclusion": "success" if good else "failure", "display_title": title, "event": event, "created_at": o.iso(t0),
                                                    "run_started_at": o.iso(t0), "updated_at": o.iso(t1)})
        if job == "intake":
            s = o.last_closed_session(t0).isoformat()
            self.log.append((t1, s, "ok" if good else "failed"))
        elif job == "news":
            for f in ("sec_8k", "prnewswire"): self.feeds.setdefault(f, {})["last_ok_utc" if good else "last_error_utc"] = o.iso(t0)
        elif job in o.COMMITS and good:
            b, p, m, _ = o.COMMITS[job]
            self.saved.append((t1, b, p.format(day=t0.strftime("%Y-%m-%d")), m + " x"))
        elif job == "night_card" and good:
            self.arch.add("new_model/night_card_v1/live/%s/rows.parquet" % o.last_closed_session(t0))
        elif job == "refill" and good:
            self.arch.add("full_real/intraday5m_topup/%s.parquet" % o.last_closed_session(t0))


go = lambda job, now, f, force=False: o.decide(job, now, f, force)[0]
# job: (first start, its end, GitHub's late start) from the real doubles of 21-23 Dec, and the next slot's start
CASES = {
    "intake": (at(22, 5, 36), at(22, 6, 53), at(22, 10, 10), at(23, 3, 53)),
    "shariah": (at(22, 7, 8), at(22, 7, 10), at(22, 12, 46), at(23, 5, 23)),
    "night_watch": (at(22, 7, 8), at(22, 7, 9), at(22, 12, 50), at(23, 5, 23)),
    "option_bars": (at(22, 7, 53), at(22, 8, 14), at(22, 14, 24), at(23, 6, 23)),
    "refill": (at(22, 7, 53), at(22, 7, 57), at(22, 14, 39), at(23, 6, 53)),
    "dossier": (at(21, 21, 11), at(21, 21, 13), at(21, 22, 12), at(22, 15, 23)),
    "borrow": (at(21, 20, 45), at(21, 20, 46), at(21, 21, 41), at(22, 13, 26)),
    "weekly_inputs": (at(19, 13, 23), at(19, 13, 56), at(19, 13, 58), at(26, 13, 23)),
    "no_list": (at(22, 8, 23), at(22, 8, 47), at(22, 13, 5), at(23, 8, 23)),
    "night_card": (at(22, 2, 38), at(22, 3, 12), at(22, 9, 5), at(23, 2, 38)),
    "news": (at(22, 17, 38, 50), at(22, 17, 39, 20), at(22, 17, 49), at(22, 17, 53, 50)),
}
for j, (a, b, late, nxt) in CASES.items():
    f = Fake()
    chk(j + ": the first start works", go(j, a, f), True)
    f.work(j, a, b)
    chk(j + ": the second ends at once", go(j, late, f), False)
    chk(j + ": the second works when forced by hand", go(j, late, f, True), True)
    chk(j + ": the next slot works", go(j, nxt, f), True)
    f.broken = True
    chk(j + ": an unreadable record never stops the job", go(j, late, f), True)
    f = Fake(); f.work(j, a, b, good=False)
    chk(j + ": a failed first start does not block", go(j, late, f), True)
    f.work(j, late, late + dt.timedelta(seconds=5))
    chk(j + ": and after the good second one, the third ends", go(j, late + dt.timedelta(seconds=9), f), False)
# details
f = Fake(); f.log = [(at(19, 4, 34), "2026-12-18", "ok"), (at(22, 6, 53), "2026-12-21", "partial")]
chk("intake: a partial run does not block", go("intake", at(22, 10, 10), f), True)
chk("intake: Monday's left-over start at 20:30 New York ends (Friday is saved)", go("intake", at(22, 1, 30), f), False)
f.log = [(at(25, 4, 30), "2026-12-24", "ok")]
chk("intake: after the Christmas holiday there is no new session", go("intake", at(26, 3, 53), f), False)
f = Fake(); f.work("dossier", at(21, 15, 23), at(21, 15, 25))
chk("dossier: Monday's start arriving after midnight ends", go("dossier", at(22, 1, 0), f), False)
f = Fake(); f.saved = [(at(19, 14, 25), "checkpoint1", "data/live/shariah_screen.parquet", "Spike Radar weekly inputs: x")]
chk("shariah: the weekly job's save of the same file is not the daily run", go("shariah", at(19, 14, 30), f), True)
f = Fake(); f.work("borrow", at(22, 13, 26), at(22, 13, 27))
chk("borrow: the late start of the morning slot (14:55 New York) ends", go("borrow", at(22, 19, 55), f), False)
chk("borrow: and the 15:45 one still works", go("borrow", at(22, 20, 45), f), True)
chk("borrow, summer: 08:26 and 15:45 New York, and GitHub's 13:17 and 20:47 UTC, are in the same windows",
    [o.borrow_slot(dt.datetime(2027, 7, 6, h, m, tzinfo=U)).hour for h, m in ((12, 26), (13, 17), (19, 45), (20, 47))], [12, 12, 19, 19])
f = Fake(); f.work("option_bars", at(22, 7, 53), at(22, 8, 40))
chk("option bars: a run cut by its 45 minutes does not block", go("option_bars", at(22, 14, 24), f), True)
f = Fake(); f.work("option_bars", at(22, 7, 53), at(22, 8, 0), title="Lab option daily bars (runner), by hand")
chk("option bars: a start by hand for chosen days does not block", go("option_bars", at(22, 14, 24), f), True)
f = Fake(); f.work("refill", at(22, 7, 53), at(22, 7, 57)); f.arch.clear()
chk("refill: a good run whose 5-minute file is missing does not block", go("refill", at(22, 14, 39), f), True)
f = Fake(); f.work("refill", at(22, 7, 53), at(22, 7, 57), title="Lab refill and 5-minute top-up (runner), by hand")
chk("refill: a start by hand with chosen inputs does not block", go("refill", at(22, 14, 39), f), True)
f = Fake(); f.work("news", at(22, 17, 38, 50), at(22, 17, 39)); f.feeds["globenewswire"] = {"last_ok_utc": o.iso(at(22, 17, 24)), "last_error_utc": o.iso(at(22, 17, 38, 50))}
chk("news: one failed feed of three: the second start reads again", go("news", at(22, 17, 49), f), True)
f = Fake(); chk("news: an empty feeds table is not a read", go("news", at(22, 17, 49), f), True)
for m in ("night-watch by hand: note (x", "night-watch, no reader answered: note (x"):
    f = Fake(); f.saved = [(at(22, 5, 24), "checkpoint1", "data/live/ops/night_watch", m)]
    chk("night_watch: does not block: " + m, go("night_watch", at(22, 12, 50), f), True)
f = Fake(); f.saved = [(at(22, 15, 25), "checkpoint1", "data/live/dossier/2026-12-22.md", "dossier, no reader answered (shadow, not sent")]
chk("dossier: one that no reader read does not block", go("dossier", at(22, 20, 30), f), True)
# stock2: Saturday 26 Dec, the weekly inputs saved at 13:55
f = Fake(); chk("stock2: no weekly inputs yet: works", go("stock2", at(26, 13, 50), f), True)
f.work("weekly_inputs", at(26, 13, 23), at(26, 13, 55))
chk("stock2: the first start works", go("stock2", at(26, 13, 56), f), True)
f.work("stock2", at(26, 13, 56), at(26, 13, 57), good=False, event="workflow_run")
chk("stock2: a failed first start does not block, though the weekly inputs are saved", go("stock2", at(26, 15, 0), f), True)
f.work("stock2", at(26, 14, 0), at(26, 14, 9), event="push"); f.work("stock2", at(26, 14, 0), at(26, 14, 9), title="x, by hand")
chk("stock2: a branch trial or a start by hand for a part does not block", go("stock2", at(26, 15, 0), f), True)
f.work("stock2", at(26, 15, 0), at(26, 15, 9), event="workflow_run")
chk("stock2: ends after a good run", go("stock2", at(26, 16, 0), f), False)
f.work("weekly_inputs", at(26, 17, 0), at(26, 17, 30))
chk("stock2: works again after a newer save of the inputs", go("stock2", at(26, 17, 31), f), True)
f = Fake(); f.work("stock2", at(26, 13, 50), at(26, 13, 59)); f.work("weekly_inputs", at(26, 13, 23), at(26, 13, 55))
chk("stock2: a run that began before the save does not count", go("stock2", at(26, 14, 0), f), True)
S = [at(26, 13, 55)]
chk("guard: stock2 is left to GitHub's own event at first", g.follow(at(26, 13, 58), S, []), [])
chk("guard: no run followed: it starts stock2", g.follow(at(26, 14, 8), S, [at(19, 14, 25)]), [g.STOCK2])
chk("guard: a run followed: nothing", g.follow(at(26, 14, 8), S, [at(26, 13, 56)]), [])
chk("guard: no save, or an old one: nothing", (g.follow(at(26, 14, 8), [], []), g.follow(at(27, 14, 8), S, [])), ([], []))
chk("an unknown job runs", go("nothing", at(19, 15, 0), f), True)
# wiring: every gated workflow asks once.yml first, its real job needs the answer and runs when the answer is missing; every other job of the
# guard's table is one that checks for itself or goes on where it stopped
wf_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".github", "workflows")
gated = {}
for p in glob.glob(os.path.join(wf_dir, "*.yml")):
    t = open(p).read()
    if "uses: ./.github/workflows/once.yml" not in t: continue
    j = re.search(r"\n    with:\n      job: (\w+)\n", t).group(1); gated[os.path.basename(p)] = j
    jobs = re.findall(r"^  (\w+):", t[t.index("\njobs:\n"):], re.M)
    chk(j + ": two jobs, once first", (jobs[0], len(jobs)), ("once", 2))
    chk(j + ": the real job waits for the answer", "    needs: once\n    if: ${{ !cancelled() && needs.once.outputs.go != 'false' }}\n" in t, True)
    chk(j + ": one start at a time", "\nconcurrency:\n" in t and "cancel-in-progress: false" in t, True)
    chk(j + ": known to once.py", j in o.CHECKS, True)
# every input that chooses a part must be in the run's name (once.py reads it there); a new input without it fails here
for w in ("lab_refill.yml", "lab_option_bars.yml", "stock2_facts.yml"):
    t = open(os.path.join(wf_dir, w)).read()
    inputs = set(re.findall(r"^      (\w+):", t[t.index("    inputs:\n"):t.index("\npermissions:")], re.M)) - {"force"}
    name = re.search(r"^run-name: .*$", t, re.M).group(0)
    chk(w + ": every input is in the run-name", {i for i in inputs if "inputs." + i not in name}, set())
chk("every check is wired", sorted(gated.values()), sorted(o.CHECKS))
SELF = {"lab_web_nightly.yml", "catalyst_csv_mirror.yml", "kaggle_chain.yml", "lab_minute_history.yml", "model_tagger_daily.yml"}
chk("every job of the guard is gated or checks itself", {x[0][7:] for x in g.SLOTS + g.EVERY if x[0].startswith("runner:")} - set(gated) - SELF, set())

# ---- replay: GitHub's real `schedule` starts of 21-23 Dec 2026 (UTC, to 23 Dec 12:30), the Worker's guard at every tick (its 116 starts from 22 Dec 07:08
# to 23 Dec 11:53 all came, each within 32 s) and the Worker's own two borrow starts. Every decision is made by the real functions.
GITHUB = {
    "news_first_seen": "21 20:01, 22 02:07, 22 17:49, 22 22:41, 23 02:56",
    "lab_daily_intake": "22 10:10, 23 09:56",
    "lab_shariah_daily": "21 06:13, 22 12:46, 23 12:24",
    "lab_night_watch": "22 12:50, 23 12:29",
    "lab_option_bars": "22 14:24",
    "lab_refill": "22 14:39",
    "lab_dossier": "21 22:12, 22 20:30",
    "lab_borrow": "21 21:41, 22 02:24, 22 19:55, 23 00:45",
}
JOB = {k[:-4]: v for k, v in gated.items()}
MIN = {"intake": 77, "option_bars": 13, "refill": 3, "shariah": 2, "borrow": 1, "dossier": 2, "night_watch": 1, "news": 1}


def replay(d0=21, end=at(23, 12, 31)):
    f = Fake(); f.log = [(at(19, 4, 34), "2026-12-18", "ok")]
    f.work("refill", at(19, 6, 53), at(19, 6, 56)); f.work("option_bars", at(19, 6, 23), at(19, 6, 36))
    ev = [(at(int(x[:2]), int(x[3:5]), int(x[6:8])), "github", w) for w, l in GITHUB.items() for x in l.split(", ") if x]
    ev += [(at(d, h, m), "worker", "lab_borrow") for d in (21, 22, 23) for h, m in ((13, 26), (20, 45))]
    t = at(d0, 0, 8, 35)
    while t < end:
        ev.append((t, "guard", None)); t += dt.timedelta(minutes=15)
    created, free, out = {}, {}, []
    def start(t, by, w):
        name = "runner:%s.yml" % w
        created.setdefault(name, []).append((t, by))
        t0 = max(t, free.get(w, t)) + dt.timedelta(seconds=20)                   # the queue of its concurrency group, then the once job
        did = go(JOB[w], t0, f)
        t1 = t0 + dt.timedelta(minutes=MIN[JOB[w]] if did else 0)
        if did: f.work(JOB[w], t0, t1)
        free[w] = t1
        out.append((t, by, w, did))
    for t, by, w in sorted(ev, key=lambda e: (e[0], e[1])):
        if t >= end: continue
        if by != "guard": start(t, by, w); continue
        runs = {k: [c for c, _ in v] for k, v in created.items()}
        todo = g.missed(t, g.SLOTS, runs)
        todo += [x for x in g.overdue(t, g.EVERY, runs) if x not in todo]
        for x in todo:
            if x.startswith("runner:") and x[7:-4] in JOB and x[7:-4] in GITHUB: start(t + dt.timedelta(seconds=15), "guard", x[7:-4])
    return out


R = replay()
def worked(w, d): return [t for t, by, x, did in R if x == w and did and t.day == d]
for w, d, first in (("lab_shariah_daily", 21, "05:23"), ("lab_dossier", 21, "15:23"), ("lab_daily_intake", 22, "03:53"), ("lab_shariah_daily", 22, "05:23"),
                    ("lab_night_watch", 22, "05:23"), ("lab_option_bars", 22, "06:23"), ("lab_refill", 22, "06:53"), ("lab_dossier", 22, "15:23"),
                    ("lab_daily_intake", 23, "03:53"), ("lab_shariah_daily", 23, "05:23"), ("lab_night_watch", 23, "05:23")):
    chk("replay: %s on %d Dec works once, at %s" % (w, d, first), [t.strftime("%H:%M") for t in worked(w, d)], [first])
chk("replay: borrow works twice a day", [t.strftime("%d %H:%M") for d in (21, 22) for t in worked("lab_borrow", d)], ["21 13:26", "21 20:45", "22 13:26", "22 20:45"])
for d in (21, 22):
    N = [t for t in worked("news_first_seen", d) if t.hour >= 11]
    gaps = [(b - a).total_seconds() / 60 for a, b in zip(N, N[1:])]
    chk("replay: news on %d Dec, 52 reads, never more than 15 minutes apart, the first at 11:08" % d, (len(N), max(gaps) <= 15.1, N[0].strftime("%H:%M")), (52, True, "11:08"))
if "--replay" in sys.argv:
    print("day   job                 worked at (UTC)                              ended at once")
    for d in (21, 22, 23):
        for w in GITHUB:
            W, S = worked(w, d), [(t, by) for t, by, x, did in R if x == w and not did and t.day == d]
            ws = "%d reads, %s to %s" % (len(W), W[0].strftime("%H:%M"), W[-1].strftime("%H:%M")) if len(W) > 4 else ", ".join(t.strftime("%H:%M") for t in W) or "-"
            print("%d    %-19s %-44s %s" % (d, w, ws, ", ".join("%s %s" % (t.strftime("%H:%M"), by) for t, by in S) or "-"))
print("%d checks, %d failed" % (n, len(bad))); [print(b) for b in bad]; sys.exit(1 if bad else 0)
