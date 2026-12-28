"""The two shell steps of lab_restart_list.yml, run as written on this machine: what reaches the public log, a push conflict, a second start, no new rows; and the guard's slots.
usage: python3 scripts/test_restart_push.py      (exit code 0 = all good; no network)"""
import datetime as dt, os, re, subprocess, sys, tempfile
from zoneinfo import ZoneInfo
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import slot_guard as g
text = open(os.path.join(HERE, "..", ".github", "workflows", "lab_restart_list.yml")).read()


def step(name):
    s = text[text.index("- name: " + name):]
    return "\n".join(l[10:] for l in re.search(r"        run: \|\n((?:          .*\n)+)", s).group(1).splitlines()).replace("sleep $((10 * i))", "sleep 0")


bad = []


def chk(name, got, want):
    if got != want:
        bad.append(name)
    print("%s %s%s" % ("ok  " if got == want else "FAIL", name, "" if got == want else ": got %r, want %r" % (got, want)))


T = tempfile.mkdtemp(); env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@example.com", GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@example.com", GIT_CONFIG_GLOBAL="/dev/null", RUNNER_TEMP=T, GITHUB_STEP_SUMMARY=T + "/sum", GITHUB_OUTPUT=T + "/o")
sh = lambda c, d=T, **k: subprocess.run(["bash", "-e", "-c", c], cwd=d, env=dict(env, **k), capture_output=True, text=True)
# ---- the public log: a program that says too much
os.makedirs(T + "/live-code/code/live"); os.makedirs(T + "/bin"); os.symlink(sys.executable, T + "/bin/python")
prog = lambda s: open(T + "/live-code/code/live/restart_list.py", "w").write("import sys\n" + s)
P = T + "/bin:" + os.environ["PATH"]
prog("print('Alpaca not reached ABCD 1.23'); print('RESTART listed; 3 of 5'); sys.stderr.write('ABCD 2026-12-29')")
r = sh(step("Names"), PATH=P); chk("only the program's own line is public", (r.returncode, r.stdout, r.stderr, open(T + "/o").read()), (0, "RESTART listed; 3 of 5\n", "", "rc=0\n"))
prog("raise ValueError('ABCD 1.23')"); r = sh(step("Names"), PATH=P); red = sh(step("Red when"))
chk("a program that breaks: its text is not public, the job turns red after the saving", (r.stdout, r.stderr, open(T + "/o").read()[-5:], red.returncode, red.stdout), ("no line from the program\n", "", "rc=1\n", 1, "::error::the program ended without a line\n"))
chk("both logs of the program are closed", ("2>/dev/null" in step("Names"), "set -x" in text), (True, False))
# ---- the save step
script, D = step("Save the names"), "data/live/restart_list/"
write = lambda d, f, t: (os.makedirs(os.path.dirname(os.path.join(T, d, f)), exist_ok=True), open(os.path.join(T, d, f), "a").write(t))
show = lambda f: sh("git show checkpoint1:" + f, os.path.join(T, "o.git")).stdout; count = lambda: sh("git rev-list --count checkpoint1", os.path.join(T, "o.git")).stdout.strip()
sh("git init -q --bare o.git && git clone -q o.git a && cd a && git checkout -q -b checkpoint1 && mkdir -p data/live && echo x > data/live/x && git add . && git commit -q -m x && git push -q origin checkpoint1 && cd .. && git -C o.git symbolic-ref HEAD refs/heads/checkpoint1 && git clone -q --depth 1 file://$PWD/o.git b && git clone -q o.git c")
write("a", "data/live/other.csv", "other\n"); sh("git add . && git commit -q -m other && git push -q origin checkpoint1", T + "/a")
write("b", D + "e_u60.csv", "names\n"); write("b", D + "index.csv", "head\nday1\n"); r = sh(script, T + "/b")
chk("push conflict with another job: both saved", (r.returncode, show(D + "index.csv"), show(D + "e_u60.csv"), show("data/live/other.csv")), (0, "head\nday1\n", "names\n", "other\n"))
r = sh(script, T + "/b"); chk("second start without rows: no commit", (r.returncode, r.stdout.strip(), count()), (0, "no new rows", "3"))
write("c", D + "e_u60.csv", "other names\n"); write("c", D + "index.csv", "head\nother\n"); r = sh(script, T + "/c")
chk("the same evening written elsewhere: red with a reason, the saved names stay", (r.returncode, "could not push" in r.stdout, show(D + "e_u60.csv"), show(D + "index.csv")), (1, True, "names\n", "head\nday1\n"))
chk("the commit starts no job", "[skip ci]" in script, True)
# ---- the clock
at = lambda *a: dt.datetime(*a, tzinfo=dt.timezone.utc); W = "runner:lab_restart_list.yml"; mine = [s for s in g.SLOTS if s[0] == W]
due = lambda t, runs=(): g.missed(t, mine, {W: list(runs)})
chk("Tuesday's evening: started at 02:38 on Wednesday, once, and tried again at 05:53 and 07:08", (due(at(2026, 12, 30, 2, 23)), due(at(2026, 12, 30, 2, 38)), due(at(2026, 12, 30, 2, 53), [at(2026, 12, 30, 2, 38)]), due(at(2026, 12, 30, 5, 53), [at(2026, 12, 30, 2, 38)]), due(at(2026, 12, 30, 7, 8), [at(2026, 12, 30, 5, 53)])), ([], [W], [], [W], [W]))
chk("Monday: only the last try, for Friday's list; nothing on Sunday", (due(at(2027, 1, 4, 5, 53)), due(at(2027, 1, 4, 7, 8)), due(at(2027, 1, 3, 7, 8))), ([], [W], []))
ny = [(s[1], at(*d, *map(int, s[1].split(":"))).astimezone(ZoneInfo("America/New_York"))) for s in mine for d in ((2027, 1, 13), (2027, 7, 14))]
chk("every start lies after 21:00 and before 3:30 New York, winter and summer", [h for h, t in ny if not (t.hour >= 21 or (t.hour, t.minute) < (3, 30))], [])
chk("the hours are on GitHub's timer too", re.findall(r'cron: "(.*?)"', text), ["35 2 * * 2-6", "50 5 * * 2-6", "5 7 * * 1-6"])
print("%d failed" % len(bad)); sys.exit(1 if bad else 0)
