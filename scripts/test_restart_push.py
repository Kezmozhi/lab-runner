"""The shell steps of lab_restart_list.yml and lab_week_score.yml, run as written on this machine: what reaches the public log, a push conflict, a second start, no new rows; which files the
checkouts bring; and the guard's slots.      usage: python3 scripts/test_restart_push.py      (exit code 0 = all good; no network)"""
import datetime as dt, os, re, subprocess, sys, tempfile
from zoneinfo import ZoneInfo
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import slot_guard as g
bad = []


def chk(name, got, want):
    if got != want:
        bad.append(name)
    print("%s %s%s" % ("ok  " if got == want else "FAIL", name, "" if got == want else ": got %r, want %r" % (got, want)))


def steps(workflow):
    """(the workflow's text, a function that gives a step's shell script)"""
    text = open(os.path.join(HERE, "..", ".github", "workflows", workflow)).read()

    def step(name):
        s = text[text.index("- name: " + name):]
        return "\n".join(x[10:] for x in re.search(r"        run: \|\n((?:          .*\n)+)", s).group(1).splitlines()).replace("sleep $((10 * i))", "sleep 0")
    return text, step


JOBS = (("lab_restart_list.yml", "restart_list", "RESTART", "Names (one", "Save the names"), ("lab_week_score.yml", "week_score", "WEEK", "Count (one", "Save the row"))
for workflow, name, word, count_step, save_step in JOBS:
    text, step = steps(workflow); T = tempfile.mkdtemp(); say = lambda x: "%s: %s" % (name, x)
    env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@example.com", GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@example.com", GIT_CONFIG_GLOBAL="/dev/null", RUNNER_TEMP=T, GITHUB_STEP_SUMMARY=T + "/sum", GITHUB_OUTPUT=T + "/o")
    sh = lambda c, d=T, **k: subprocess.run(["bash", "-e", "-c", c], cwd=d, env=dict(env, **k), capture_output=True, text=True)
    # ---- the public log: a program that says too much
    os.makedirs(T + "/live-code/code/live"); os.makedirs(T + "/bin"); os.symlink(sys.executable, T + "/bin/python"); P = T + "/bin:" + os.environ["PATH"]
    prog = lambda s: open(T + "/live-code/code/live/%s.py" % name, "w").write("import sys\n" + s)
    prog("print('Alpaca not reached ABCD 1.23'); print('%s done; rows 3'); sys.stderr.write('ABCD 2026-12-29')" % word); r = sh(step(count_step), PATH=P)
    chk(say("only the program's own line is public"), (r.returncode, r.stdout, r.stderr, open(T + "/o").read()), (0, word + " done; rows 3\n", "", "rc=0\n"))
    prog("raise ValueError('ABCD 1.23')"); r = sh(step(count_step), PATH=P); red = sh(step("Red when"))
    chk(say("a program that breaks: its text is not public, the job turns red after the saving"), (r.stdout, r.stderr, open(T + "/o").read()[-5:], red.returncode, red.stdout), ("no line from the program\n", "", "rc=1\n", 1, "::error::the program ended without a line\n"))
    chk(say("the program's error log is closed"), ("2>/dev/null" in step(count_step), "set -x" in text), (True, False))
    # ---- the save step
    script, D = step(save_step), "data/live/%s/" % name
    write = lambda d, f, t: (os.makedirs(os.path.dirname(os.path.join(T, d, f)), exist_ok=True), open(os.path.join(T, d, f), "a").write(t))
    show = lambda f: sh("git show checkpoint1:" + f, os.path.join(T, "o.git")).stdout; commits = lambda: sh("git rev-list --count checkpoint1", os.path.join(T, "o.git")).stdout.strip()
    sh("git init -q --bare o.git && git clone -q o.git a && cd a && git checkout -q -b checkpoint1 && mkdir -p data/live/night data/ops && echo x > data/live/sent_log.csv && echo x > data/live/night/n && echo x > data/ops/big && git add . && git commit -q -m x && git push -q origin checkpoint1 && cd .. && git -C o.git symbolic-ref HEAD refs/heads/checkpoint1 && git clone -q --depth 1 file://$PWD/o.git b && git clone -q o.git c")
    write("a", "data/live/other.csv", "other\n"); sh("git add . && git commit -q -m other && git push -q origin checkpoint1", T + "/a")
    write("b", D + "one.csv", "head\nrow1\n"); r = sh(script, T + "/b")
    chk(say("push conflict with another job: both saved"), (r.returncode, show(D + "one.csv"), show("data/live/other.csv")), (0, "head\nrow1\n", "other\n"))
    r = sh(script, T + "/b"); chk(say("second start without rows: no commit"), (r.returncode, r.stdout.strip(), commits()), (0, "no new rows", "3"))
    write("c", D + "one.csv", "head\nother\n"); r = sh(script, T + "/c")
    chk(say("the same row written elsewhere: red with a reason, the saved row stays"), (r.returncode, "could not push" in r.stdout, show(D + "one.csv")), (1, True, "head\nrow1\n"))
    chk(say("the commit starts no job"), "[skip ci]" in script, True)
    # ---- the records checkout, by git's own folder rule: the sent log comes along, other folders do not
    dirs = re.search(r'path: records, sparse-checkout: "(.*?)"', text).group(1).replace("\\n", " ")
    r = sh("git clone -q --sparse o.git d && cd d && git sparse-checkout set --cone %s && ls data/live data" % dirs); chk(say("the records checkout holds the night files and the sent log"), ("night" in r.stdout, "sent_log.csv" in r.stdout, "ops" in r.stdout), (True, True, False))
    code = re.search(r'path: live-code.*?sparse-checkout: "(.*?)"', text).group(1).split("\\n"); chk(say("the code checkout holds the rule texts that the program reads"), {"docs/restart_list", "docs/" + name} <= set(code), True)

# ---- the clock
at = lambda *a: dt.datetime(*a, tzinfo=dt.timezone.utc)


def clock(workflow):
    W = "runner:" + workflow; mine = [s for s in g.SLOTS if s[0] == W]
    return mine, lambda t, runs=(): bool(g.missed(t, mine, {W: list(runs)}))


mine, due = clock("lab_restart_list.yml")
chk("Tuesday's evening: started at 02:38 on Wednesday, once, and tried again at 05:53 and 07:08", (due(at(2026, 12, 30, 2, 23)), due(at(2026, 12, 30, 2, 38)), due(at(2026, 12, 30, 2, 53), [at(2026, 12, 30, 2, 38)]), due(at(2026, 12, 30, 5, 53), [at(2026, 12, 30, 2, 38)]), due(at(2026, 12, 30, 7, 8), [at(2026, 12, 30, 5, 53)])), (False, True, False, True, True))
chk("Monday: only the last try, for Friday's list; nothing on Sunday", (due(at(2027, 1, 4, 5, 53)), due(at(2027, 1, 4, 7, 8)), due(at(2027, 1, 3, 7, 8))), (False, True, False))
ny = [(s[1], at(*d, *map(int, s[1].split(":"))).astimezone(ZoneInfo("America/New_York"))) for s in mine for d in ((2027, 1, 13), (2027, 7, 14))]
chk("every start lies after 21:00 and before 3:30 New York, winter and summer", [h for h, t in ny if not (t.hour >= 21 or (t.hour, t.minute) < (3, 30))], [])
mine, due = clock("lab_week_score.yml")
chk("the weekly score: Sunday 11:23, once, tried again at 13:08 and 14:08, before the message of 15:00; on no other day", (due(at(2027, 1, 3, 11, 8)), due(at(2027, 1, 3, 11, 23)), due(at(2027, 1, 3, 11, 38), [at(2027, 1, 3, 11, 23)]), due(at(2027, 1, 3, 13, 8), [at(2027, 1, 3, 11, 23)]), due(at(2027, 1, 3, 14, 8), [at(2027, 1, 3, 13, 8)]), [d for d in range(4, 10) if due(at(2027, 1, d, 11, 23))]), (False, True, False, True, True, []))
chk("the hours are on GitHub's timer too", [re.findall(r'cron: "(.*?)"', steps(w)[0]) for w in ("lab_restart_list.yml", "lab_week_score.yml")], [["35 2 * * 2-6", "50 5 * * 2-6", "5 7 * * 1-6"], ["20 11 * * 0", "5 13 * * 0", "5 14 * * 0"]])
print("%d failed" % len(bad)); sys.exit(1 if bad else 0)
