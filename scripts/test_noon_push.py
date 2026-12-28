"""The save step of lab_noon_card.yml, run as written against a bare repository on this machine: a push conflict, a second start, no new rows; and the guard's slots.
usage: python3 scripts/test_noon_push.py      (exit code 0 = all good; no network)"""
import datetime as dt, os, re, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import slot_guard as g
text = open(os.path.join(HERE, "..", ".github", "workflows", "lab_noon_card.yml")).read()
step = text[text.index("- name: Save the rows"):]; run = re.search(r"        run: \|\n((?:          .*\n)+)", step).group(1)
script = "\n".join(l[10:] for l in run.splitlines()).replace("sleep $((10 * i))", "sleep 0")
bad = []


def chk(name, got, want):
    if got != want:
        bad.append(name)
    print("%s %s%s" % ("ok  " if got == want else "FAIL", name, "" if got == want else ": got %r, want %r" % (got, want)))


T = tempfile.mkdtemp(); env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@example.com", GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@example.com", GIT_CONFIG_GLOBAL="/dev/null", GITHUB_OUTPUT=T + "/output")
sh = lambda c, d=T: subprocess.run(["bash", "-e", "-c", c], cwd=d, env=env, capture_output=True, text=True)
F = "data/live/noon_card/noon_card.csv"
write = lambda d, t, f=F: (os.makedirs(os.path.dirname(os.path.join(T, d, f)), exist_ok=True), open(os.path.join(T, d, f), "a").write(t))
sh("git init -q --bare o.git && git clone -q o.git a && cd a && git checkout -q -b checkpoint1 && mkdir -p data/live && echo x > data/live/x && git add . && git commit -q -m x && git push -q origin checkpoint1 && cd .. && git -C o.git symbolic-ref HEAD refs/heads/checkpoint1 && git clone -q --depth 1 file://$PWD/o.git b && git clone -q o.git c")
write("b", "head\nday1\n"); write("a", "other\n", "data/live/other.csv")
sh("git add . && git commit -q -m other && git push -q origin checkpoint1", os.path.join(T, "a"))
r = sh(script, os.path.join(T, "b"))
show = lambda f: sh("git show checkpoint1:" + f, os.path.join(T, "o.git")).stdout
chk("push conflict with another job: both saved", (r.returncode, show(F), show("data/live/other.csv")), (0, "head\nday1\n", "other\n"))
r = sh(script, os.path.join(T, "b"))
chk("second start without rows: no commit", (r.returncode, r.stdout.strip(), sh("git rev-list --count checkpoint1", os.path.join(T, "o.git")).stdout.strip()), (0, "no new rows", "3"))
write("c", "head\nwrong\n"); r = sh(script, os.path.join(T, "c"))
chk("the same file changed elsewhere: red with a reason, the saved rows stay", (r.returncode, "could not push" in r.stdout, show(F)), (1, True, "head\nday1\n"))
at = lambda *a: dt.datetime(*a, tzinfo=dt.timezone.utc); W = "runner:lab_noon_card.yml"; mine = [s for s in g.SLOTS if s[0] == W]
due = lambda t, runs=(): g.missed(t, mine, {W: list(runs)})
chk("winter: started at 09:23 although the 08:23 start ran", due(at(2026, 12, 28, 9, 23), [at(2026, 12, 28, 8, 23)]), [W])
chk("summer: started at 08:23", due(at(2027, 7, 6, 8, 23)), [W])
chk("a morning is tried once more at 10:23, then no more", (due(at(2026, 12, 28, 10, 23), [at(2026, 12, 28, 9, 23)]), due(at(2026, 12, 28, 10, 38), [at(2026, 12, 28, 10, 23)])), ([W], []))
chk("not on Saturday", due(at(2027, 1, 2, 9, 23)), [])
chk("both hours are on GitHub's timer too", re.findall(r'cron: "(.*?)"', text), ["20 8 * * 1-5", "20 9 * * 1-5"])
print("%d failed" % len(bad)); sys.exit(1 if bad else 0)
