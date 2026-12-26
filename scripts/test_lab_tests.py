"""Tests of lab_tests.py on a made-up checkout. No network. usage: python3 scripts/test_lab_tests.py"""
import json, os, subprocess, sys, tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lab_tests as L

FILES = {"a/test_direct.py": '"""usage: python3 -I a/test_direct.py"""\nimport os, sys\nassert sys.flags.isolated and "MY_SECRET" not in os.environ\nopen("left_behind", "w").write("x")\nopen("kept.txt", "w").write("changed")\n',
         "a/test_folder.py": '"""usage: python3 test_folder.py"""\nimport os\nassert os.path.exists("test_folder.py") and not os.path.exists("../left_behind") and open("../kept.txt").read() == "as it was"\n',
         "a/test_funcs.py": "def test_x(tmp_path):\n    assert tmp_path.exists()\n", "a/test_old.py": 'print("TICKER 12.5")\nraise SystemExit(1)\n', "a/test_bad.py": 'raise ValueError("TICKER")\n',
         "a/test_shell.sh": "test -f kept.txt\n", "a/helper.py": "raise SystemExit(1)\n", "kept.txt": "as it was"}


def world():
    d = tempfile.mkdtemp()
    for f, t in FILES.items():
        os.makedirs(os.path.dirname(os.path.join(d, f)), exist_ok=True)
        with open(os.path.join(d, f), "w") as fh:
            fh.write(t)
    for c in (["init", "-q"], ["add", "."], ["-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", "x"]):
        subprocess.run(["git", "-C", d] + c, check=True)
    return d


def job(d, known, *more):
    k = os.path.join(tempfile.mkdtemp(), "known")
    with open(k, "w") as fh:
        fh.write("# old\n" + "\n".join(known) + "\n")
    p = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "lab_tests.py"), "--lab", d, "--known", k] + list(more), capture_output=True, text=True, env=dict(os.environ, MY_SECRET="s"))
    return p.returncode, p.stdout + p.stderr


d = world()
s = os.path.join(tempfile.mkdtemp(), "r.json")
code, out = job(d, ["a/test_old.py"], "--save", s)
assert code == 1 and "NEW FAILURE    a/test_bad.py" in out and "known          a/test_old.py" in out and "test files 6, passed 4, failed 2 (known 1, not known 1): no earlier run" in out, out
assert "TICKER" not in out and "Traceback" not in out and "helper" not in out
code, out = job(d, ["a/test_old.py"], "--before", s)
assert code == 1 and "still failing  a/test_bad.py" in out and "same as yesterday" in out and "NEW" not in out                       # not on the list: red until it is repaired or listed
code, out = job(d, ["a/test_old.py", "a/test_bad.py", "a/test_funcs.py", "a/test_gone.py"], "--before", s)
assert code == 0 and "passes again   a/test_funcs.py" in out and "not found      a/test_gone.py" in out                              # known failures alone are green
assert L.judge({}, set())[1] == 1                                                                                                  # no test file at all is no success
assert "not the same as yesterday" in L.judge({"x": 0}, set(), {"x": 1})[0][-1]
with open(os.path.join(d, "a/test_slow.py"), "w") as fh:
    fh.write("import time\ntime.sleep(60)\n")
subprocess.run(["git", "-C", d, "add", "."], check=True)
assert L.run(d, "a/test_slow.py", limit=1) == 124
print("lab_tests: all checks passed")
