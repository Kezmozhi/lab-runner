"""Runs every test file of the lab's code the way that file is meant to be run, and says which ones fail. Research only, not trading advice.
The log is public: file names, words and counts. What a test prints is thrown away here: it could hold a ticker or a value. To see it, run the file in the private checkout.
How a file is run: a .sh with bash; a .py with test functions and no __main__ part with pytest; every other .py directly, because it sets up its own data. If its own usage line names it without
a folder, it runs in its folder, else from the top; with -I where the usage line says so. The exit code alone decides; over the time limit counts as failed.
Each test gets a bare environment (no secret; the network as it is) and the checkout is put back after it, so that no test sees another one's files.
Red (exit 1): a file fails that is not on the list of known ones, or there are no test files. A known failure never turns it red; a known one that passes is named, to be taken off the list.
usage: python3 lab_tests.py --lab DIR (a git checkout made for this; local changes in it are thrown away) --known FILE [--before FILE] [--save FILE] [--only TEXT]"""
import argparse, json, os, re, shutil, subprocess, sys, tempfile, time

NAME = re.compile(r"(^|/)(test_[^/]*|[^/]*_test)\.(py|sh)$")
LIMIT = 600


def files(lab):
    out = subprocess.run(["git", "-C", lab, "ls-files"], capture_output=True, text=True, check=True).stdout.split("\n")
    return sorted(f for f in out if NAME.search(f) and re.fullmatch(r"[\w./-]+", f))


def how(path, text, python=sys.executable):
    """(command, folder from the top) for one file"""
    name = path.rsplit("/", 1)[-1]
    if path.endswith(".sh"):
        return ["bash", path], "."
    if re.search(r"^(def|class) [Tt]est", text, re.M) and "__name__" not in text:
        return [python, "-m", "pytest", "-q", "-p", "no:cacheprovider", path], "."
    u = re.search(r"python3? ((?:-\w+ )*)([\w./-]*)" + re.escape(name), text)
    flag = ["-I"] if u and "-I" in u.group(1).split() else []
    if u and not u.group(2):
        return [python] + flag + [name], path[:-len(name)] or "."
    return [python] + flag + [path], "."


def run(lab, path, limit=LIMIT):
    with open(os.path.join(lab, path), encoding="utf-8", errors="replace") as fh:
        cmd, folder = how(path, fh.read())
    home = tempfile.mkdtemp()
    env = {"PATH": os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", ""), "HOME": home, "TMPDIR": home, "LANG": "C.UTF-8", "PYTHONDONTWRITEBYTECODE": "1"}
    env.update({k: os.environ[k] for k in ("HTTPS_PROXY", "https_proxy", "NO_PROXY", "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "NODE_EXTRA_CA_CERTS") if k in os.environ})       # the way out, not a secret
    p = subprocess.Popen(cmd, cwd=os.path.join(lab, folder), env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    try:
        code = p.wait(timeout=limit)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, 9)
        p.wait()
        code = 124
    shutil.rmtree(home, ignore_errors=True)
    for c in (["checkout", "-q", "--", "."], ["clean", "-fdxq"]):
        subprocess.run(["git", "-C", lab] + c, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return code


def known_of(path):
    with open(path) as fh:
        return {x.split("#")[0].strip() for x in fh} - {""}


def judge(result, known, before=None):
    """(lines, exit code). result, before: {file: exit code}"""
    lines, red = [], not result
    for f in sorted(result):
        if result[f] and f in known:
            lines.append("known          %s" % f)
        elif result[f]:
            red = True
            lines.append("%s %s" % ("still failing " if (before or {}).get(f) else "NEW FAILURE   ", f))
        elif f in known:
            lines.append("passes again   %s (take it off the list)" % f)
    lines += ["not found      %s (take it off the list)" % f for f in sorted(known - set(result))]
    bad = {f for f in result if result[f]}
    same = "no earlier run" if before is None else "same as yesterday" if bad == {f for f in before if before[f]} else "not the same as yesterday"
    lines.append("test files %d, passed %d, failed %d (known %d, not known %d): %s" % (len(result), len(result) - len(bad), len(bad), len(bad & known), len(bad - known), same))
    return lines, int(red)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--lab", required=True); ap.add_argument("--known", required=True)
    ap.add_argument("--before", default=""); ap.add_argument("--save", default=""); ap.add_argument("--only", default="")
    a = ap.parse_args(argv)
    before = None
    if a.before and os.path.exists(a.before):
        with open(a.before) as fh:
            before = json.load(fh)
    known, result = known_of(a.known), {}
    for f in files(a.lab):
        if a.only in f:
            t = time.time()
            result[f] = run(a.lab, f)
            print("%s %s %ds" % ("passed" if result[f] == 0 else "failed", f, time.time() - t), flush=True)
    lines, code = judge(result, {f for f in known if a.only in f}, before)
    print("\n".join(lines), flush=True)
    if a.save:
        with open(a.save, "w") as fh:
            json.dump(result, fh, indent=0, sort_keys=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
