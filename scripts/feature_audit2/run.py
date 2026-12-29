"""python3 run.py <step>. Public print: words and counts only. A fault's text goes to the private folder."""
import importlib, os, re, sys, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from box import Box


def say(what, n):
    """only plain words, feature names and whole numbers reach the public log"""
    if re.fullmatch(r"[a-z][A-Za-z0-9_ ]{0,160}", what) and all(isinstance(x, int) for x in (n if isinstance(n, (list, tuple)) else [n])):
        print("COUNT", what, n if not isinstance(n, (list, tuple)) else " ".join(map(str, n)), flush=True)


if __name__ == "__main__":
    step = sys.argv[1]
    if not re.fullmatch(r"[a-z0-9_]{1,30}", step):
        sys.exit("BAD_INPUT")
    box = Box()
    try:
        importlib.import_module(step).main(box, say); print("STORED")
    except BaseException as e:
        t = traceback.extract_tb(e.__traceback__)[-1]; mine = [x for x in traceback.extract_tb(e.__traceback__) if "feature_audit2" in x.filename]
        print("FAULT", type(e).__name__, os.path.basename(mine[-1].filename) if mine else "", mine[-1].lineno if mine else 0); sys.exit(1)
