"""python3 run.py <stage>. Public print: one word. A fault goes to the private folder, its class name to the public log."""
import importlib, os, sys, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from box import Box

if __name__ == "__main__":
    stage = sys.argv[1]; box = Box()
    try:
        importlib.import_module(stage).main(box); print("STORED")
    except BaseException as e:
        box.put("log_%s.txt" % stage, traceback.format_exc()); print(type(e).__name__); sys.exit(1)
