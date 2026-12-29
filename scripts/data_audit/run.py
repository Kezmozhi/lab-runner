"""Data audit of 29 December 2026: one step a run. Inputs only: prices, counts, filings, lists of dates. No outcome is read. The public log prints words and counts."""
import importlib, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from box import Box

if __name__ == "__main__":
    step = sys.argv[1]; mod, _, arg = step.partition(":")
    try:
        importlib.import_module(mod).main(Box(), *([arg] if arg else []))
        print("COUNT done", 1)
    except Exception as e:
        import traceback
        tb = traceback.extract_tb(e.__traceback__)
        print("FAULT", type(e).__name__, "at", " > ".join(f"{os.path.basename(t.filename)}:{t.lineno}" for t in tb[-4:])); sys.exit(1)
