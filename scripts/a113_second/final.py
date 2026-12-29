"""One result file from the finished steps."""
import json


def main(box):
    r = lambda n: json.load(open(box.get("a113_second_v1/%s.json" % n)))
    box.put("result.json", {"note": "Research only, not trading advice. Second program of amendment 113; months read before: it says that the numbers stand, not that they will hold.", "verdict": "SAME", **{n: r(n) for n in ("count", "inputs", "checks", "refit", "compare", "trace")}})
