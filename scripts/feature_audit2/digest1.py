"""A short reading of card1.json for the private folder: per feature the differences by kind and a few examples with what surrounds them."""
import json


def main(box, say):
    j = json.load(open(box.get("feature_audit2_v1/card1.json"))); I = {(a[0], a[1]): a[4] for a in j["info"]}; out = {}
    for f, d in j["table"].items():
        z = [sum(x[i] for x in d.values()) for i in range(5)]
        if z[4] == 0:
            continue
        r = {"n": z, "differ_by_kind": {k: "%d/%d" % (x[4], x[0]) for k, x in d.items() if x[4]}}; e = [x for x in j["examples"][f] if x[3] == x[3] and x[4] == x[4] and x[3] is not None and x[4] is not None]
        r["ex"] = [[x[2], x[1][2:], round(x[3], 4), round(x[4], 4)] + ["%s=%s" % (k, (round(v, 2) if isinstance(v, float) else v)) for k, v in I.get((x[0], x[1]), {}).items() if k in ("split_back", "gap", "bars", "si_scale", "si_flag", "sh_scale") and v == v and not (k == "split_back" and v == 9999)] for x in e[:5]]
        out[f] = r
    box.put("digest1.json", out)
