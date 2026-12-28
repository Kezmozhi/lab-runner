import os, sys, numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.join(H, "..", "restart_looks")]
import low_base as N, restart_looks as T
import test_restart_looks as Q

r = N.counts(Q.rows, Q.scores, Q.res)
for k in ("day", "night"):
    said = Q.res[k]["new_spikes_to_30_June_2025"]; e = said["events"]["under $60M"]; x = r[k]
    assert x["new_spikes"] == e and x["named_before_10_by_V4_first_20"] == round(said["table"]["under $60M"]["V4"]["fresh_rows"]["20"]["named_before_the_start"] * e) and sum(v[0] for v in x["by_market_value"].values()) == e, x
a = Q.F + 40; P = np.ones((3, Q.n, 5)); P[0, a, 1] = 0.75; P[1, a, 2:] = 1.5; P[1, a + 1:] = 1.5                                                    # one low price at 9:00 in a flat stock; a true spike; a stock that never moves
R = Q.make(P, np.full(3, 3e7)); cal = Q.cal; s = {k: d[["stock", "date"]].assign(own="above", base="dxt", fresh=True, range1=0.1, V1=0.5, V4=0.5) for k, d in R.items()}
R = {k: d.assign(sess=cal.get_indexer(d["date"])) for k, d in R.items()}; x, y = N.line_of(R["day"], s["day"], "day"), N.line_of(R["night"], s["night"], "night")
assert (x["new_spikes"], x["never_10_above"]) == (2, 1) and y["never_10_above"] == 0, (x, y)
print("ok")
