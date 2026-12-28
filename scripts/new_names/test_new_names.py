import os, sys, numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.join(H, "..", "restart_looks")]
import new_names as N, restart_looks as T

o = [np.array([0, 1, 2, 3, 4, 5, 6, 7])] * 7
A, B = N.shown(o, 2, 8, 0), N.shown(o, 2, 8, 4)
assert all(set(np.flatnonzero(x)) == {0, 1} for x in A)
assert [sorted(np.flatnonzero(x)) for x in B] == [[0, 1], [2, 3], [4, 5], [6, 7], [], [0, 1], [2, 3]]                 # shown on day 0: free again on day 5
f, e, w = np.array([1, 1, 5, 3]), np.array([4, 0, 5, 6]), np.array([2, 2, 0, 0])
assert N.caught(B, f, e, w) == 3 and N.caught(A, f, e, w) == 2                                                       # stock 2 on day 1 (window 1 to 4): yes; ended before it began: no; stock 0 on day 5: yes, and in 3 to 6: yes
import test_restart_looks as Q                                                                                       # its made-up market: the whole program, plain numbers equal to round 2's own way
r = N.counts(Q.rows, Q.scores, Q.res, 3); assert r["round_2_again"]["numbers_equal"] == 192
for line in ("day", "night"):
    for v in ("V4", "V1", "range1"):
        for k in ("fresh_rows", "all_rows"):
            for n in ("10", "20", "50", "100"):
                x, said = r[line][v][k], Q.res[line]["new_spikes_to_30_June_2025"]; e = said["events"]["under $60M"]; y = said["table"]["under $60M"][v][k][n]
                assert r[line]["events"] == e and x["plain"][n]["before_10"] == round(y["named_before_the_start"] * e) and x["plain"][n]["before_30"] == round(y["held"] * e), (line, v, k, n)
                assert x["pause"][n]["different_names_on_five_lists"] >= x["plain"][n]["different_names_on_five_lists"] - 1e-9 or x["pause"][n]["shown"] < x["plain"][n]["shown"]
print("ok")
