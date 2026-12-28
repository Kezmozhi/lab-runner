"""Made-up prices only; everything is counted a second time from the prices themselves, in plain loops."""
import os, sys, numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, "..", "restart_looks"); sys.path[:0] = [H, R, os.path.join(H, "..", "fresh_hot"), os.path.join(H, "..", "failed_sparks")]
import restart_looks as T, quiet_evenings as Q
f = os.path.join(R, "test_restart_looks.py"); src = open(f).read(); box = {"__file__": f, "__name__": "helpers"}; exec(src[:src.index("def slow(")], box); make, score, cal = box["make"], box["score"], box["cal"]
n = len(cal); first, last = cal.get_loc(T.FIRST), cal.get_loc(T.LAST); K = 80; g = np.random.default_rng(11); P = np.ones((K, n, 5))
for s in range(K):
    p, i, wild = 1.0, 0, 0.02 + 0.12 * (s % 3)
    while i < n:
        u = g.random()
        if u < wild:
            P[s, i] = p; P[s, i, g.integers(0, 4)] = p * g.uniform(1.11, 1.22); i += 1                      # a spark that fades the same day
        elif u < wild + 0.03:
            k = g.integers(1, 3); P[s, i, g.integers(0, 5):] = p * g.uniform(1.35, 1.8); P[s, i + 1:i + k] = p * 1.2; i += k
        else:
            P[s, i] = p * g.uniform(0.98, 1.03, 5); i += 1
mcap = np.where(np.arange(K) % 5 == 0, 9e7, 3e7); rows = make(P, mcap); scores = score(rows); r = Q.counts(rows, scores, None, False)

clock = [8 * 60, 9 * 60, 10 * 60, 15 * 60 + 55, 17 * 60]; at = lambda i, k: int((cal[i] - T.ZERO).total_seconds() // 60) + clock[k]; close = P[:, :, 3]
ses = {k: d.assign(sess=cal.get_indexer(pd.DatetimeIndex(d["date"]))) for k, d in rows.items()}; W = T.World(ses, cal); ev = [e for e in W.spikes(first, last).itertuples() if e.mcap < 6e7]
eve = [-1] + [int((d - T.ZERO).total_seconds() // 60) + 1240 for d in cal[:-1]]
def spark(s, i):                                                                                            # from the close of the session before on: that evening's print and this session's five
    return max(P[s, i - 1, 4], P[s, i].max()) / close[s, i - 1] >= 1.1 - 1e-9
known = {s: sorted(W.known[W.known // T.KEY == s] % T.KEY) for s in range(K)}; day = lambda i: int((cal[i] - T.ZERO).total_seconds() // 60); A, B = {}, {}
for x in scores["night"].merge(rows["night"][["stock", "date", "mcap"]], on=["stock", "date"]).itertuples():
    w, s = cal.get_loc(x.date) + 1, int(x.stock[1:])
    if not (first <= w <= last and x.mcap < 6e7 and x.range1 == x.range1) or spark(s, w - 1) or P[s, w - 1, 4] >= 1.1 * close[s, w - 1] - 1e-9:                      # the session or its evening is not quiet
        continue
    hit = [any(P[s, i].max() >= 1.3 * close[s, w - 1] - 1e-9 for i in range(w, min(w + k, n))) for k in (1, 5)]
    old = [t for t in known[s] if t <= eve[w]]; p = max((i for i in range(n) if old and day(i) <= old[-1]), default=None); hot = [w - i for i in range(w - 10, w) if spark(s, i)]
    if p is None or w - p > 10:
        A[(s, w)] = (len(hot), min(hot) if hot else 0, x.range1, *hit)
    elif any(not spark(s, i) for i in range(p + 1, w)):
        B[(s, w)] = (w - p, x.range1, *hit)
R = lambda V: {"places": len(V), "next_session": sum(v[-2] for v in V), "within_5": sum(v[-1] for v in V)}
a, b = list(A.values()), list(B.values()); assert r["quiet_evenings"] == {"without_a_touch": R(a), "restarts": R(b)} and len(a) > 3000 and len(b) > 400 and R(b)["within_5"] > 50, (r["quiet_evenings"], R(a), R(b))
assert r["by_failed_sparks"] == {k: R([v for v in a if f(v[0])]) for k, f in (("0", lambda m: m == 0), ("1", lambda m: m == 1), ("2", lambda m: m == 2), ("3 or more", lambda m: m >= 3))}
assert r["one_spark_by_distance"] == {str(k): R([v for v in a if v[:2] == (1, k)]) for k in range(2, 11)} and r["restarts_by_distance"] == {str(k): R([v for v in b if v[0] == k]) for k in range(2, 11)}
def top(D, key): return [D[k] for w in range(first, last + 1) for k in sorted((k for k in D if k[1] == w), key=lambda k: (*key(D[k]), k[0]))[:20]]
l = r["lists_of_20"]; assert l["most failed sparks"] == R(top(A, lambda v: (-v[0], v[1], -v[2]))) and l["freshest re-starts"] == R(top(B, lambda v: (v[0], -v[1]))) and l["widest re-starts"] == R(top(B, lambda v: (-v[1],)))
q = lambda V: R(V)["within_5"] / len(V); one = [v for v in a if v[0] == 1]
assert abs(r["B2"]["within_5"][0] - q([v for v in one if v[1] <= 4]) / q([v for v in one if v[1] >= 7])) < 1e-9 and abs(r["R2"]["within_5"][0] - q([v for v in b if v[0] <= 4]) / q([v for v in b if v[0] >= 7])) < 1e-9 and "S0" not in str(r)
print("all good")
