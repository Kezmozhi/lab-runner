"""Made-up prices only; everything is counted a second time from the prices themselves, in plain loops."""
import os, sys, numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, "..", "restart_looks"); sys.path[:0] = [H, R, os.path.join(H, "..", "fresh_hot")]
import restart_looks as T, failed_sparks as S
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
mcap = np.where(np.arange(K) % 5 == 0, 9e7, 3e7); rows = make(P, mcap); scores = score(rows); r = S.counts(rows, scores, None, None)

clock = [8 * 60, 9 * 60, 10 * 60, 15 * 60 + 55, 17 * 60]; at = lambda i, k: int((cal[i] - T.ZERO).total_seconds() // 60) + clock[k]; close = P[:, :, 3]
ses = {k: d.assign(sess=cal.get_indexer(pd.DatetimeIndex(d["date"]))) for k, d in rows.items()}; W = T.World(ses, cal); ev = [e for e in W.spikes(first, last).itertuples() if e.mcap < 6e7]
eve = [-1] + [int((d - T.ZERO).total_seconds() // 60) + 1240 for d in cal[:-1]]
def spark(s, i):                                                                                            # from the close of the session before on: that evening's print and this session's five
    return max(P[s, i - 1, 4], P[s, i].max()) / close[s, i - 1] >= 1.1 - 1e-9
known = {s: sorted(W.known[W.known // T.KEY == s] % T.KEY) for s in range(K)}; D = {}
for x in scores["night"].merge(rows["night"][["stock", "date", "mcap"]], on=["stock", "date"]).itertuples():
    w, s = cal.get_loc(x.date) + 1, int(x.stock[1:])
    if not (first <= w <= last and x.mcap < 6e7 and x.range1 == x.range1) or spark(s, w - 1):
        continue
    if any(t <= eve[w] and t >= int((cal[w - 10] - T.ZERO).total_seconds() // 60) for t in known[s]):
        continue
    hot = [w - i for i in range(w - 10, w) if spark(s, i)]; D[(s, w)] = (len(hot), min(hot) if hot else 0, x.range1)
assert r["stock_evenings"] == len(D) > 3000, (r["stock_evenings"], len(D))
hits = set()
for e in ev:
    w = max(i for i in range(n) if eve[i] < e.start)
    if first <= w <= last and eve[w] >= e.at and (e.s, w) in D:
        hits.add((e.s, w))
assert r["hits"] == len(hits) > 40
name = lambda k: "3 or more" if k >= 3 else str(k)
for k in ("0", "1", "2", "3 or more"):
    assert r["by_failed_sparks"][k] == {"stock_evenings": sum(name(v[0]) == k for v in D.values()), "hits": sum(name(D[h][0]) == k for h in hits)}, k
for k in range(2, 11):
    assert r["one_spark_by_distance"][str(k)] == {"stock_evenings": sum(v[:2] == (1, k) for v in D.values()), "hits": sum(D[h][:2] == (1, k) for h in hits)}, k
q = lambda f: sum(f(D[h]) for h in hits) / sum(f(v) for v in D.values()); assert abs(r["A_two_or_more_over_none"][0] - q(lambda v: v[0] >= 2) / q(lambda v: v[0] == 0)) < 1e-9 and abs(r["B_2_to_4_over_7_to_10"][0] - q(lambda v: v[0] == 1 and v[1] <= 4) / q(lambda v: v[0] == 1 and v[1] >= 7)) < 1e-9
shown = {w: {k[0] for k in sorted((k for k in D if k[1] == w), key=lambda k: (-D[k][0], D[k][1], -D[k][2], k[0]))[:20]} for w in range(first, last + 1)}; c = r["C_lists"]["20"]
assert c["places"] == sum(map(len, shown.values())) and c["before_10"] == sum(any(e.at <= eve[w] < e.start and e.s in shown[w] for w in shown) for e in ev) and c["before_30"] == sum(any(e.at <= eve[w] <= e.touch and e.s in shown[w] for w in shown) for e in ev)
assert abs(c["per_100_before_10"][0] - 100 * c["before_10"] / c["places"]) < 1e-9 and "S0" not in str(r)
assert [S.word(x, 1.5, 1.2) for x in ([1.6, 1.3, 2], [1.6, 1.1, 2], [1.2, 1, 1.4], None)] == ["yes", "open", "no", "open"]
T.reproduce = lambda *a: {}
try:
    S.counts(rows, scores, None, 8068); raise SystemExit("another number passed")
except T.NotReproducedError:
    pass
print("all good")
