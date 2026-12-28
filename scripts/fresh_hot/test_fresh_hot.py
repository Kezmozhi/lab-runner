"""Made-up data only. Everything is counted a second time in plain loops from the stored rows' own words."""
import os, sys, numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.join(H, "..", "restart_looks")]
import restart_looks as T, fresh_hot as F
src = open(os.path.join(H, "..", "restart_looks", "test_restart_looks.py")).read(); box = {"__file__": os.path.join(H, "..", "restart_looks", "test_restart_looks.py"), "__name__": "helpers"}
exec(src[:src.index("def slow(")], box); make, score, cal = box["make"], box["score"], box["cal"]
n = len(cal); first, last = cal.get_loc(T.FIRST), cal.get_loc(T.LAST)

# a random world: jumps that hold a few sessions and fall back
S = 90; g = np.random.default_rng(5); P = np.ones((S, n, 5))
for s in range(S):
    p, i = 1.0, 0
    while i < n:
        if g.random() < 0.06:
            k = g.integers(1, 4); P[s, i, g.integers(0, 5):] = p * g.uniform(1.12, 1.9); P[s, i + 1:i + k] = p * g.uniform(1.0, 1.6); i += k
        else:
            P[s, i] = p * g.uniform(0.98, 1.03, 5); i += 1
mcap = np.where(np.arange(S) % 5 == 0, 9e7, 3e7); rows = make(P, mcap); scores = score(rows)
r = F.counts(rows, scores, None, None)

ses = {k: d.assign(sess=cal.get_indexer(pd.DatetimeIndex(d["date"]))) for k, d in rows.items()}; W = T.World(ses, cal); L = T.Lists(W, first, last)
def spikes(a):
    e = W.spikes(a, last); return [x for x in e.itertuples() if x.mcap < 6e7]
eve = [-1] + [int((d - T.ZERO).total_seconds() // 60) + 1240 for d in cal[:-1]]
sc = scores["night"].merge(rows["night"][["stock", "date", "mcap"]], on=["stock", "date"]); C = {}
for x in sc.itertuples():
    w = cal.get_loc(x.date) + 1
    if not (first <= w <= last and x.mcap < 6e7 and x.range1 == x.range1):
        continue
    s = int(x.stock[1:]); touches = [t for t in W.known[W.known // T.KEY == s] % T.KEY if t <= eve[w]]
    if touches:
        d = max(i for i in range(n) if int((cal[i] - T.ZERO).total_seconds() // 60) <= touches[-1]); quiet = sum(W.Q_past[s, i + 1] - W.Q_past[s, i] for i in range(d + 1, w))
        if quiet > 0 and w - d <= 10:
            C[(s, w)] = (w - d, x.range1)
ev = spikes(first); hits = set()
for e in ev:
    w = max(i for i in range(n) if eve[i] < e.start)
    if first <= w <= last and eve[w] >= e.at and (e.s, w) in C:
        hits.add((e.s, w))
q = r["question_1"]; assert q["candidate_evenings"] == len(C) > 1500 and q["hits"] == len(hits) > 60
for d in range(1, 11):
    assert q["by_distance"][str(d)] == {"candidate_evenings": sum(v[0] == d for v in C.values()), "hits": sum(C[h][0] == d for h in hits)}
num = lambda a, b: (sum(a <= C[h][0] <= b for h in hits) / sum(a <= v[0] <= b for v in C.values())); assert abs(q["2_to_4_over_7_to_10"][0] - num(2, 4) / num(7, 10)) < 1e-12 and q["2_to_4_over_7_to_10"][1] < q["2_to_4_over_7_to_10"][0] < q["2_to_4_over_7_to_10"][2]
F.PLACES = (3, 60); r3 = F.counts(rows, scores, None, None)["question_1"]["lists"]["3"]
for name, key in (("widest range first", lambda k: (-C[k][1], k[0])), ("freshest first", lambda k: (C[k][0], -C[k][1], k[0]))):
    shown = {w: {k[0] for k in sorted((k for k in C if k[1] == w), key=key)[:3]} for w in range(first, last + 1)}
    before = sum(any(e.at <= eve[w] < e.start and e.s in shown[w] for w in shown) for e in ev); held = sum(any(e.at <= eve[w] <= e.touch and e.s in shown[w] for w in shown) for e in ev)
    assert r3[name] == {"places": sum(map(len, shown.values())), "before_10": before, "before_30": held}, name
assert r3["freshest first"] != r3["widest range first"]

more = spikes(first - F.BACK - T.WINDOW - 1); q2 = r["question_2"]; heat, who, after = {}, {}, {}
for w in range(1, n):
    x = [e for e in more if eve[w - 1] < e.touch <= eve[w]]; heat[w], who[w] = len(x), {e.s for e in x}
for w in range(first, last + 1):
    after[w] = sum(eve[w] < e.start <= (eve[w + 1] if w + 1 < n else 1 << 30) and e.s not in who[w] for e in more)
hot = [w for w in after if sum(heat[k] < heat[w] for k in range(w - 20, w)) >= 15]; cold = [w for w in after if sum(heat[k] > heat[w] for k in range(w - 20, w)) >= 15]
k = q2["kinds"]; assert (k["hot"]["evenings"], k["cold"]["evenings"], k["middle"]["evenings"]) == (len(hot), len(cold), 229 - len(hot) - len(cold)) and min(len(hot), len(cold)) > 5
assert k["hot"]["spikes_of_other_stocks_next"] == sum(after[w] for w in hot) and k["cold"]["spikes_of_other_stocks_next"] == sum(after[w] for w in cold) and k["hot"]["heat"] == sum(heat[w] for w in hot)
assert abs(q2["hot_over_cold"][0] - (sum(after[w] for w in hot) / len(hot)) / (sum(after[w] for w in cold) / len(cold))) < 1e-12
all_hits = {(e.s, w) for e in more for w in range(first, last + 1) if eve[w] < e.start <= (eve[w + 1] if w + 1 < n else 1 << 30) and eve[w] >= e.at and (e.s, w) in C}      # also spikes whose first list day lies before the first session
assert hits <= all_hits and sum(k[x]["restart_hits_next_session"] for x in k) == len(all_hits) and k["hot"]["restart_hits_next_session"] == sum(w in hot for _, w in all_hits)

# the lines
assert [F.line(x) for x in ([1.6, 1.21, 2], [1.6, 1.19, 2], [1.4, 1.3, 1.6], [1.1, 0.9, 1.49], None)] == ["yes", "open", "open", "no", "open"]
rng = np.random.default_rng(0); x = F.blocks(np.stack([rng.poisson(6, 229), np.full(229, 100), rng.poisson(3, 229), np.full(229, 100)], 1), F.rate); assert 1.7 < x[0] < 2.3 and x[1] > 1.6 and F.line(x) == "yes"

# files: refuses a second run, and an unequal known number
store = {}
def put(a, b): store[b] = open(a).read()
F.T.load = lambda get: (rows, scores, None); F.KNOWN = None; F.counts.__defaults__ = (None,); F.main(lambda p: p in store, None, put, "/tmp/fresh_hot_test.json"); assert list(store) == [F.OUT] and "S0" not in store[F.OUT]
try:
    F.main(lambda p: p in store, None, put, "/tmp/fresh_hot_test.json"); raise SystemExit("ran twice")
except T.DoneBeforeError:
    pass
T.reproduce = lambda *a: {}
try:
    F.counts(rows, scores, None, (8068, 1396)); raise SystemExit("another number passed")
except T.NotReproducedError:
    pass
os.remove("/tmp/fresh_hot_test.json"); print("all good")
