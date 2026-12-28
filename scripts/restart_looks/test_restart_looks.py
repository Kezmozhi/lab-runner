"""Made-up data only. Prices are written print by print; the stored rows are made from them by the definitions, not by the program."""
import json, os, sys, tempfile, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import restart_looks as T

cal, n = T.calendar(), len(T.calendar()); CLOCK = [8 * 60, 9 * 60, 10 * 60, 15 * 60 + 55, 17 * 60]                                             # five prints a session; the fourth is the close
assert n == 313 and cal.get_loc(T.LAST) - cal.get_loc(T.FIRST) + 1 == 229
F, Z = cal.get_loc(T.FIRST), cal.get_loc(T.LAST)


def fails(kind, f, *a):
    try:
        f(*a)
    except kind:
        return True
    return False


def make(P, mcap, lost=None):
    """P: stocks x sessions x five prints -> the stored rows of both lines, by brute force"""
    S = len(P); t = np.array([[d + pd.Timedelta(minutes=m) for m in CLOCK] for d in cal]).reshape(-1).astype("datetime64[ns]"); flat = P.reshape(S, -1); out = {}
    lost = np.zeros((S, n), bool) if lost is None else lost
    for line in ("day", "night"):
        rows = []
        for d in range(n):
            prior = d if line == "night" else d - 1; a = (d + 1 if line == "night" else d) * 5 + (0 if line == "night" else 2); z = min(((d + 1 if line == "night" else d) + 5) * 5, n * 5)
            close = P[:, prior, 3] if prior >= 0 else P[:, 0, 0]; price = close if line == "night" else P[:, d, 1]
            hit = np.round(flat[:, a:z] / price[:, None], 9) >= 1.3; ten = np.round(flat[:, (prior * 5 + 4 if prior >= 0 else 0):z] / close[:, None], 9) >= 1.1; t10 = t[(prior * 5 + 4 if prior >= 0 else 0):z]
            for s in range(S):
                miss = int(lost[s, a // 5:z // 5].sum()); h, k = hit[s].any(), ten[s].any(); f = t[a:z][hit[s].argmax()] if h else np.datetime64("NaT", "ns")
                rows.append(("S%03d" % s, cal[d], cal[prior] if prior >= 0 else pd.NaT, close[s], mcap[s], 1.0 if h else np.nan if miss else 0.0, float(line == "night" and P[s, d, 4] >= 1.3 * close[s]), miss, 0.0, 0.0, f, t10[ten[s].argmax()] if k else np.datetime64("NaT", "ns"), f + np.timedelta64(5, "m")))
        out[line] = pd.DataFrame(rows, columns=["stock", "date", "night"] + T.ROWS[2:]).sort_values(["date", "stock"]).reset_index(drop=True)
    return out


def score(rows, seed=0):
    g, out = np.random.default_rng(seed), {}
    for line, d in rows.items():
        s = d[["stock", "date"]].copy(); m = len(s); s["own"] = np.where(d["stock"].str[1:].astype(int) % 3 == 0, "below", "above"); s["base"] = np.where((s["own"] == "above") & (s["date"] <= T.LAST), "dxt", "below"); s["fresh"] = g.random(m) < 0.9
        s["range1"] = np.where(g.random(m) < 0.05, np.nan, np.round(g.random(m), 2))                                                             # with ties and holes
        for v in ("V1", "V4"):
            s[v] = np.where(s["date"] >= "2024-07-01", np.round(g.random(m), 2), np.nan)
        out[line] = s[(d["already"] != 1).to_numpy() & (g.random(m) < 0.95)].reset_index(drop=True)                                             # some stock-days are not ranked
    return out


def slow(rows, s, line, v, fresh, cap):
    """round 2's numbers again, in plain loops: {depth: (held, before)}, events"""
    minute = pd.Timedelta(minutes=565 if line == "day" else 1240); s = s[s["V1"].notna()]; days = sorted(s.loc[s["base"] == "dxt", "date"].unique() if line == "day" else s["date"].unique()); place, ev = {}, []
    for d, x in s[s["date"].isin(days)].groupby("date"):
        val = {(i.stock): ((sum(y < getattr(i, v) for y in o) + (sum(y == getattr(i, v) for y in o) + 1) / 2) / len(o) if v != "range1" else i.range1) for own, q in x.groupby("own") for o in [list(q[v])] for i in q.itertuples()}
        ok = {i.stock for i in x.itertuples() if (i.fresh or not fresh)}; names = sorted((k for k in val if k in ok and val[k] == val[k]), key=lambda k: (-val[k], k)); place[d] = {k: j + 1 for j, k in enumerate(names)}
    for k, x in rows[rows["date"].isin(days) & (rows["touch30"] == 1) & (rows["already"] != 1)].groupby("stock"):
        prev = -99
        for i in x.sort_values("date").itertuples():
            c = cal.get_loc(i.date)
            if c - prev > 4 and i.mcap < cap:
                ev.append((k, i.date, i.first_touch, i.first_10 if pd.notna(i.first_10) else i.first_touch))
            prev = c
    got = {}
    for N in (10, 20, 50, 100):
        h = [[d for d in days if d >= a and d + minute <= touch and place[d].get(k, 999) <= N] for k, a, touch, _ in ev]
        got[N] = (sum(bool(x) for x in h), sum(any(d + minute < e[3] for d in x) for x, e in zip(h, ev)))
    return got, len(ev)


def said(rows, scores):
    """a stored result file that belongs to the made-up rows"""
    r = {"new_spikes": {"day": {"events": {"under $60M": 9215}, "table": {"under $60M": {"V1": {"fresh_rows": {"20": {"named_before_the_start": 672 / 9215}}}, "V4": {"fresh_rows": {"20": {"named_before_the_start": 650 / 9215}}}}}}}}
    for line in ("day", "night"):
        t = T.round2_table(rows[line].assign(sess=cal.get_indexer(rows[line]["date"])), scores[line], line)
        r[line] = {"new_spikes_to_30_June_2025": {"events": {z: e for z, (e, _) in t.items()}, "table": {z: {v: {k: {str(d): {"held": a / e, "named_before_the_start": b / e} for d, (a, b) in y.items()} for k, y in x.items()} for v, x in l.items()} for z, (e, l) in t.items()}}}
    return r


# ------------------------------------------------ 1. a world by chance: round 2's counting against plain loops, and the whole program on files
g = np.random.default_rng(5); S = 130; step = np.where(g.random((S, n, 5)) < 0.012, g.choice([1.35, 1.15, 0.7], (S, n, 5)), 1 + 0.01 * g.standard_normal((S, n, 5))); P = np.exp(np.cumsum(np.log(step).reshape(S, -1), 1)).reshape(S, n, 5); mcap = np.where(np.arange(S) % 4 == 0, 1e8, 3e7)
rows = make(P, mcap); scores = score(rows); ses = {k: d.assign(sess=cal.get_indexer(d["date"])) for k, d in rows.items()}
for line in ("day", "night"):
    mine = T.round2_table(ses[line], scores[line], line)
    for v, k, z in (("V1", "fresh_rows", "under $60M"), ("V4", "all_rows", "all"), ("range1", "fresh_rows", "all")):
        a, e = slow(rows[line], scores[line], line, v, k == "fresh_rows", 6e7 if z != "all" else np.inf); assert e > 100 and mine[z][0] == e and mine[z][1][v][k] == a, (line, v, a, mine[z][1][v][k])
res = said(rows, scores)
with tempfile.TemporaryDirectory() as f:
    x = lambda p: os.path.join(f, p.replace("/", "_")); store = {}
    for line in ("day", "night"):
        rows[line].to_parquet(x(T.FILES[line + "_all_rows"])); scores[line].to_parquet(x(T.FILES[line + "_scores"]))
    json.dump(res, open(x(T.FILES["result"]), "w")); put = lambda a, b: store.__setitem__(b, json.load(open(a)))
    T.main(store.__contains__, x, put, x("out.json"), 20); r = store[T.OUT]; assert r["sessions"] == 229 and r["round_2_again"]["numbers_equal"] == 192
    assert fails(T.DoneBeforeError, T.main, store.__contains__, None, None, x("out.json"), 20)                                                        # never twice, and no file is opened
    assert not any(("S%03d" % s) in json.dumps(r) for s in range(S))                                                                              # no stock in the result
    bad = json.loads(json.dumps(res)); bad["day"]["new_spikes_to_30_June_2025"]["table"]["under $60M"]["V4"]["fresh_rows"]["20"]["held"] += 1 / bad["day"]["new_spikes_to_30_June_2025"]["events"]["under $60M"]
    json.dump(bad, open(x(T.FILES["result"]), "w")); empty = {}; assert fails(T.NotReproducedError, T.main, empty.__contains__, x, lambda a, b: empty.__setitem__(b, 1), x("no.json"), 2) and not empty and not os.path.exists(x("no.json"))   # one spike off: stop, nothing stored
other = json.loads(json.dumps(res)); other["new_spikes"]["day"]["events"]["under $60M"] = 9000; assert fails(T.NotReproducedError, T.reproduce, ses, scores, other)
m = r["question_2"]["main: V1, all sizes compete"]
for N in T.TOTALS:
    q = m[str(N)]; assert q["places_filled"] <= q["places"] == N * 229 and q["equal"]["before_10"] <= q["equal"]["before_30"] <= q["equal"]["spikes"] and q["of_the_restarts"]["before_10"] + q["of_the_others"]["before_10"] == q["equal"]["before_10"]
assert m["150"]["equal"]["before_10"] > m["30"]["equal"]["before_10"]

# ------------------------------------------------ 2. a gap in the calendar
gone = {k: d[d["date"] != cal[100]] for k, d in rows.items()}; assert fails(T.CalendarError, T.counts, gone, scores, res, 2)                             # a session is missing in the files
extra = {k: pd.concat([d, d[d["date"] == cal[5]].assign(date=pd.Timestamp("2024-07-04"))]) for k, d in rows.items()}; assert fails(T.CalendarError, T.counts, extra, scores, res, 2)      # a holiday that holds rows
assert cal.get_loc(pd.Timestamp("2025-01-10")) - cal.get_loc(pd.Timestamp("2025-01-08")) == 1                                                    # sessions are counted, never days

# ------------------------------------------------ 3. planted stocks, each with its answer
K = 14; P = np.ones((K, n, 5)); a = F + 40; ten = lambda s, d, k=2, up=1.5: P[s, d, k:].__setitem__(slice(None), P[s, d, k:] * up)
ten(0, a); ten(0, a + 4)                                                                                                                          # 0: a spike at 10:00, back the next session, again after 4 sessions
ten(1, a); P[1, a + 1:] = 1.5; P[1, a + 1, 2:] = 2.4; P[1, a + 2:] = 2.4                                                                           # 1: two up days in a row without a quiet session: one spike
ten(2, a); ten(2, a + 15)                                                                                                                         # 2: again after 15 sessions
ten(3, a); ten(3, a + 1)                                                                                                                          # 3: the next session again: no full session between
ten(4, a, 0, 1.15); P[4, a, 2:] = 1.6                                                                                                             # 4: +15% at 8:00, +30% at 10:00
ten(5, a, 4)                                                                                                                                      # 5: starts at 17:00, before the evening list
ten(6, a); ten(6, a + 10)                                                                                                                         # 6: again after exactly 10
ten(7, a); ten(7, a + 11)                                                                                                                         # 7: after 11
ten(8, a); ten(8, a + 3)                                                                                                                          # 8: as 0, but the session between is not covered by bars
ten(9, a); ten(9, a + 4)                                                                                                                          # 9: as 0, but the stock has no rows on the days between
ten(10, a); P[10, a + 1:] = 1.5; P[10, a + 1:a + 4, 0] = 1.7                                                                                     # 10: +13% on each of the three mornings after: one spike
ten(11, a); P[11, a + 4, 0:2] = 1.2; ten(11, a + 4)                                                                                            # 11: back to 1.00, then 1.20 at 8:00, 1.50 at 10:00: begun at 8:00, though the close before the first list day was 1.50
lost = np.zeros((K, n), bool); lost[8, a + 1:a + 3] = True
R = make(P, np.full(K, 3e7), lost); hole = {k: d[~((d["stock"] == "S009") & (d["date"] >= cal[a]) & (d["date"] < cal[a + 3]))].reset_index(drop=True) for k, d in R.items()}
W = T.World(hole, cal); e = W.spikes(F, Z); of = lambda s: e[e["s"] == s]
assert list(of(0)["far"]) == [0, 4] and list(of(0)["only_by_the_restart_rule"]) == [False, True] and len(of(1)) == 1 and list(of(2)["far"]) == [0, 15] and not of(2)["only_by_the_restart_rule"].any()
assert (of(3)["far"] == 0).all() and len(of(3)) == 1 and list(of(6)["far"]) == [0, 10] and list(of(7)["far"]) == [0, 11] and len(of(10)) == 1
assert (of(8)["far"] == 0).all() and (of(9)["far"] == 0).all(), (of(8), of(9))                                                                      # what was not seen is never called quiet
assert W.Q[0, a + 1] - W.Q[0, a] == 0 and W.Q[0, a + 2] - W.Q[0, a + 1] == 1
q = T.question_1(W, T.Lists(W, F, Z), e, pd.DataFrame({"far": e["far"], "mcap": e["mcap"]}), pd.DataFrame({"s": [0, 0, 1], "w": [a + 3, a + 4, a + 4], "range1": [.5, .5, .4], "mcap": [3e7] * 3}), 10)
share = ((e["far"] >= 1) & (e["far"] <= 10)).mean(); assert q["a"]["under $60M"]["within_10"] == share == 3 / len(e) and q["a"]["under $60M"]["within_20"] == 5 / len(e) and q["a"]["under $60M"]["within_5"] == 2 / len(e)
assert q["b"]["under $60M"]["the_list"]["places"] == 3 and q["b"]["under $60M"]["the_list"]["before_10"] == 1 and q["lines"]["b"] != "yes" and q["b"]["under $60M"]["at_random"]["per_100_before_10"][1] == 100 / 3        # named on two days, one spike: counted once; no better than a random draw of the same names: line b not met

up = np.ones((1, n, 5))                                                                                                                           # small steps, none of 10%: 1.30 at a touches; 1.55 is +30% only over a price from before that touch: no re-start
for j, y in ((-2, 1.09), (-1, 1.19), (0, 1.30), (3, 1.41), (4, 1.55)):
    up[0, a + j, 2:] = y; up[0, a + j + 1:] = y
u = T.World(make(up, np.array([3e7])), cal).spikes(F, Z); assert len(u) == 1 and u["w"][0] < a

# who has cooled, as known at 20:40 of the evening before session w
sc = pd.DataFrame({"stock": "S000", "date": cal[a - 2:a + 20], "range1": 0.5, "mcap": 3e7}); c = T.candidates(W, sc); assert list(c["w"] - a) == [2, 3, 4] + list(range(6, 15)), list(c["w"] - a)       # not on the evening of the spike (w = a + 1) nor after the second one (a + 5); 10 sessions at most

# ------------------------------------------------ 4. list times, two lists, places
L = T.Lists(W, F, Z); win = L.windows(e); mark = lambda s, w: (lambda M: (M.__setitem__((s, w), True), M)[1])(np.zeros(L.shape, bool)); x = e.iloc[[int(np.flatnonzero(e["s"] == 11)[1])]]; w11 = L.windows(x); assert L.caught(None, mark(11, a + 4), x, w11)[0].sum() == 0 and L.caught(None, mark(11, a + 4), x, w11)[1].all() and L.caught(None, mark(11, a + 4), x, L.windows(x.assign(start=x["round_2s_start"])))[0].all()
i4, i5 = (int(np.flatnonzero(e["s"] == s)[0]) for s in (4, 5))
b10, b30 = L.caught(None, mark(4, a), e, win); assert not b10[i4] and b30[i4]                                                                      # the Day list of 9:25 comes after the +10% of 8:00
b10, b30 = L.caught(mark(4, a), None, e, win); assert b10[i4] and b30[i4]                                                                          # the evening before does not
b10, b30 = L.caught(mark(5, a + 1), None, e, win); assert not b10[i5] and not b30[i5]                                                              # the list of 20:40 comes after a spike at 17:00
b10, b30 = L.caught(None, mark(5, a), e, win); assert b10[i5]                                                                                      # the Day list of that morning did name it
b10, b30 = L.caught(mark(0, a), mark(0, a), e, win); assert b10.sum() == 1                                                                         # two lists, one spike
none = [np.array([], int)] * n; one = lambda *x: [np.array(x, int) if w == a else none[w] for w in range(n)]
E, D, used = L.share([one(4, 1, 2), one(4, 3, 5)], [2, 2], [one(4, 1, 6, 7, 8)], 6); assert used == 6 and set(np.flatnonzero(E[:, a])) == {4, 1, 3, 5} and set(np.flatnonzero(D[:, a])) == {6, 7}      # one name, one place; it stays with the earlier list
E, D, used = L.share([one(4), none], [2, 2], [one(4, 1, 6, 7, 8)], 6); assert used == 5 and set(np.flatnonzero(D[:, a])) == {1, 6, 7, 8}                                                  # places left empty go to the Day list
E, D, used = L.share([one(4, 1, 2, 3), one(5, 6, 7)], [3, 0], [], 3); assert used == 3 and set(np.flatnonzero(E[:, a])) == {4, 1, 2}
assert T.quotas(100, 3) == [34, 33, 33] and T.quotas(150, 4) == [38, 38, 37, 37]

# ------------------------------------------------ 5. a whole planted market: every restart is known, the widest range names it the evening before
S, spikes = 90, []; P = np.ones((S, n, 5))
for s in range(60):
    for d in range(F + 6 + s % 9, Z - 25, 24):                                                                                                    # a spike, and 6 sessions later its re-start
        P[s, d, 2:] = 1.5; P[s, d + 6, 2:] = 1.5; spikes += [(s, d, 0), (s, d + 6, 1)]
Rw = make(P, np.full(S, 3e7)); sc = {}; again, firsts = {(s, d) for s, d, k in spikes if k}, {(s, d) for s, d, k in spikes if not k}
for line, shift in (("day", 0), ("night", 1)):
    d = Rw[line]; w = cal.get_indexer(d["date"]) + shift; s = d["stock"].str[1:].astype(int).to_numpy(); hit = np.array([(i, j) in again for i, j in zip(s, w)]); f1 = np.array([(i, j) in firsts for i, j in zip(s, w)])
    x = d[["stock", "date"]].assign(own="above", base=np.where(d["date"] <= T.LAST, "dxt", "below"), fresh=~hit, range1=np.where(hit, 1.0, 0.1), V1=np.where(f1, 1.0, 0.5 - s / 1000), V4=0.5 - s / 1000); x.loc[x["date"] < "2024-07-01", ["V1", "V4"]] = np.nan; sc[line] = x[(d["already"] != 1).to_numpy()].reset_index(drop=True)
r = T.counts(Rw, sc, said(Rw, sc), 20); one, two = r["question_1"], r["question_2"]
assert r["spikes"]["under $60M"]["spikes"] == len(spikes) and one["a"]["under $60M"]["within_10"] == 0.5 and one["a"]["under $60M"]["within_5"] == 0 and one["lines"]["a"] == "yes" and one["a"]["under $60M"]["within_10_and_10%_above_a_close_before"][0] == 0.5
b = one["b"]["under $60M"]; assert one["lines"]["b"] == "yes"; assert b["the_list"]["before_10"] == len(again) and b["at_random"]["per_100_before_10"][0] < b["the_list"]["per_100_before_10"] and b["all_candidates"]["before_10"] == len(again)
m = two["main: V1, all sizes compete"]; assert m["30"]["equal"]["share_before_10"] == 1.0 and m["30"]["one_list_alone_with_all_places"]["re-start"]["before_10"] == len(again) and set(two["lines"]["V1 beside"].values()) == {"yes"} and set(two["lines"]["V4 decides"]) == {"15%_at_60", "30%_at_150"}
assert m["30"]["shares_learned_on_the_first_half"]["second_half"]["share_before_10"] == 1.0
flat = {k: v.assign(range1=0.1, V1=0.5 - v["stock"].str[1:].astype(int) / 1000 * -1) for k, v in sc.items()}                                          # the lists know nothing and name the stocks that never move
for v in flat.values():
    v.loc[v["date"] < "2024-07-01", "V1"] = np.nan
z = T.counts(Rw, flat, said(Rw, flat), 5); assert z["question_2"]["main: V1, all sizes compete"]["30"]["equal"]["share_before_10"] < 0.75
assert set(z["question_2"]["lines"]["V1 beside"].values()) <= {"no", "open"} or z["question_2"]["main: V1, all sizes compete"]["60"]["equal"]["share_before_10"] >= 0.15

# ------------------------------------------------ 6. from the audit of 28 December: its cases
assert [T.answer(0.25, x) for x in ([.3, .26, .34], [.2, .16, .24], [.26, .2, .3], None)] == ["yes", "no", "open", "open"]
u = T.drawn([1] * 50 + [0] * 50, [2] * 100); assert u[0] == 0.25 and u[1] < 0.25 < u[2] and T.drawn([0], [0]) is None
a = F + 40; P = np.ones((3, n, 5))
P[0, a, 2:] = 1.5; P[0, a + 1:] = 1.5; P[0, a + 2, 1] = 1.15                                                                                      # stays at 1.50; one low print at 9:00 is no re-start
P[1, a, 2] = 1.5; P[1, a + 4, 2:] = 1.5; P[1, a + 5:] = 1.5                                                                                       # a true re-start
W = T.World(make(P, np.full(3, 3e7)), cal); e = W.spikes(F, Z); x, y = (e[(e["s"] == i) & e["only_by_the_restart_rule"]] for i in (0, 1)); assert len(x) == 1 and not x["rose_10"].any() and len(y) == 1 and y["rose_10"].all()
P = np.ones((2, n, 5)); P[:, a, 2] = 1.5; lost = np.zeros((2, n), bool); lost[:, a - 1] = True; lost[1, a + 3] = True                             # stock 1 lacks bars only AFTER the evening of a + 1: that evening may not know it
W = T.World(make(P, np.full(2, 3e7), lost), cal); d = pd.DataFrame({"stock": np.repeat(["S000", "S001"], 8), "date": list(cal[a - 1:a + 7]) * 2, "range1": 0.5, "mcap": 3e7}); c = T.candidates(W, d)
early = [sorted(k - a for k in c[c["s"] == i]["w"] if k <= a + 3) for i in (0, 1)]; assert early[0] == early[1], early
print("ok")
