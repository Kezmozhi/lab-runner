"""Hand-made worlds with known answers."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import spikes as S

cal = pd.bdate_range("2024-08-01", periods=40); T = lambda i, h, m=0: cal[i] + pd.Timedelta(hours=h, minutes=m); NO = pd.NaT


def rows(prints, lost=()):
    """prints: [(time, high)], close 100 every day: a day row's price is 100 as well. A touch: high >= 130 in the window; complete at the end of the bar"""
    N, D = [], []
    for i in range(1, 30):
        for line, date, at, a, close in (("n", cal[i], T(i, 20, 40), i + 1, T(i, 16, 5)), ("d", cal[i], T(i, 9, 25), i, T(i - 1, 16, 5))):
            inside = [t for t, h in prints if t >= at and h >= 130 and cal[a] <= t < cal[a + 4] + pd.Timedelta(hours=20)]; ten = [t for t, h in prints if t >= close and h >= 110 and t < cal[a + 4] + pd.Timedelta(hours=20)]
            r = dict(stock="X", date=date, touch30=float(bool(inside)), first_touch=min(inside, default=NO), first_known_touch=min(inside, default=NO) + pd.Timedelta(minutes=5) if inside else NO, first_10=min(ten, default=NO), mcap=1e7, already=float(line == "n" and any(h >= 130 and T(i, 16, 5) <= t < at for t, h in prints)),
                     sessions_not_covered=float(sum(a <= x <= a + 4 for x in lost)), crosses_a_split=0.0, splits_contradict=0.0)
            (N if line == "n" else D).append(r)
    f = lambda x: pd.DataFrame(x).astype({c: "datetime64[ns]" for c in ("date", "first_touch", "first_known_touch", "first_10")})
    return f(N), f(D)


def go(prints, lost=()):
    n, d = rows(prints, lost); W = S.world(n, d, cal); return W, S.all_spikes(W, 1, 30), n


# one spike: 10% at session 12, 11:00; 30% at 12:00
W, e, n = go([(T(12, 11), 112), (T(12, 12), 135)]); assert len(e) == 1 and e["start"][0] == T(12, 11) and e["touch"][0] == T(12, 12) and e["w"][0] == 8 and not e["restart"][0]
L = lambda w: pd.DataFrame({"stock": ["X"], "w": [w]})
for w, a, b in ((7, 0, 0), (8, 1, 1), (12, 1, 1), (13, 0, 0)):
    x = S.named(L(w), e, cal); assert (x[0][0], x[1][0]) == (a, b), w
# begun the evening before (17:00 of session 11): the list of 20:40 is too late for +10%, in time for +30%
W, e, n = go([(T(11, 17), 112), (T(12, 12), 135)]); x = S.named(L(12), e, cal); assert (x[0][0], x[1][0]) == (False, True); assert S.named(L(11), e, cal)[0][0]
# a second touch two sessions later without a quiet session between: one spike. With quiet sessions 13, 14: a re-start
assert len(go([(T(12, 12), 135), (T(13, 12), 135)])[1]) == 1
W, e, n = go([(T(12, 12), 135), (T(15, 12), 135)]); assert len(e) == 2 and e["restart"][1] and e["at"][1] > T(12, 12) and e["start"][1] == T(15, 12)
assert len(go([(T(12, 12), 135), (T(14, 12), 135)])[1]) == 2
S.FULL_DAY_QUIET = S.START_ON_ITS_DAY = False
assert len(go([(T(12, 12), 135), (T(13, 17), 111), (T(14, 9), 100), (T(14, 12), 135)])[1]) == 2          # the evening print of 13 spoils 14, not 13
S.FULL_DAY_QUIET = S.START_ON_ITS_DAY = True
assert len(go([(T(12, 12), 135), (T(13, 17), 111), (T(14, 9), 100), (T(14, 12), 135)])[1]) == 1                                                                     # to 20:00: 13 is spoilt as well
assert len(go([(T(12, 12), 135), (T(12, 17), 111), (T(14, 12), 135)])[1]) == 1                                                                                 # the evening of 12 spoils session 13
assert len(go([(T(12, 12), 135), (T(14, 12), 135)], lost=[13])[1]) == 1                                                                                       # not seen is not quiet
# the evening of 11 at +35%: the list of that evening came after it. Its Night row stood at the line and is no touch; the rows before it make one spike that no list after them can name before +30%
x, e, _ = go([(T(11, 17), 135), (T(12, 5), 135)]); assert len(e) == 1 and e["touch"][0] == T(11, 17) and not S.named(L(12), e, cal)[1][0]
# the state of the evening
W, e, n = go([(T(12, 12), 135), (T(15, 12), 135)])
q = S.restart_state(W, n, cal); r = lambda i: q.iloc[int(np.flatnonzero(n["date"] == cal[i])[0])]
assert np.isnan(r(11)["far"]) and r(12)["far"] == 1 and not r(12)["rested"] and r(13)["far"] == 2 and r(13)["rested"] and r(14)["far"] == 3 and not r(12)["not_begun"] and r(13)["not_begun"] and r(15)["far"] == 1
# order and equal values
d = pd.DataFrame({"stock": ["B", "A", "C", "A"], "w": [1, 1, 1, 2], "v": [2.0, 2.0, 3.0, 1.0]}); assert S.top(d, [("v", True)], 2)["stock"].tolist() == ["C", "A", "A"] and S.top(d, [("v", False)], 1)["stock"].tolist() == ["A", "A"]
i = S.interval(np.ones(50), np.zeros(50), np.arange(50), 0, 49); assert i == [1.0, 1.0, 1.0]
# a touch of an older, cheaper row between the list time and the start is the last complete touch before the start: no re-start without a quiet session after IT
W, e, n = go([(T(12, 11), 112), (T(12, 12), 135)]); X = W["X"]; c, k = X.classes(); at = {(str(a)[:16]): (int(b), int(d)) for a, b, d in zip(X.at, c, k)}; f = lambda i, h, m: at[str(T(i, h, m))[:16].replace(" ", "T")]
assert f(6, 20, 40)[0] == 4 and f(8, 9, 25) == (2, 0) or f(8, 20, 40)[0] == 2; assert f(12, 9, 25)[0] == 2 and f(11, 20, 40)[0] == 2 and f(12, 20, 40)[0] == 4 and f(6, 9, 25)[0] == 4
W, e, n = go([(T(12, 11), 112), (T(13, 12), 135)]); X = W["X"]; c, k = X.classes(); at = {(str(a)[:16]): (int(b), int(d)) for a, b, d in zip(X.at, c, k)}; assert f(12, 20, 40)[0] == 0 and f(13, 9, 25)[0] == 0 and f(11, 20, 40)[0] == 2
print("OK")
