"""Hand-made bars and prices with known answers; everything after a cut deleted or turned to nonsense."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import build as U, prints as B, raw as R

g = np.random.default_rng(1)
# ---- the daily inputs against a plain loop
n = 300; c = np.exp(np.cumsum(g.normal(0, .08, n))); h, l, o = c * (1 + g.random(n) * .4), c * (1 - g.random(n) * .1), c * (1 + g.normal(0, .02, n)); v = g.integers(0, 90000, n) * 1.0; v[::17] = 0; k = (v > 0) * 9.0; dv = v * c; at = np.arange(n); x = R.daily_40(o, h, l, c, v, k, dv, at)
up = lambda t: h[t] / c[t - 1] - 1; run = [t for t in range(1, n) if up(t) >= .3 and dv[t] >= 50000]
for t in (1, 7, 60, 251, 299):
    assert x["runner_c60"][t] == sum(t - 60 < r <= t for r in run) and x["sess_since_run"][t] == (min(250, t - max(r for r in run if r <= t)) if any(r <= t for r in run) else 250); past = [r for r in run if r <= t]; assert (np.isnan(x["fade_run"][t]) and not past) or np.isclose(x["fade_run"][t], c[past[-1]] / h[past[-1]])
    p = [y for y in v[max(0, t - 20):t]]; m = np.median(p); assert (len(p) < 5 and np.isnan(x["relvol"][t])) or np.isclose(x["relvol"][t], v[t] / m); assert t < 19 or np.isclose(x["near_hi20"][t], c[t] / h[t - 19:t + 1].max()); assert t < 5 or x["dn_streak"][t] == sum(c[j] < c[j - 1] for j in range(t - 4, t + 1)); assert np.isclose(x["hist_n"][t], min(250, (v[:t + 1] > 0).sum())); assert t < 21 or np.isclose(x["vol20d"][t], np.std([c[j] / c[j - 1] - 1 for j in range(t - 19, t + 1)], ddof=1))
y = R.daily_40(*(np.r_[z[:200], np.full(100, 7.)] for z in (o, h, l, c, v, k, dv)), at[:200]); assert all(np.array_equal(y[j], x[j][:200], equal_nan=True) for j in x)
s = R.daily_40(o * 25, h * 25, l * 25, c * 25, v / 25, k, dv, at); assert all(np.allclose(s[j], x[j], rtol=1e-9, atol=1e-9, equal_nan=True) for j in x)
# ---- odd prints
f = lambda hs, us, alone=1.0: B.odd(np.zeros(len(hs), int), np.array(hs, float), np.array(us, float), np.array([alone])).tolist()
assert f([1, 1.1, 2], [9e9, 9e9, 100]) == [False, False, True] and f([1, 1.1, 2], [9e9, 9e9, 2500]) == [False] * 3 and f([1, 1.5, 2], [9e9, 1, 1]) == [False, True, True] and f([1.3], [5]) == [True] and f([1.19], [5]) == [False]
# ---- one stock on a tape
cal = U.num(pd.bdate_range("2024-08-01", periods=14)); t = lambda i, hh, mm=0: int(cal[i]) * 1440 + hh * 60 + mm


def tape(bars, splits=()):
    b = np.array(sorted(bars), float); return B.Tape(b[:, 0].astype(int), B.cents(b[:, 1]), b[:, 1], B.cents(b[:, 1]), b[:, 2], b[:, 2] / b[:, 1], cal, list(splits))


z = tape([(t(1, 17), 1.05, 1e3), (t(2, 11), 1.12, 5e3), (t(3, 10), 1.30, 6000), (t(3, 10, 5), 1.29, 9e4), (t(3, 12), 1.31, 4000), (t(4, 9), 1.5, 1e5)])
assert z.row(True, 1, 1.0, cal[1], 1.0) == (t(3, 10), t(3, 12, 5), t(2, 11), False)
assert z.row(True, 1, 1.0001, cal[1], 1.0)[0] == t(3, 12) and z.row(False, 1, 1.0, cal[0], 1.0)[1] == t(3, 12, 5) and np.isclose(B.evening(z, cal[1], 1.0), .05)
assert tape([(t(3, 10), 13.0, 2e4)], [(cal[3], 10.0)]).row(True, 1, 1.0, cal[1], 1.0)[0] == t(3, 10) and tape([(t(3, 10), 12.9, 2e4)], [(cal[3], 10.0)]).row(True, 1, 1.0, cal[1], 1.0)[0] == -1
assert tape([(t(1, 17), 1.4, 2e4), (t(2, 5), 1.4, 2e4)]).row(True, 1, 1.0, cal[1], 1.0)[3]
# ---- the state of an evening
sp, se = np.zeros(14, bool), np.ones(14, bool); sp[[3, 5]] = True; done = np.array([t(3, 12, 5)])
assert B.state(3, sp, se, done, cal)[:2] == (1.0, 0.0) and B.state(4, sp, se, done, cal)[:2] == (2.0, 1.0) and B.state(11, sp, se, done, cal)[2:] == (2.0, 7.0) and B.state(12, sp, se, done, cal)[2:] == (2.0, 8.0) and np.isnan(B.state(2, sp, se, done, cal)[0])
assert U.one_split([(int(cal[3]), 10.0), (int(cal[4]), 10.0)], cal) == ([(int(cal[3]), 10.0)], []) and U.one_split([(int(cal[3]), 10.0), (int(cal[4]), 9.0)], cal)[1] == [int(cal[3]), int(cal[4])]
print("OK")
