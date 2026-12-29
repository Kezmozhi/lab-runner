"""Audit of the live lists (29 December 2026): the auditor's OWN builders of the price inputs, written from the words of the definitions.
Inputs only. Research only, not trading advice. No lab module is imported here."""
import math
import numpy as np

W40 = ["runner_c20", "runner_c60", "runner_c250", "big_c20", "sess_since_run", "fade_run", "relvol", "relDV", "rng_z", "own_rng250", "gap", "cpos",
       "ret1", "up3", "max_ret5", "rng", "v5_50", "rng5_50", "dv_5_50", "near_hi20", "pos_rng20", "hl_up5", "dn_streak", "ret5", "ret10", "ret20",
       "ret60", "zero20", "trd20", "vol20d", "off_high", "lndv0", "lpx", "ldv20", "lmcap", "mcap_known", "lshares", "turnover", "sub10c", "hist_n"]
T16 = ["runner_c20", "runner_c60", "runner_c250", "big_c20", "sess_since_run", "fade_run", "relvol", "relDV", "rng_z", "own_rng250", "gap", "cpos",
       "ret1", "up3", "ret1_pos_run", "rng"]
NAN = float("nan")


def _f(x):
    return x is not None and not (isinstance(x, float) and math.isnan(x))


def _win(a, t, w, before=False):
    """the values of the last w rows ending at row t (or at row t - 1), missing ones dropped"""
    hi = t if before else t + 1
    return [x for x in a[max(0, hi - w):hi] if _f(x)], hi - max(0, hi - w)


def last_row(o, h, l, c, v, n, dv, t16=False):
    """one stock's rows in date order (lists of floats, NaN = missing): the price inputs at the LAST row, one value at a time.
    t16=True gives the Day list's 16 own-history inputs (no trade count needed)."""
    T = len(c) - 1
    pc = [NAN] + list(c[:-1])
    div = lambda a, b: a / b if _f(a) and _f(b) and b != 0 else (NAN if not (_f(a) and _f(b)) else (math.inf if a > 0 else (-math.inf if a < 0 else NAN)))
    ret1 = [div(c[i], pc[i]) - 1 if _f(pc[i]) and _f(c[i]) and pc[i] != 0 else NAN for i in range(T + 1)]
    rng = [(h[i] - l[i]) / pc[i] if _f(pc[i]) and pc[i] != 0 and _f(h[i]) and _f(l[i]) else NAN for i in range(T + 1)]
    up = [h[i] / pc[i] - 1 if _f(pc[i]) and pc[i] != 0 and _f(h[i]) else NAN for i in range(T + 1)]
    run = [1.0 if _f(up[i]) and up[i] >= 0.3 and _f(dv[i]) and dv[i] >= 50000 else 0.0 for i in range(T + 1)]
    big = [1.0 if _f(up[i]) and up[i] >= 0.15 and _f(dv[i]) and dv[i] >= 50000 else 0.0 for i in range(T + 1)]
    R = {}
    for w in (20, 60, 250):
        R["runner_c%d" % w] = float(sum(run[max(0, T + 1 - w):]))
    R["big_c20"] = float(sum(big[max(0, T - 19):]))
    lr = [i for i in range(T + 1) if run[i] > 0]
    R["sess_since_run"] = float(min(T - lr[-1], 250)) if lr else 250.0
    fr = [i for i in lr if _f(c[i]) and _f(h[i]) and h[i] != 0]
    R["fade_run"] = c[fr[-1]] / h[fr[-1]] if fr else NAN

    def med(a):
        s = sorted(a); k = len(s)
        return 0.5 * (s[(k - 1) // 2] + s[k // 2])
    vb, _ = _win(v, T, 20, True); db, _ = _win(dv, T, 20, True)
    vm = med(vb) if len(vb) >= 5 else NAN; dm = med(db) if len(db) >= 5 else NAN
    R["relvol"] = v[T] / vm if _f(vm) and vm != 0 and _f(v[T]) else NAN
    R["relDV"] = dv[T] / dm if _f(dm) and dm != 0 and _f(dv[T]) else NAN
    rb, _ = _win(rng, T, 250, True)
    rm = sum(rb) / len(rb) if len(rb) >= 20 else NAN
    R["own_rng250"] = rm
    R["rng_z"] = rng[T] / rm if _f(rm) and rm != 0 and _f(rng[T]) else NAN
    R["gap"] = o[T] / pc[T] - 1 if _f(pc[T]) and pc[T] != 0 and _f(o[T]) else NAN
    hl = h[T] - l[T] if _f(h[T]) and _f(l[T]) else NAN
    R["cpos"] = (c[T] - l[T]) / hl if _f(hl) and hl != 0 and _f(c[T]) else NAN
    R["ret1"], R["rng"] = ret1[T], rng[T]
    R["up3"] = float(sum(1 for x in ret1[T - 2:T + 1] if _f(x) and x > 0)) if T >= 2 else NAN
    w5 = ret1[T - 4:T + 1] if T >= 4 else []
    mx = max(w5) if len(w5) == 5 and all(_f(x) for x in w5) else NAN
    if t16:
        R["ret1_pos_run"] = mx
        return R
    R["max_ret5"] = mx

    def mean_last(a, w, mp):
        x, _ = _win(a, T, w)
        return sum(x) / len(x) if len(x) >= mp else NAN

    def ratio(a):
        p, q = mean_last(a, 5, 3), mean_last(a, 50, 20)
        r = p / q if _f(p) and _f(q) and q != 0 else NAN
        return r
    R["v5_50"], R["rng5_50"], R["dv_5_50"] = ratio(v), ratio(rng), ratio(dv)
    hh, _ = _win(h, T, 20); ll, _ = _win(l, T, 20)
    hi20 = max(hh) if len(hh) >= 5 else NAN; lo20 = min(ll) if len(ll) >= 5 else NAN
    R["near_hi20"] = c[T] / hi20 if _f(hi20) and hi20 != 0 and _f(c[T]) else NAN
    R["pos_rng20"] = (c[T] - lo20) / (hi20 - lo20) if _f(hi20) and _f(lo20) and hi20 != lo20 and _f(c[T]) else NAN
    R["hl_up5"] = float(sum(1 for i in range(T - 4, T + 1) if i >= 1 and _f(l[i]) and _f(l[i - 1]) and l[i] - l[i - 1] > 0)) if T >= 4 else NAN
    R["dn_streak"] = float(sum(1 for i in range(T - 4, T + 1) if i >= 1 and _f(c[i]) and _f(c[i - 1]) and c[i] - c[i - 1] < 0)) if T >= 4 else NAN
    for k in (5, 10, 20, 60):
        R["ret%d" % k] = c[T] / c[T - k] - 1 if T >= k and _f(c[T]) and _f(c[T - k]) and c[T - k] != 0 else NAN
    trd = [1.0 if _f(n[i]) and n[i] > 0 and _f(v[i]) and v[i] > 0 else 0.0 for i in range(T + 1)]
    k20 = trd[max(0, T - 19):]
    R["zero20"] = 1 - sum(k20) / len(k20) if len(k20) >= 5 else NAN
    R["trd20"] = float(sum(k20)) if len(k20) >= 5 else NAN
    r20, _ = _win(ret1, T, 20)
    if len(r20) >= 10:
        m = sum(r20) / len(r20)
        R["vol20d"] = math.sqrt(sum((x - m) ** 2 for x in r20) / (len(r20) - 1))
    else:
        R["vol20d"] = NAN
    h252, _ = _win(h, T, 252)
    R["off_high"] = c[T] / max(h252) if len(h252) >= 20 and _f(c[T]) else NAN
    d20, _ = _win(dv, T, 20)
    R["dv20_own"] = sum(d20) / len(d20) if len(d20) >= 10 else NAN
    R["lndv0"] = math.log1p(dv[T]) if _f(dv[T]) else NAN
    R["hist_raw"] = float(sum(trd))
    R["traded"] = trd[T] > 0
    return R


def universe_part(R, close, dv20, mcap, shares, v_last):
    """the inputs that need the night's own facts: the raw close, the 20-session dollars, the market value and the share count"""
    px = close
    dv20u = dv20 if _f(dv20) else R.get("dv20_own", NAN)
    R["lpx"] = math.log(max(px, 1e-4)) if _f(px) else NAN
    R["ldv20"] = math.log1p(dv20u) if _f(dv20u) else NAN
    R["lmcap"] = math.log(mcap) if _f(mcap) and mcap > 0 else NAN
    R["mcap_known"] = 1.0 if _f(mcap) else 0.0
    R["lshares"] = math.log(shares) if _f(shares) and shares > 0 else NAN
    R["turnover"] = v_last / shares if _f(shares) and shares > 0 and _f(v_last) else NAN
    R["sub10c"] = 1.0 if _f(px) and px < 0.10 else 0.0
    R["hist_n"] = min(R["hist_raw"], 250.0)
    return R


def night16(C, H, L, RC, V):
    """the night model's price inputs at the last session of a session x stock grid (numpy arrays, NaN = no bar), one stock at a time"""
    T, N = C.shape
    out = {k: np.full(N, np.nan) for k in ("vol20", "ret5", "ret20", "ret60", "maxup60", "off_high", "pos52", "d_sma50", "rsi14", "lpx", "dv_trend", "n30_250", "below1_30")}
    for j in range(N):
        c, h, l, rc, v = (list(map(float, M[:, j])) for M in (C, H, L, RC, V))
        t = T - 1
        ret = [NAN] + [c[i] / c[i - 1] - 1 if _f(c[i]) and _f(c[i - 1]) and c[i - 1] != 0 else NAN for i in range(1, T)]
        up = [NAN] + [h[i] / c[i - 1] - 1 if _f(h[i]) and _f(c[i - 1]) and c[i - 1] != 0 else NAN for i in range(1, T)]
        r20 = ret[t - 19:t + 1]
        if all(_f(x) for x in r20):
            m = sum(r20) / 20; out["vol20"][j] = math.sqrt(sum((x - m) ** 2 for x in r20) / 19)
        for k in (5, 20, 60):
            if _f(c[t]) and _f(c[t - k]) and c[t - k] != 0:
                out["ret%d" % k][j] = c[t] / c[t - k] - 1
        u60 = [x for x in up[t - 59:t + 1] if _f(x)]
        if len(u60) >= 20:
            out["maxup60"][j] = max(u60)
        h250 = [x for x in h[max(0, t - 249):t + 1] if _f(x)]
        if len(h250) >= 20 and _f(c[t]):
            out["off_high"][j] = c[t] / max(h250) - 1
        h252 = [x for x in h[max(0, t - 251):t + 1] if _f(x)]; l252 = [x for x in l[max(0, t - 251):t + 1] if _f(x)]
        if len(h252) >= 20 and len(l252) >= 20 and _f(c[t]) and max(h252) != min(l252):
            out["pos52"][j] = (c[t] - min(l252)) / (max(h252) - min(l252))
        c50 = c[t - 49:t + 1]
        if all(_f(x) for x in c50):
            out["d_sma50"][j] = c[t] / (sum(c50) / 50) - 1
        # Wilder's RSI over 14: exponentially weighted means (alpha 1/14, weights adjusted for the start) of gains and losses, missing days skipped
        g = l_ = wg = 0.0; cnt = 0; a = 1 / 14
        for i in range(1, T):
            if _f(c[i]) and _f(c[i - 1]):
                d = c[i] - c[i - 1]
                g = g * (1 - a) + max(d, 0); l_ = l_ * (1 - a) + max(-d, 0); wg = wg * (1 - a) + 1; cnt += 1
            else:
                g *= (1 - a); l_ *= (1 - a); wg *= (1 - a)
        if cnt >= 14:
            out["rsi14"][j] = 100.0 if l_ == 0 and g > 0 else (100 - 100 / (1 + (g / wg) / (l_ / wg)) if l_ > 0 else NAN)
        if _f(rc[t]):
            out["lpx"][j] = math.log(max(rc[t], 0.01))
        dol = [c[i] * v[i] if _f(c[i]) and _f(v[i]) else NAN for i in range(T)]
        d10 = dol[t - 9:t + 1]; d60 = [x for x in dol[t - 59:t + 1] if _f(x)]
        if all(_f(x) for x in d10) and len(d60) >= 20:
            s = sorted(d10); m10 = 0.5 * (s[4] + s[5]); s = sorted(d60); k = len(s); m60 = 0.5 * (s[(k - 1) // 2] + s[k // 2])
            if m60 != 0:
                out["dv_trend"][j] = m10 / m60
        w = range(max(0, t - 249), t + 1)
        if t + 1 >= 20:
            out["n30_250"][j] = float(sum(1 for i in w if i >= 1 and _f(h[i]) and _f(c[i - 1]) and c[i - 1] != 0 and h[i] / c[i - 1] >= 1.30))
        b = [1.0 if _f(x) and x < 1.0 else 0.0 for x in rc[max(0, t - 29):t + 1]]      # as the lab counts: a day without a bar is "not below $1"
        if len(b) >= 10:
            out["below1_30"][j] = sum(b) / len(b)
    return out
