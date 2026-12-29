"""The 27 bottom and 27 top signals of amendment 82, section 2.3, from the text. One chain of traded bars; ev: times of events (all, supply), rs: days of reverse splits. Returns the two counts at the last bar."""
import numpy as np, talib as ta


def both(o, h, l, c, v, d, sess, ev_all, ev_sup, rs):
    N = len(c); t = N - 1; nan = np.nan; B, T = {}, {}
    if N < 6:
        return 0., 0.
    P = lambda x, k=1: np.append(np.full(k, nan), x[:-k]); q = lambda a: bool(np.nan_to_num(a, nan=0) if not isinstance(a, (bool, np.bool_)) else a)
    B[1], T[1] = ta.CDLHAMMER(o, h, l, c)[t] > 0, ta.CDLSHOOTINGSTAR(o, h, l, c)[t] < 0; e = ta.CDLENGULFING(o, h, l, c); B[2], T[2] = e[t] > 0, e[t] < 0; B[3], T[3] = ta.CDLMORNINGSTAR(o, h, l, c, .3)[t] > 0, ta.CDLEVENINGSTAR(o, h, l, c, .3)[t] < 0
    atr, rsi = ta.ATR(h, l, c, 14), ta.RSI(c, 14); macd, sig, _ = ta.MACD(c, 12, 26, 9); k, dd = ta.STOCH(h, l, c, 14, 3, 0, 3, 0); s20, s50 = ta.SMA(c, 20), ta.SMA(c, 50); sd = ta.STDDEV(c, 20); up, lo = s20 + 2 * sd, s20 - 2 * sd; obv = ta.OBV(c, v)
    low20 = np.array([l[i - 20:i].min() if i >= 20 else nan for i in range(N)]); high20 = np.array([h[i - 20:i].max() if i >= 20 else nan for i in range(N)]); va = np.array([v[i - 20:i].mean() if i >= 20 else nan for i in range(N)]); cu = lambda a, b, i=t: i > 0 and a[i] > b[i] and a[i - 1] <= b[i - 1]; one = np.ones(N)
    with np.errstate(all="ignore"):
        B[4], T[4] = l[t] < low20[t] and c[t] > c[t - 1], h[t] > high20[t] and c[t] < c[t - 1]; r = h[t] - l[t]; B[5], T[5] = min(o[t], c[t]) - l[t] >= .6 * r and r >= atr[t - 1], h[t] - max(o[t], c[t]) >= .6 * r and r >= atr[t - 1]
        B[6], T[6] = cu(rsi, 30 * one), cu(-rsi, -70 * one); B[9], T[9] = cu(macd, sig) and macd[t] < 0, cu(sig, macd) and macd[t] > 0; B[10], T[10] = cu(k, dd) and k[t] < 20, cu(dd, k) and k[t] > 80; B[11], T[11] = cu(c, s20), cu(s20, c); B[12], T[12] = cu(c, s50), cu(s50, c)
        # swing points: the extreme of two bars each side, known two bars later
        sl = [i for i in range(2, N - 2) if l[i] < min(l[i - 2:i]) and l[i] <= min(l[i + 1:i + 3])]; sh = [i for i in range(2, N - 2) if h[i] > max(h[i - 2:i]) and h[i] >= max(h[i + 1:i + 3])]
        def div(sw, px, osc, sgn, at):
            z = [i for i in sw if i + 2 <= at]
            if len(z) < 2:
                return None
            a, b = z[-2], z[-1]; return (a, b) if 5 <= b - a <= 60 and at - b <= 10 and sgn * (px[b] - px[a]) < 0 and sgn * (osc[b] - osc[a]) > 0 and sgn * (c[at] - c[at - 1]) > 0 else None
        for j, osc in ((7, rsi), (8, macd)):
            for S, sw, px, g in ((B, sl, l, 1), (T, sh, h, -1)):
                p = div(sw, px, osc, g, t); S[j] = p is not None and not any(div(sw, px, osc, g, x) == p for x in range(p[1] + 2, t))
        if sh:
            B[13] = c[t] > h[sh[-1]] and c[t - 1] <= h[sh[-1]]
        if sl:
            T[13] = c[t] < l[sl[-1]] and c[t - 1] >= l[sl[-1]]
        for S, sw, px, g in ((B, sh, h, 1), (T, sl, l, -1)):
            if len(sw) >= 2:
                a, b = sw[-2], sw[-1]; f = lambda x: px[b] + (px[b] - px[a]) / (b - a) * (x - b); S[14] = g * (px[b] - px[a]) < 0 and b - a >= 5 and t - b <= 40 and g * (c[t] - f(t)) > 0 and g * (c[t - 1] - f(t - 1)) <= 0
        B[15], T[15] = l[t] < low20[t] and v[t] >= 3 * va[t], h[t] > high20[t] and v[t] >= 3 * va[t]; dry = lambda i: i >= 22 and max(v[i - 2:i + 1]) <= .5 * va[i - 2]; B[16] = T[16] = dry(t) and not dry(t - 1)
        if N >= 21:
            B[17], T[17] = c[t] < c[t - 20:t].min() and obv[t] > obv[t - 20:t].min(), c[t] > c[t - 20:t].max() and obv[t] < obv[t - 20:t].max()
        for S, sw, px, g in ((B, sl, l, 1), (T, sh, h, -1)):
            if len(sw) >= 2:
                a, b = sw[-2], sw[-1]
                if 10 <= b - a <= 60 and abs(px[b] / px[a] - 1) <= .03 and t - b <= 20:
                    nk = h[a:b + 1].max() if g == 1 else l[a:b + 1].min(); S[18] = g * (c[t] - nk) > 0 and g * (c[t - 1] - nk) <= 0
        for S, lv, g in ((B, low20, 1), (T, high20, -1)):
            S[19] = any(g * (c[j] - lv[j]) < 0 and g * (c[t] - lv[j]) > 0 and not any(g * (c[x] - lv[j]) > 0 for x in range(j + 1, t)) for j in range(max(t - 3, 0), t))
        B[20], T[20] = o[t] <= .95 * c[t - 1] and c[t] >= (o[t] + c[t - 1]) / 2, o[t] >= 1.05 * c[t - 1] and c[t] <= (o[t] + c[t - 1]) / 2
        B[21] = any(t - x - 1 >= 0 and h[t - x:t].max() < l[t - x - 1] and l[t] > h[t - x:t].max() for x in range(1, 11)); T[21] = any(t - x - 1 >= 0 and l[t - x:t].min() > h[t - x - 1] and h[t] < l[t - x:t].min() for x in range(1, 11))
        st = (c - s20) / atr; B[22], T[22] = st[t] <= -3 and not st[t - 1] <= -3, st[t] >= 3 and not st[t - 1] >= 3; B[23], T[23] = c[t - 1] < lo[t - 1] and c[t] >= lo[t], c[t - 1] > up[t - 1] and c[t] <= up[t]
        run = lambda g: next((x for x in range(N - 1) if not g * (c[t - x] - c[t - x - 1]) > 0), N - 1); B[24], T[24] = run(-1) == 5, run(1) == 5
        B[25] = c[t] > c[t - 1] < c[t - 2] < c[t - 3] < c[t - 4] and c[t - 1] <= .8 * c[t - 4]; T[25] = c[t] < c[t - 1] > c[t - 2] > c[t - 3] > c[t - 4] and c[t - 1] >= 1.25 * c[t - 4]
    b3, t3 = B[2] or B[4] or B[25], T[2] or T[4] or T[25]; i = np.searchsorted(sess, d[-1]); w0, w1 = sess[max(i - 5, 0)] + np.timedelta64(16 * 60, "m"), d[-1] + np.timedelta64(1240, "m"); near = lambda z: bool(((z > w0) & (z <= w1)).any()); B[26], T[26] = b3 and near(ev_all), t3 and near(ev_sup); m = bool(((rs >= d[max(t - 10, 0)]) & (rs <= d[-1])).any()); B[27], T[27] = b3 and m, t3 and m
    return float(sum(q(x) for x in B.values())), float(sum(q(x) for x in T.values()))
