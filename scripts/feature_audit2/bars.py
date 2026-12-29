"""My own daily-bar features of one stock at one evening, from raw prices and the split table. Every price stands on the scale of that evening. Research only."""
import numpy as np, pandas as pd

nan = np.nan


def chain(U, P, X, night):
    """the stock's days up to the night: U = its rows of the universe (date, sid), P = its price rows, X = its splits (eff, split_ratio = new shares for one old)"""
    u = U[U["date"] <= night].drop_duplicates("date", keep="last"); p = u[["date", "sid"]].merge(P, on=["date", "sid"], how="inner").sort_values("date")
    k = (p["raw_c"] / p["c"]).to_numpy(float); d = p["date"].to_numpy("datetime64[ns]"); f = np.ones(len(p))                          # raw prices, then only splits between the day and the night
    e = X[(X["eff"] <= night)].sort_values("eff"); seen = []
    for a, r in zip(e["eff"].to_numpy("datetime64[ns]"), e["split_ratio"].to_numpy(float)):
        if any(abs((a - b) / np.timedelta64(1, "D")) <= 4 and abs(np.log(r / q)) < .05 for b, q in seen):
            continue                                                                                                                    # the same split under two series
        seen.append((a, r)); f[d < a] /= r
    o, h, l, c = (p[x].to_numpy(float) * k * f for x in "ohlc"); v = p["v"].to_numpy(float) / k / f; tr = (p["n"].to_numpy(float) > 0) & (p["v"].to_numpy(float) > 0) & np.isfinite(c)
    return {"d": d, "o": o, "h": h, "l": l, "c": c, "v": v, "n": p["n"].to_numpy(float), "rc": p["raw_c"].to_numpy(float), "tr": tr, "sid": p["sid"].to_numpy(object), "usd": p["dv"].to_numpy(float)}


def wilder(x, n):
    """Wilder's mean: plain mean of the first n, then smoothed"""
    y = np.full(len(x), nan); i = np.flatnonzero(np.isfinite(x))
    if len(i) < n:
        return y
    s = i[0]; m = np.mean(x[s:s + n]); y[s + n - 1] = m
    for j in range(s + n, len(x)):
        m = (m * (n - 1) + x[j]) / n; y[j] = m
    return y


def rsi(c, n=14):
    d = np.diff(c, prepend=nan); g, s = wilder(np.where(np.isnan(d), nan, np.maximum(d, 0)), n), wilder(np.where(np.isnan(d), nan, np.maximum(-d, 0)), n)
    with np.errstate(all="ignore"):
        return np.where(g + s > 0, 100 * g / (g + s), 0.0) * np.where(np.isfinite(g), 1, nan)


def wsum(x, n):
    """Wilder's running sum as in his book"""
    y = np.full(len(x), nan); s = np.nansum(x[1:n]); 
    for j in range(n, len(x)):
        s = s - s / n + x[j]; y[j] = s
    return y


def adx(h, l, c, n=14):
    pc = np.roll(c, 1); pc[0] = nan; tr = np.nanmax([h - l, abs(h - pc), abs(l - pc)], 0); up = h - np.roll(h, 1); dn = np.roll(l, 1) - l; p = np.where((up > dn) & (up > 0), up, 0.0); m = np.where((dn > up) & (dn > 0), dn, 0.0); p[0] = m[0] = tr[0] = 0
    T, A, B = (wsum(x, n) for x in (tr, p, m))
    with np.errstate(all="ignore"):
        a, b = 100 * A / T, 100 * B / T; dx = np.where(a + b > 0, 100 * abs(a - b) / (a + b), 0.0) * np.where(np.isfinite(T), 1, nan)
    return wilder(dx, n)


def features(q, night, cal, shares, flo):
    """traded days only, unless the words say sessions"""
    out = {}; tr = q["tr"]; o, h, l, c, v, n, rc, usd = (q[k][tr] for k in ("o", "h", "l", "c", "v", "n", "rc", "usd")); d = q["d"][tr]; N = len(c)
    if N < 2:
        return out, {}
    night = np.datetime64(night, "ns"); gap = int((cal > d[-1]).sum() - (cal > night).sum()); info = {"bars": N, "gap": gap, "traded": bool(d[-1] == night)}
    pc = np.append(nan, c[:-1]); up = h / pc - 1; ret = c / pc - 1; last = c[-1]; t = N - 1; w = lambda x, k: x[-k:] if N >= k else np.full(0, nan)
    full = lambda k, f: f() if N >= k else nan; sess = cal[cal <= night]
    inlast = lambda k: d >= sess[max(len(sess) - k, 0)]                                                                                  # the days of the last k sessions
    out["maxup60"] = np.nanmax(up[inlast(60)]) if inlast(60).sum() else nan; out["n30_250"] = float((up[inlast(250)] >= .3 - 1e-9).sum())
    hi, lo = h[inlast(252)], l[inlast(252)]
    if len(hi):
        out["pos52"] = (last - lo.min()) / (hi.max() - lo.min()) if hi.max() > lo.min() else nan
    out["d_sma50"] = full(50, lambda: last / c[-50:].mean() - 1); out["rsi14"] = rsi(c)[-1]; out["ldv"] = np.log(max(usd[inlast(20)].sum() / 20, 1e3)); out["below1_30"] = (rc[inlast(30)] < 1).mean() if inlast(30).any() else nan
    dol = c * v
    out["dollar_trend"] = full(60, lambda: np.median(dol[-10:]) / np.median(dol[-60:]))
    # exhaustion marks
    k = 0
    for j in range(max(N - 10, 0), N):
        if j >= 10 and l[j] < l[j - 10:j].min() <= c[j]:
            k += 1
    out["xg_failed_lows10"] = full(20, lambda: float(k)); rg = (h - l) / c; out["xg_range_squeeze"] = full(20, lambda: rg[-5:].mean() / rg[-20:].mean() if rg[-20:].mean() > 0 else nan)
    out["xg_volume_climax"] = full(63, lambda: max(v[j] / v[j - 60:j].max() for j in (t - 2, t - 1, t)))
    wc = np.where(h > l, (h - c) / np.where(h > l, h - l, 1), .5); out["xg_weak_close3"] = full(3, lambda: wc[-3:].mean())
    ssr = l <= .9 * pc * (1 + 1e-6); out["ssr_active"] = float(ssr[-1]) if info["traded"] else 0.0; out["ssr_tomorrow"] = out["ssr_active"]; out["ssr_days20"] = full(21, lambda: float(ssr[-20:].sum()))
    # turnover: shares of the evening's own scale
    for k in (5, 20):
        out["turn%d_shares" % k] = full(k, lambda: v[-k:].sum() / shares) if shares > 0 else nan; out["turn%d_float" % k] = full(k, lambda: v[-k:].sum() / flo) if flo > 0 else nan
    if flo > 0:
        cs = np.cumsum(v[::-1]); z = np.flatnonzero(cs >= flo * (1 - 1e-9)); out["float_turn_sessions"] = float(min(z[0] + 1, 250)) if len(z) else (250.0 if N >= 250 else nan)
    r = round(rc[-1], 4); out["short_margin"] = max(2.5, r) / r if r < 5 else max(5., .3 * r) / r
    for k in (10, 20, 60):
        path = abs(np.diff(c[-k - 1:])).sum(); out["stair%d" % k] = full(k + 1, lambda: (last - c[-k - 1]) / path if path > 0 else 0.0)
    for k in (60, 250):
        H, L, V = h[-k:], l[-k:], v[-k:]; out["thin_air%d" % k] = full(k, lambda: (V * np.where(H > L, np.clip((H - last) / np.where(H > L, H - L, 1), 0, 1), H > last)).sum() / V.sum())
    out["ten_cent"] = float(r <= .1); k = 0
    while k < min(10, N) and round(rc[-1 - k], 4) <= .1:
        k += 1
    out["ten_cent_run"] = float(k); y = pd.Timestamp(night); yr = y.year - (y.month == 1); m = pd.DatetimeIndex(d).year.to_numpy() == yr; out["tax_gap"] = last / ((c * v)[m].sum() / v[m].sum()) - 1 if m.sum() >= 20 else nan; out["tax_window"] = 1. if y.month >= 11 else 2. if y.month == 1 else 0.
    out["volume_burst"] = full(25, lambda: float(max(v[j] / v[j - 20:j].mean() for j in range(t - 4, t + 1)) >= 5 and last / c[-6] - 1 >= .3 - 1e-6))
    # amendment 82: trend
    sm = lambda k, e=0: c[N - e - k:N - e].mean() if N - e >= k else nan
    def state(e):
        if N - e < 60:
            return None
        a, b, b0, x = sm(20, e), sm(50, e), sm(50, e + 10), c[N - 1 - e]; return 1 if x > a and x > b and a > b and b > b0 else -1 if x < a and x < b and a < b and b < b0 else 0
    s0 = state(0)
    if s0 is not None:
        k = 1
        while k < 250 and state(k) == s0:
            k += 1
        pcx = np.append(nan, c[:-1]); T = np.nanmax([h - l, abs(h - pcx), abs(l - pcx)], 0); T[0] = nan; atr = wilder(T, 14)[-1]
        out.update(r82_r1=float(s0 == 1), r82_r2=float(s0 == -1), r82_r3=float(k), r82_r5=100 * (sm(50) / sm(50, 10) - 1) / 10, r82_r6=(last - sm(20)) / atr if atr > 0 else nan, r82_r4=adx(h, l, c)[-1])
    out["r82_r7"] = rsi(c)[-1]
    for name, sign in (("r82_r10", -1), ("r82_r11", 1)):
        k = 0
        while k < 10 and k < N - 1 and sign * (c[-1 - k] - c[-2 - k]) > 0:
            k += 1
        out[name] = float(k)
    out["r82_r12"], out["r82_r13"] = full(20, lambda: last / l[-20:].min() - 1), full(20, lambda: last / h[-20:].max() - 1)
    # amendment 83: new highs and lows on closes
    for a, b, k in (("h83_h1", "h83_h4", 20), ("h83_h2", "h83_h5", 60), ("h83_h3", "h83_h6", 250)):
        if N >= k + 20:
            out[a] = float(sum(c[j] > c[j - k:j].max() for j in range(N - 20, N))); out[b] = float(sum(c[j] < c[j - k:j].min() for j in range(N - 20, N)))
    if N >= 251:
        out["h83_h7"], out["h83_h8"] = float(last > c[-251:-1].max()), float(last < c[-251:-1].min())
    if N >= 250:
        z = c[-250:]; out["h83_h11"], out["h83_h12"] = last / z.max() - 1, last / z.min() - 1; out["h83_h14"], out["h83_h15"] = float(np.argmax(z[::-1] == z.max())), float(np.argmax(z[::-1] == z.min()))
    # amendment 85: fading
    f3 = np.median(dol[-20:]) / np.median(dol[-80:-20]) if N >= 80 and np.median(dol[-80:-20]) > 0 else nan; lr = np.log(c / pc); f5c = lr[-20:].std(ddof=1) / lr[-60:].std(ddof=1) if N >= 61 and lr[-60:].std(ddof=1) > 0 else nan; out["f85_f3"], out["f85_f5c"] = f3, f5c
    j = np.flatnonzero(up[-250:] >= .5 - 1e-9); j = j[-1] + max(N - 250, 0) if len(j) else None; out["f85_f4a"] = 250. if j is None else float(t - j); out["f85_f4b"] = nan if j is None else 1 - last / h[j]
    out["f85_f5a"], out["f85_f5b"], out["f85_f5e"] = full(31, lambda: last / c[-31] - 1), full(31, lambda: float((ret[-30:] < 0).mean())), full(11, lambda: last / c[-11] - 1)
    # amendment 106: quiet, on ten sessions that all traded
    ten = d[-10:] if N >= 10 else d; ok10 = N >= 11 and info["traded"] and len(sess) >= 10 and (ten == sess[-10:]).all(); width, d3, d10 = (h[-10:].max() / l[-10:].min() - 1, last / c[-4] - 1, last / c[-11] - 1) if N >= 11 else (nan,) * 3
    quiet = ok10 and width <= .3 and abs(d3) <= .05 and abs(d10) <= .1; b50 = (d < sess[-3]) & (d >= sess[-53]) if len(sess) >= 53 else np.zeros(N, bool); has = b50.sum() >= 40; l3 = d >= sess[-3]
    if info["traded"]:
        out["q106_quiet"] = float(quiet); vr = np.median(v[l3]) / np.median(v[b50]) if has else nan; nr = np.median(n[l3]) / np.median(n[b50]) if has else nan; x, y = v[-10:][ret[-10:] > 0], v[-10:][ret[-10:] < 0]
        out["q106_p1_volume_up"], out["q106_p2_volume_dry"], out["q106_p5_trades_up"] = float(quiet and vr >= 1.5), float(quiet and vr <= .5), float(quiet and nr >= 1.5); out["q106_p3_up_volume"] = float(quiet and len(x) >= 3 and len(y) >= 3 and x.mean() >= 1.5 * y.mean())
    # clocks and marks of the new builds
    j = np.flatnonzero(up >= .3 - 1e-9); out["wave_days"] = float(min((sess > d[j[-1]]).sum(), 250)) if len(j) else nan; j = np.flatnonzero((up >= .3 - 1e-9) & (usd >= 50000)); out["wave_days_50k"] = float(min((sess > d[j[-1]]).sum(), 250)) if len(j) else nan
    sp = up >= .1 - 1e-9; a10, a60 = inlast(10), inlast(60) & ~inlast(10); out["spark_excess"] = float(sp[a10].sum() - sp[a60].sum() / 5) if N >= 60 else nan; out["spark_conversion"] = (float((up[inlast(250)] >= .3 - 1e-9).sum()) + 1) / (float(sp[inlast(250)].sum()) + 4)
    m = a10 & sp & (up < .3 - 1e-9); out["spark_door"] = last / h[m].max() - 1 if m.any() else nan
    out["pt_sub_dollar"] = float(rc[-1] < 1); out["first_volume3"] = nan
    return out, info


# ------------------------------------------------------------------ the stage machine of amendment 84, from its text
def stages(h, l, c, v):
    """phase, stage, bars in each, bars since the last confirmed turn, leg: at the last bar. One chain, no change of series inside it"""
    N = len(c); md = lambda a: float(np.median(a)); sma = lambda k: np.array([c[max(0, i - k + 1):i + 1].mean() if i >= k - 1 else nan for i in range(N)]); s20, s50, s5 = sma(20), sma(50), sma(5); pc = np.append(nan, c[:-1])
    T = np.nanmax([h - l, abs(h - pc), abs(l - pc)], 0); T[0] = nan; atr = wilder(T, 14); lab = np.zeros(N, int) + 9
    for i in range(59, N):
        lab[i] = 1 if c[i] > s20[i] and c[i] > s50[i] and s20[i] > s50[i] and s50[i] > s50[i - 10] else -1 if c[i] < s20[i] and c[i] < s50[i] and s20[i] < s50[i] and s50[i] < s50[i - 10] else 0
    va = np.array([v[i - 20:i].mean() if i >= 20 else nan for i in range(N)]); r = lambda k: np.append(np.full(min(k, N), nan), c[k:] / c[:-k] - 1 if N > k else []); r5, r10, r20 = r(5), r(10), r(20)
    rn = np.array([c[i - 19:i + 1].max() / c[i - 19:i + 1].min() - 1 if i >= 19 else nan for i in range(N)])
    with np.errstate(all="ignore"):
        vr = v / va; stretch = (c - s20) / atr
    def BC(i):
        if i < 269:
            return False
        return c[i] / c[i - 249:i + 1].min() - 1 <= .25 and rn[i] <= md(rn[i - 250:i]) and .5 <= v[i - 19:i + 1].mean() / v[i - 79:i - 19].mean() <= 1.5
    bc = np.array([BC(i) for i in range(N)]); g1 = np.array([i >= 60 and c[i] < c[i - 60:i].min() and v[i] >= 3 * va[i] for i in range(N)]); g2 = np.array([i >= 8 and r5[i] <= -.3 and all(c[j] < s5[j] for j in range(i - 4, i + 1)) for i in range(N)]) & ~g1
    eu = np.array([i >= 24 and r20[i] >= 1 and vr[i - 4:i + 1].max() >= 3 and stretch[i] >= 3 for i in range(N)]); fo = np.array([i >= 24 and r20[i] >= .5 and vr[i - 4:i + 1].max() >= 2 for i in range(N)]) & ~eu; side = np.array([i >= 59 and (lab[i - 59:i + 1] == 0).all() for i in range(N)]); col = r10 <= -.25
    ph, st = "N", 0; H = [];  hiI = loI = 0; leg = 0; piv = None; mem = {}; watch = None; lastP = None; prev_st = 0; confirmed = None
    def enter_D(i, stage):
        nonlocal ph, st, watch
        ph = "D"; mem.update(lastPk=lastP, bounce=False, dlo=c[i], dloi=i, dset=i); watch = None; return stage
    d7 = lambda i: 13 if col[i] else 15
    def start_U(q, i, mlo):
        nonlocal ph, watch
        ph = "U"; z = c[q:i + 1]; mem.update(mlo=mlo, sw=mlo, CP=z.max(), cpi=i, cset=i, npb=0, pb=False, eu=False); watch = None; return 2
    for i in range(N):
        PK = TR = None
        if i == 0:
            pass
        elif leg == 0:
            if c[i] <= .8 * c[hiI]:
                PK = hiI; leg = -1; loI = hiI + int(np.argmin(c[hiI:i + 1])); 
            elif c[i] >= 1.25 * c[loI]:
                TR = loI; leg = 1; hiI = loI + int(np.argmax(c[loI:i + 1]))
            else:
                hiI = i if c[i] > c[hiI] else hiI; loI = i if c[i] < c[loI] else loI
        elif leg == 1:
            if c[i] > c[hiI]:
                hiI = i
            elif c[i] <= .8 * c[hiI]:
                PK = hiI; leg = -1; loI = hiI + int(np.argmin(c[hiI:i + 1]))
        else:
            if c[i] < c[loI]:
                loI = i
            elif c[i] >= 1.25 * c[loI]:
                TR = loI; leg = 1; hiI = loI + int(np.argmax(c[loI:i + 1]))
        if PK is not None or TR is not None:
            confirmed = i
        if PK is not None:
            lastP = c[PK]
        cyc = TR is not None and c[TR] <= 1.1 * c[max(0, TR - 249):TR + 1].min(); before = ph; new = None; cpold = mem.get("CP")
        if ph in "UT" and c[i] > mem["CP"]:
            mem["CP"] = c[i]; mem["cpi"] = i
        if ph == "D" and c[i] < mem["dlo"]:
            mem["dlo"] = c[i]; mem["dloi"] = i
        blo = mem.get("blo"); 
        if ph == "B":
            mem["blo"] = min(blo, c[i])
        if TR is not None and ph == "U":
            mem["sw"] = c[TR]
        if TR is not None and ph == "T":
            mem["tlo"] = c[TR] if mem.get("tlo") is None else min(mem["tlo"], c[TR])
        if PK is not None and ph == "D":
            mem["lastPk"] = c[PK]
        oldcp = lambda: i - mem["cset"] >= 60 and mem["cpi"] < i - 59; olddl = lambda: i - mem["dset"] >= 60 and mem["dloi"] < i - 59
        if g1[i] or g2[i]:
            s_ = 16 if g1[i] else 17
            if ph == "D":
                mem.update(lastPk=lastP, bounce=False); new = s_
            else:
                new = enter_D(i, s_)
        elif ph == "N":
            if cyc:
                new = start_U(TR, i, c[TR])
            elif PK is not None and lab[i] == -1:
                new = enter_D(i, d7(i))
            elif i >= 9 and bc[i - 9:i + 1].all():
                ph = "B"; mem["blo"] = c[i]; new = 1
            else:
                new = 0
        elif ph == "B":
            if cyc:
                new = start_U(TR, i, c[TR])
            elif c[i] < .85 * blo:
                new = enter_D(i, d7(i))
            else:
                new = 1
        elif ph == "U":
            if c[i] <= .5 * mem["CP"]:
                new = enter_D(i, d7(i))
            if new is None and watch:
                if c[i] > watch[1] and i <= watch[0] + 5:
                    new = 5; watch = None
                elif i == watch[0] + 5:
                    new = enter_D(i, d7(i))
            elif new is None and mem["pb"] and c[i] < mem["swpb"]:
                watch = (i, mem["swpb"])
            if new is None and PK is not None:
                if mem["CP"] / mem["mlo"] >= 2 or mem["eu"]:
                    ph = "T"; watch = None; mem["tlo"] = None; new = 10 if c[PK] == mem["CP"] else 11
                else:
                    mem["npb"] += 1; mem["pb"] = True; mem["pbref"] = c[PK]; mem["swpb"] = mem["sw"]; new = 3 if mem["npb"] == 1 else 6
            if new is None and mem["pb"] and c[i] > mem["pbref"]:
                mem["pb"] = False; new = 4 if mem["npb"] == 1 else 7
            if new is None and side[i] and oldcp():
                ph = "N"; watch = None; new = 0
            if new is None and not mem["pb"] and eu[i]:
                new = 9; mem["eu"] = True
            if new is None and not mem["pb"] and fo[i]:
                new = 8
            if new is None:
                new = (3 if mem["npb"] == 1 else 6) if mem["pb"] else (2 if mem["npb"] == 0 else 4 if mem["npb"] == 1 else 7)
        elif ph == "T":
            if c[i] <= .5 * mem["CP"] or (mem.get("tlo") is not None and c[i] < mem["tlo"]):
                new = enter_D(i, d7(i))
            if new is None and watch:
                if c[i] < watch[1] and i <= watch[0] + 5:
                    new = 12; watch = None; mem["back"] = st
                elif i == watch[0] + 5:
                    ph = "U"; watch = None; mem.update(pb=False, npb=max(mem["npb"], 2)); new = 7
            elif new is None and c[i] > cpold:
                watch = (i, cpold)
            if new is None and PK is not None and c[PK] < mem["CP"]:
                new = 11
            if new is None and side[i] and oldcp():
                ph = "N"; watch = None; new = 0
            if new is None:
                new = mem["back"] if st == 12 else st
        else:
            if cyc:
                new = start_U(TR, i, c[TR])
            elif TR is not None:
                mem.update(bounce=True, bt=TR); new = 14
            elif mem["bounce"] and mem["lastPk"] is not None and c[i] > mem["lastPk"]:
                new = start_U(mem["bt"], i, c[mem["bt"]])
            elif PK is not None:
                mem["bounce"] = False; new = 15
            elif i >= 9 and bc[i - 9:i + 1].all() and not mem["bounce"]:
                ph = "B"; mem["blo"] = c[i]; new = 1
            elif side[i] and olddl():
                ph = "N"; new = 0
            else:
                new = 14 if mem["bounce"] else d7(i)
        st = new; H.append((ph, st, confirmed, leg))
    a = [x[0] for x in H]; b = [x[1] for x in H]; k = 1
    while k < N and a[-1 - k] == a[-1]:
        k += 1
    j = 1
    while j < N and b[-1 - j] == b[-1]:
        j += 1
    out = {"s84_s1_" + x.lower(): float(a[-1] == x) for x in "NBUTD"}; out.update({"s84_s2_s%02d" % x: float(b[-1] == x) for x in range(18)}); out.update(s84_s3=float(min(j, 250)), s84_s4=float(min(k, 250)), s84_s5=nan if H[-1][2] is None else float(min(N - 1 - H[-1][2], 250)), s84_s6=float(H[-1][3])); return out
