"""Second program, amendment 113, part 2: every stock-evening and stock-morning of the account made again from raw files, 2 January 2024 to 30 June 2025. Research only, not trading advice."""
import multiprocessing as mp, os
import numpy as np, pandas as pd
import prints as B, raw as R

FROM, UNTIL = np.datetime64("2023-12-29"), np.datetime64("2025-06-30")
num = lambda d: np.asarray(d, "datetime64[D]").astype(np.int64)
G = {}


def one_split(rec, cal):
    """records of one stock [(day number, new price over old price)]: the same split under two series, or on neighbouring sessions, counts once; records that contradict one another are no split. Returns (splits, doubtful days)"""
    good, bad, rec = [], [], sorted(set(rec)); i = 0
    while i < len(rec):
        j = i
        while j + 1 < len(rec) and np.searchsorted(cal, rec[j + 1][0]) - np.searchsorted(cal, rec[j][0]) <= 1:
            j += 1
        g = rec[i:j + 1]; r = [x[1] for x in g]
        if max(r) <= min(r) * 1.001 * (1 + 1e-12):
            good.append((g[0][0] if r[0] > 1 else g[-1][0], r[0]))
        else:
            bad += [x[0] for x in g]
        i = j + 1
    return good, bad


def daily(P, acc, L, cal):
    """one line a stock and session: raw close, the last traded close before (at most 5 sessions old) on that day's share scale, traded, jump (a split that nobody recorded). The series of a day is that of the account's line, else of the last common line"""
    stocks = set(acc["stock_id"]); l = L.loc[L["stock_id"].isin(stocks), ["stock_id", "sid", "date"]].merge(acc[["stock_id", "date", "sid"]].rename(columns={"sid": "own"}), on=["stock_id", "date"], how="left")
    x = P[P["date"] >= pd.Timestamp("2023-06-01")].copy(); x["i"] = np.searchsorted(cal, num(x["date"])); x["traded"] = (x["n"] > 0) & (x["v"] > 0); x["scale"] = x["raw_c"] / x["c"]
    t = x[x["traded"]].copy(); g = t.groupby("sid", sort=False); near = t["i"] - g["i"].shift(1) <= 5; t["prev"] = (g["c"].shift(1) * t["scale"]).where(near)
    med = {k: g[k].transform(lambda s: s.shift(1).rolling(5, min_periods=3).median()) for k in ("n", "dv")}
    with np.errstate(all="ignore"):
        t["jump"] = near & (np.abs(np.log(t["scale"] / g["scale"].shift(1))) <= np.log(1.02)) & (t["raw_c"] >= 1.8 * t["prev"]) & (t["n"] < 2 * med["n"]) & (t["dv"] < 5 * med["dv"])
    x = x.merge(t[["sid", "date", "prev", "jump"]], on=["sid", "date"], how="left"); f = x.sort_values(["sid", "date"]); q = f["traded"]; lc, ls, li = (f[c].where(q).groupby(f["sid"]).ffill() for c in ("raw_c", "scale", "i")); f["prev"] = np.where(q, f["prev"], np.where(f["i"] - li <= 5, lc * np.where(f["scale"] > 0, f["scale"] / ls, 1.0), np.nan))
    d = l.merge(f[["sid", "date", "raw_c", "prev", "traded", "jump", "fac"]], on=["sid", "date"], how="inner"); d["mine"] = d["sid"] == d["own"]
    return d.sort_values(["stock_id", "date", "mine", "sid"]).drop_duplicates(["stock_id", "date"], keep="last").assign(jump=lambda z: z["jump"].eq(True)).reset_index(drop=True)


def tapes(box, codes, D, first, last, until=None, drop=True):
    key = D["code"].to_numpy(np.int64) * 100000 + num(D["date"]); o = np.argsort(key); key, rc, pv = key[o], D["raw_c"].to_numpy(float)[o], D["prev"].to_numpy(float)[o]; part, early, use = [], [], []
    for p in R.bars_paths(first, last):
        a, b, c = B.month(box.get(p), codes, key, rc, pv, until); part.append(a); early.append(b); use.append(c)
        if drop:
            box.drop(p)
    b = {k: np.concatenate([x[k] for x in part]) for k in part[0]}; o = np.lexsort((b["t"], b["stock"])); b = {k: v[o] for k, v in b.items()}
    return b, (np.concatenate([x[0] for x in early]), np.concatenate([x[1] for x in early])), np.unique(np.concatenate(use))


def stock_job(k):
    """all rows of one stock"""
    cal, b, D, S = G["cal"], G["bars"], G["daily"].get(k), G["splits"]; at = G["cut"]; a, z = at[k], at[k + 1]; good, bad = S.get(k, ([], []))
    tape = B.Tape(*(b[c][a:z] for c in ("t", "h", "c", "vw", "usd", "v")), cal, good); n = len(cal); close, prev, traded, jump, usable, before = (np.full(n, np.nan) for _ in range(6)); i = D["i"]
    close[i], prev[i], traded[i], jump[i] = D["raw_c"], D["prev"], D["traded"], D["jump"]; traded, jump = traded == 1, jump == 1; u = G["usable"].get(k, ()); usable = np.zeros(n, bool); usable[u] = True
    for x, y in G["before"].get(k, ()):
        before[x] = y
    # sparks: a print 10% above the close before, the evening before it included
    spark, seen = np.zeros(n, bool), ~(traded & ~usable); hs = tape.h
    for s in range(1, n):
        pc = close[s - 1] if traded[s - 1] or np.isfinite(close[s - 1]) else np.nan
        x0, x1, x2 = np.searchsorted(tape.t, [cal[s - 1] * B.DAY + (780 if cal[s - 1] in B.HALF else 960) + 5, cal[s] * B.DAY, cal[s] * B.DAY + B.TWENTY])
        if np.isfinite(pc) and x1 > x0 and 100 * hs[x0:x1].max() >= B.cents(pc) * 110:
            spark[s] = True
        q = prev[s] if np.isfinite(prev[s]) else pc
        if np.isfinite(q) and x2 > x1 and 100 * hs[x1:x2].max() >= B.cents(q) * 110:
            spark[s] = True
    out, done = [], []
    for i, c in zip(G["nights"][k], G["closes"][k]):
        for night in (True, False):
            j = i if night else i + 1
            if j >= n or cal[j] < G["row0"]:
                continue
            w = j + 1 if night else j; blind = not night and traded[j] and not usable[j]; p = c if night else (before[j] if np.isfinite(before[j]) and not blind else prev[j] if np.isfinite(prev[j]) else c)
            if w + 4 >= n:
                h = n - 1 - w                                                     # the window runs past the last known day: only what was already complete counts, for the state
                if h < 0 or not p > 0:
                    continue
                tape.cal = np.append(cal, cal[-1] + 1 + np.arange(5)); T, K, F, st = tape.row(night, j, p, cal[i], c); tape.cal = cal; closed = False
            elif not p > 0:
                out.append((k, night, j, p, -1, -1, -1, False, np.nan, True, 0, False)); continue
            else:
                T, K, F, st = tape.row(night, j, p, cal[i], c); closed = True
            if K >= 0 and not blind and not (night and st):
                done.append(K)
            if closed:
                lost = int((~seen[w:w + 5]).sum()); js = jump[w:w + 5].copy()
                if not night and p >= 1.8 * c:
                    js[0] = False
                odd = js.any() or any(cal[j] < d <= cal[w + 4] for d in bad); y = np.nan if odd or blind else 1.0 if T >= 0 else np.nan if lost else 0.0
                out.append((k, night, j, p, *((-1, -1, -1) if odd or blind else (T, K, F)), st, y, False, lost, bool(odd or blind)))
    done = np.sort(np.array(done, np.int64)); st = [(k, i, B.evening(tape, cal[i], c), *B.state(i, spark, seen, done, cal, w0=G["w0"])) for i, c in zip(G["nights"][k], G["closes"][k])]
    return out, st


def everything(P, acc, L, X, cal, bars, early, usable, codes, D, workers=4, row0=None):
    """(rows with T K F and the class of the outcome, states)"""
    n = len(codes); G.update(cal=cal, bars=bars, cut=np.searchsorted(bars["stock"], np.arange(n + 1)), row0=num("2024-01-02") if row0 is None else row0, w0=int(np.searchsorted(cal, num("2024-01-02"))))
    usable = usable[np.isin(usable % 100000, cal)]; ok = np.isin(early[0] % 100000, cal); early = (early[0][ok], early[1][ok])
    at = lambda key: (key // 100000, np.searchsorted(cal, key % 100000)); group = lambda k, v: {int(a): v[s] for a, s in pd.Series(np.arange(len(k))).groupby(k).indices.items()}
    a, i = at(usable); G["usable"] = group(a, i); a, i = at(early[0]); G["before"] = group(a, np.array(list(zip(i.tolist(), early[1].tolist())), dtype=[("i", int), ("p", float)]))
    D = D.assign(i=np.searchsorted(cal, num(D["date"]))); G["daily"] = {int(k): {c: g[c].to_numpy() for c in ("i", "raw_c", "prev", "traded", "jump")} for k, g in D.groupby("code")}
    s = X.merge(acc[["sid", "stock_id"]].drop_duplicates(), on="sid"); rec = {}
    for st, e, r in zip(s["stock_id"], num(s["eff"]), s["split_ratio"]):
        rec.setdefault(codes[st], []).append((int(e), 1 / float(r)))
    G["splits"] = {k: one_split(v, cal) for k, v in rec.items()}
    c = acc["stock_id"].map(codes).to_numpy(); i = np.searchsorted(cal, num(acc["date"])); cl = acc["close"].to_numpy(float); G["nights"], G["closes"] = group(c, i), group(c, cl); todo = sorted(G["nights"])
    with mp.get_context("fork").Pool(workers) as pool:
        got = pool.map(stock_job, todo, chunksize=40)
    rows = pd.DataFrame([r for o, _ in got for r in o], columns=["code", "night_line", "i", "price", "T", "K", "F", "stood", "touch30", "no_price", "lost", "odd"]); states = pd.DataFrame([r for _, s_ in got for r in s_], columns=["code", "i"] + R.STATE)
    return rows, states


def world(box, until, first_month="2023-12", workers=4, cut=None, drop=True):
    P, acc, L, X = R.load(box, until); cal = num(R.sessions(P)); X = X[num(X["eff"]) <= num(until)]; acc = acc[np.isin(num(acc["date"]), cal) & (num(acc["date"]) >= num(FROM))].reset_index(drop=True)
    codes = {s: k for k, s in enumerate(sorted(set(acc["stock_id"])))}; D = daily(P, acc, L, cal); D = D[np.isin(num(D["date"]), cal)].reset_index(drop=True); D["code"] = D["stock_id"].map(codes)
    b, early, usable = tapes(box, codes, D, first_month, str(until)[:7], cut, drop); rows, st = everything(P, acc, L, X, cal, b, early, usable, codes, D, workers)
    acc = acc.assign(code=acc["stock_id"].map(codes), i=np.searchsorted(cal, num(acc["date"])))
    return P, acc, L, X, cal, D, rows, st


def with_inputs(P, acc, st):
    a = acc.reset_index(drop=True); x = R.daily_inputs(P, a); return pd.concat([a[["stock_id", "sid", "date", "code", "i", "close", "mcap", "shares", "shares_age", "shares_src"]], x], axis=1).merge(st, on=["code", "i"], how="left")
