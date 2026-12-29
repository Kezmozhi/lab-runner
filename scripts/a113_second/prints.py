"""Second program, amendment 113, part 2: everything that comes from the five-minute bars: touches, starts, sparks, the evening. From amendment 111 section 1 and amendment 113 sections 2.2 and 2.3. Research only, not trading advice.
Times are minutes since 1970 (New York wall clock). Prices in whole hundredths of a cent."""
import numpy as np, pandas as pd, pyarrow.parquet as pq

DAY, FOUR, NINE25, TWENTY, LATE = 1440, 240, 565, 1200, 1240
cents = lambda x: np.rint(np.asarray(x, float) * 1e4)


def odd(day, high, usd, alone, other=None):
    """marks the odd prints: a day's highest bar that stands 1.2 times above the next one with under $2,500 in it; three rounds. alone: per day, what a single bar is held against; other: per day, a price that counts like one more bar"""
    out = np.zeros(len(day), bool); left = np.arange(len(day))
    for _ in range(3):
        if not len(left):
            break
        o = left[np.lexsort((-high[left], day[left]))]; d = day[o]; a = np.flatnonzero(np.append(True, d[1:] != d[:-1])); size = np.diff(np.append(a, len(o))); t = o[a]; two = size > 1
        nxt = alone[day[t]].astype(float).copy(); nxt[two] = high[o[a[two] + 1]]
        if other is not None:
            nxt = np.fmax(nxt, other[day[t]])
        with np.errstate(all="ignore"):
            bad = (usd[t] < 2500) & (high[t] >= 1.2 * nxt * (1 - 1e-12))
        out[t[bad]] = True; left = np.setdiff1d(o[np.isin(d, day[t[bad]])], t[bad])
    return out


def month(path, codes, days, raw_close, prev_close, until=None):
    """the bars of one file of the account's stocks. codes: {stock: number}; days: sorted array (number * 100000 + day) of the daily table; raw_close, prev_close beside it.
    Returns the bars from 4:00 to 20:00 that count for a target, the price before 9:25 by stock and day, and the days that can be used"""
    T = pq.read_table(path, columns=["stock_id", "symbol", "ts", "o", "h", "c", "v", "vw"])
    s = T["stock_id"].combine_chunks().dictionary_encode(); y = T["symbol"].combine_chunks().dictionary_encode()
    num = np.array([codes.get(str(x), -1) for x in s.dictionary.to_pylist()] + [-1]); si = s.indices.to_numpy(zero_copy_only=False); stock = num[np.nan_to_num(si, nan=-1).astype(int)]; sy = np.array([str(x).upper() for x in y.dictionary.to_pylist()]); rank = np.unique(sy, return_inverse=True)[1]; sym = rank[y.indices.to_numpy(zero_copy_only=False).astype(int)]
    ts = T["ts"].combine_chunks().cast("timestamp[s]").cast("int64").to_numpy() // 60; keep = stock >= 0
    if until is not None:
        keep &= ts < until
    f = lambda c: T[c].to_numpy().astype(float)[keep]
    stock, sym, ts, op, h, c, v, vw = stock[keep], sym[keep], ts[keep], f("o"), f("h"), f("c"), f("v"), f("vw"); del T
    d, m = ts // DAY, ts % DAY; key = stock.astype(np.int64) * 100000 + d
    # one symbol a stock and day: the one with most bars, equal ones by name
    o = np.lexsort((ts, sym, key)); K2 = key[o] * 100000 + sym[o]; first = np.append(True, K2[1:] != K2[:-1]) | np.append(True, ts[o][1:] != ts[o][:-1]); o = o[first]; K2 = K2[first]
    u, n = np.unique(K2, return_counts=True); ku = u // 100000; p = np.lexsort((u, -n, ku)); best = u[p[np.append(True, ku[p][1:] != ku[p][:-1])]]; o = o[np.isin(K2, best)]
    key, ts, m, op, h, c, v, vw = key[o], ts[o], m[o], op[o], h[o], c[o], v[o], vw[o]; usd = v * vw
    uk, row = np.unique(key, return_inverse=True); at = np.searchsorted(days, uk); there = (at < len(days)) & (days[np.minimum(at, len(days) - 1)] == uk); pick = lambda x: np.where(there, x[np.minimum(at, len(days) - 1)], np.nan); close, prev = pick(raw_close), pick(prev_close)
    half = np.isin(uk % 100000, [int(np.datetime64(x, "D").astype(int)) for x in ("2023-11-24", "2024-07-03", "2024-11-29", "2024-12-24")]); end = np.where(half, 780, 960)[row]
    reg = (m >= 570) & (m < end); last = np.full(len(uk), np.nan); last[row[reg]] = c[reg]; start = np.full(len(uk), np.nan); start[row[::-1]] = op[::-1]
    with np.errstate(all="ignore"):
        off = np.abs(np.log(last / close)) > np.log(1.5)
    awake = (m >= FOUR) & (m < TWENTY); o_ = np.zeros(len(m), bool); o_[awake] = odd(row[awake], h[awake], usd[awake], np.where(np.isfinite(close), close, start)); good = awake & ~o_ & ~off[row]
    usable = uk[~off & (np.bincount(row[awake], minlength=len(uk)) > 0)]
    e = awake & (m < NINE25); w = np.flatnonzero(e); w = w[~odd(row[w], h[w], usd[w], prev, prev)]; before = np.full(len(uk), np.nan); before[row[w]] = c[w]; ok = np.isfinite(before)
    g = np.flatnonzero(good)
    return {"stock": (key[g] // 100000).astype(np.int32), "t": ts[g], "h": cents(h[g]), "c": c[g], "vw": cents(vw[g]), "usd": usd[g], "v": v[g]}, (uk[ok], before[ok]), usable


class Tape:
    """the bars of one stock, in time"""
    def __init__(self, t, h, c, vw, usd, v, cal_days, splits):
        self.t, self.h, self.c, self.vw, self.usd, self.v, self.cal, self.splits = t, h, c, vw, usd, v, cal_days, splits          # splits: [(day, new price over old price)]

    def factor(self, a, b, after):
        """the shift of a line at the bars a to b, for splits after the day `after`"""
        f = np.ones(b - a)
        for d, r in self.splits:
            if d > after:
                f[self.t[a:b] >= d * DAY] *= r
        return f

    def row(self, night, i, price, close_day, close):
        """one list row. i: the number of its list day; price at list time; close and its day. Returns T, K, F (minutes, -1 when there is none) and whether the stock stood at the line at 20:40"""
        w = i + 1 if night else i; d0 = self.cal[i]; at = d0 * DAY + (LATE if night else NINE25); end = self.cal[w + 4] * DAY + TWENTY
        a, b = np.searchsorted(self.t, [self.cal[w] * DAY if night else at, end]); p = cents(price); f = self.factor(a, b, d0); line = np.round(p * f * 130, 6); T = K = F = -1
        up, paid = 100 * self.h[a:b] >= line, 100 * self.vw[a:b] >= line; money = np.cumsum(np.where(paid, self.usd[a:b], 0.0)); stood = False
        if up.any() and money[-1] >= 10000:
            j = int(up.argmax()); T = int(self.t[a + j]); k = max(j, int(np.searchsorted(money, 10000))); K = int(self.t[a + k]) + 5
        if night:
            e0, e1 = np.searchsorted(self.t, [d0 * DAY + FOUR, at]); stood = bool(e1 > e0 and 100 * cents(self.c[e1 - 1]) >= p * 130)
        if close > 0:
            z = close_day * DAY + (780 if close_day in HALF else 960) + 5; a, b = np.searchsorted(self.t, [z, end]); f = self.factor(a, b, close_day); hit = 100 * self.h[a:b] >= np.round(cents(close) * f * 110, 6)
            if hit.any():
                F = int(self.t[a + int(hit.argmax())])
        return T, K, F, stood


HALF = {int(np.datetime64(x, "D").astype(int)) for x in ("2023-11-24", "2024-07-03", "2024-11-29", "2024-12-24")}


def evening(tape, d, close):
    """the last price of the evening (16:05 to 20:00; 13:05 on a half day) over the close, less 1"""
    a, b = np.searchsorted(tape.t, [d * DAY + (780 if d in HALF else 960) + 5, d * DAY + TWENTY]); k = np.flatnonzero(tape.v[a:b] > 0) if b > a else []
    return tape.c[a + k[-1]] / close - 1 if len(k) and close > 0 else np.nan


def state(i, spark, seen, done, cal, back=20, near=10, w0=0):
    """touch_ago, cooled, sparks10, spark_ago of the evening of session i, from what was known at 20:40. spark, seen: per session; done: the sorted moments at which touches were complete"""
    now = cal[i] * DAY + LATE; k = np.searchsorted(done, now, side="right"); ago = cool = np.nan
    if k:
        s = int(np.searchsorted(cal, (done[k - 1] - 5) // DAY)); a = i - s
        if a <= back:
            ago, cool = float(a), float((~spark[s + 1:i + 1] & seen[s + 1:i + 1]).any())
    z = spark[max(i - near + 1, 0):i + 1]; n = float(z.sum()) if i - near + 1 >= w0 and seen[max(i - near + 1, 0):i + 1].any() else np.nan
    j = np.flatnonzero(spark[max(i - back + 1, 0):i + 1]); return ago, cool, n, float(len(spark[max(i - back + 1, 0):i + 1]) - 1 - j[-1]) if len(j) else np.nan
