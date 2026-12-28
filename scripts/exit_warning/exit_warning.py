"""Heavy volume with a stuck price after a run, and a filed share sale, as exit warnings: the count of RULES.md. Research only, not trading advice.
Reads stored rows of 2 Oct 2023 to 31 Dec 2025 once and stores one table of totals in the private archive. Public print: one word."""
import hashlib, json, os, sys, tempfile
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO, RESULT = "Kemo2026/microcap-research-archive", "exit_warning_v1/result.json"
D = pd.Timestamp
READ_FROM, END = D("2023-08-01"), D("2026-01-01")                                     # nothing from END on is ever loaded
PERIODS = {"development": (D("2023-10-02"), D("2025-05-30")), "late": (D("2025-07-01"), D("2025-12-31"))}      # days of a touch and of a sign; June 2025 is read only as the tail of May's windows
QUARTERS = ["2023Q4", "2024Q1", "2024Q2", "2024Q3", "2024Q4", "2025Q1", "2025Q2", "2025Q3", "2025Q4"]
BAR_MONTHS = [str(p) for p in pd.period_range("2023-09", "2025-12", freq="M")]
HALF_DAYS = pd.to_datetime(["2023-11-24", "2024-07-03", "2024-11-29", "2024-12-24", "2025-07-03", "2025-11-28", "2025-12-24"])
RUN, USD, SPAN, FALL, RISE = 1.30, 10_000.0, 5, 0.70, 1.30
HEAVY, STUCK, OUT_USD = 0.5, 0.05, 100_000.0                                          # the sign, fixed before any number: at least half the volume of the run's own session 0, the close within 5%
FIRST_DRAFT = 5.0                                                                     # beside: volume against the 20 sessions before the run, like stocks without the day's range
NORMAL, NORMAL_MIN, PRICE_USD = 20, 10, 2000.0
SMALL, CAP, CAP_BANDS, GAIN_BANDS, PEAK_BANDS, RANGE_BANDS = 60e6, 300e6, [15e6, 60e6], [1.10, 1.40], [1.5, 2.0], [0.10, 0.20, 0.40]
LINE, LOW, GOOD_QUARTERS, CASES, STOCKS, QUARTER_CASES = 1.3, 1.1, 6, 500, 200, 30
DRAWS, SEED, FEW_ROWS, FEW_STOCKS = 2000, 20261228, 10, 5
KNOWN_DAYS, SLOTS, OPEN = 500, 192, 66                                                # five-minute slots from 4:00; 9:30 is slot 66
SALE_TYPES = {"offering_priced", "offering_closed", "registered_direct", "private_placement", "warrant_inducement"}
SALES, APART = ("prospectus", "agreement", "unregistered", "foreign"), ("programme", "unclear")
FORMS = ["424B1", "424B3", "424B4", "424B5", "424B7", "8-K", "6-K"]
S1, S2 = "v11r/stage1/", "v11r/stage2/"
FILES = {"prices": S1 + "prices_daily.parquet", "universe": S1 + "universe_daily.parquet", "fixes": S1 + "price_fixes.parquet", "halts": S1 + "records/halts.parquet", "filings": S1 + "records/filings.parquet",
         "releases": S1 + "records/releases.parquet", "eightk": S1 + "records/eightk.parquet", "signals": S2 + "signals.parquet", "wording": S2 + "_text_hits_v3_v12.parquet", "bars": "full_real/intraday5m/%s.parquet"}


class Stop(RuntimeError):
    """its text is one word, fit for the public log"""


def shifted(x, k=1):
    """the matrix k sessions earlier"""
    y = np.full_like(x, np.nan); y[:, k:] = x[:, :x.shape[1] - k]; return y


def carried(x, more):
    """the last known value: the day's own or that of the `more` sessions before"""
    return pd.DataFrame(x.T).ffill(limit=more).to_numpy().T


def rolled(x, n, least, how):
    return getattr(pd.DataFrame(x.T).rolling(n, min_periods=least), how)().to_numpy().T


def ticker(s):
    return s.astype(str).str.strip().str.replace(r"~.*$", "", regex=True).str.replace("-", ".", regex=False).str.upper()


def minutes(n):
    return pd.to_timedelta(np.asarray(n, "int64"), unit="m")


# ---------------------------------------------------------------- the daily table as matrices: series by session
def panel(P, U, F, H, min_priced=300):
    """P prices, U universe, F marked breaks, H halts. Prices and volume stand on one share scale per series, so a split inside a window changes neither a ratio of prices nor one of volumes"""
    P = P.assign(date=pd.to_datetime(P["date"]).astype("datetime64[ns]"), traded=P["traded"].fillna(False).astype(bool) & (P["v"] > 0) & (P["n"] > 0))
    U = U.assign(date=pd.to_datetime(U["date"]).astype("datetime64[ns]"))
    for x in (P, U):
        if x["date"].max() >= END:
            raise Stop("A_DAY_OF_2026")
    n = P.loc[P["traded"], "date"].value_counts(); cal = pd.DatetimeIndex(np.sort(n.index[n >= min_priced])).astype("datetime64[ns]")
    U = U[U["stock_id"].notna() & ~U["is_dup"].fillna(False).astype(bool) & (U["sec_type"].astype(str) == "common")].drop_duplicates(["sid", "date"], keep="last")
    U = U.assign(sid=U["sid"].astype(str), t=cal.get_indexer(U["date"])); U = U[U["t"] >= 0]
    sids = pd.Index(np.sort(U["sid"].unique())); stocks = pd.Index(np.sort(U["stock_id"].astype(str).unique())); shape = (len(sids), len(cal))
    P = P.assign(sid=P["sid"].astype(str), t=cal.get_indexer(P["date"])); P = P[(P["t"] >= 0) & P["sid"].isin(sids)].drop_duplicates(["sid", "date"], keep="last")
    i, t, m = sids.get_indexer(P["sid"]), P["t"].to_numpy(), {}

    def matrix(v, at=(i, t), empty=np.nan, kind="float64"):
        y = np.full(shape, empty, kind); y[at] = v; return y
    on = P["traded"].to_numpy()
    for k in ("h", "l", "c", "v", "dv", "n"):
        m[k] = matrix(np.where(on, P[k].to_numpy(float), np.nan), kind="float64" if k in "hlc" else "float32")
    m["traded"] = matrix(on, empty=False, kind=bool); m["scale"] = matrix((P["raw_c"] / P["c"]).to_numpy(float))
    u = (sids.get_indexer(U["sid"]), U["t"].to_numpy())
    m["stock"] = matrix(stocks.get_indexer(U["stock_id"].astype(str)), u, -1, "int32")
    ok = (U["member"].astype(str) != "out") & ~U["spac_shell"].fillna(False).astype(bool)
    m["mcap"] = matrix(np.where(ok, pd.to_numeric(U["mcap"], errors="coerce").to_numpy(float), np.nan), u)
    names = pd.DataFrame({"name": ticker(U["symbol"]).to_numpy(), "t": u[1], "i": u[0], "stock_id": U["stock_id"].astype(str).to_numpy()})
    # breaks: marked by the lab, and a jump on flat trading that no split explains (its rule, from 1.8 times up)
    prev, scale = shifted(carried(m["c"], SPAN - 1)), carried(m["scale"], SPAN - 1); before = shifted(scale)
    with np.errstate(all="ignore"):
        same = np.abs(np.log(m["scale"] / before)) <= np.log(1.02)
        flat = same & (m["c"] / prev >= 1.8) & (m["n"] < 2 * shifted(rolled(m["n"], 5, 3, "median"))) & (m["dv"] < 5 * shifted(rolled(m["dv"], 5, 3, "median")))
        m["split"] = np.isfinite(m["scale"]) & np.isfinite(before) & ~same
    F = F[F["sid"].astype(str).isin(sids)]; kind = F["kind"].astype(str); F = F[kind.str.startswith("unexplained") | kind.str.contains("series break", regex=False)]
    at = cal.searchsorted(pd.to_datetime(F["date"]).astype("datetime64[ns]")); keep = at < len(cal)
    flat[sids.get_indexer(F["sid"].astype(str))[keep], at[keep]] = True
    m["part"] = np.cumsum(flat, axis=1).astype("int32")                               # two days of a series may be compared only inside one part
    last = np.where(m["traded"], m["part"], np.nan); m["prev"] = np.where(shifted(carried(last, SPAN - 1)) == m["part"], prev, np.nan)
    m["cap"] = shifted(carried(m["mcap"], SPAN - 1))                                  # the evening before
    m["normal"] = np.where(shifted(m["part"].astype(float), NORMAL) == m["part"], shifted(rolled(m["v"].astype(float), NORMAL, NORMAL_MIN, "median")), np.nan)      # of the 20 sessions before, all inside one part
    with np.errstate(all="ignore"):
        m["shake"] = shifted(rolled(np.log(m["c"] / m["prev"]), NORMAL, NORMAL_MIN, "std"))
    m["shut"] = np.where(cal.isin(HALF_DAYS), 13 * 60, 16 * 60)
    # stopped by a halt at the close: such a close is a frozen price, no stuck one
    H = H[H["stock_id"].notna()]; a, b = (pd.to_datetime(H[k]).astype("datetime64[ns]") for k in ("public_time", "resume_time")); p = cal.get_indexer(a.dt.normalize())
    close = (cal[np.maximum(p, 0)] + minutes(m["shut"][np.maximum(p, 0)])).to_numpy(); s = stocks.get_indexer(H["stock_id"].astype(str))
    k = (p >= 0) & (s >= 0) & (a.to_numpy() < close) & (b.isna().to_numpy() | (b.to_numpy() >= close))
    stopped = np.zeros((len(stocks), len(cal)), bool); stopped[s[k], p[k]] = True
    m["frozen"] = stopped[np.maximum(m["stock"], 0), np.arange(len(cal))] & (m["stock"] >= 0)
    m["inside"] = np.zeros(len(cal), "int8")
    for q, (x, y) in enumerate(PERIODS.values(), 1):
        m["inside"][(cal >= x) & (cal <= y)] = q
    m.update(cal=cal, stocks=stocks, names=names); return m


# ---------------------------------------------------------------- five-minute bars
def codes(s):
    if isinstance(s.dtype, pd.CategoricalDtype):
        return s.cat.codes.to_numpy("int64"), pd.Series(s.cat.categories.astype(str))
    c, x = pd.factorize(s.astype(str)); return c.astype("int64"), pd.Series(x)


BAR = ("h", "l", "c", "vw")


def bars_of(B, m):
    """one file's bars put on the matrices (series i, session t, slot from 4:00, prices on the series' scale, dollars): by the ticker of the day, else by the file's stock id with a close within 2%.
    A stock-day whose last regular bar is far from the day's own close stands on another scale and is left out"""
    ts = pd.to_datetime(B["ts"]); ts = (ts.dt.tz_localize(None) if ts.dt.tz is not None else ts).astype("datetime64[ns]"); T = len(m["cal"])
    t, slot = m["cal"].get_indexer(ts.dt.normalize()), ((ts.dt.hour * 60 + ts.dt.minute - 240) // 5).to_numpy("int64")
    keep = (t >= 0) & (slot >= 0) & (slot < SLOTS) & (B["v"].to_numpy(float) > 0) & (ts < END).to_numpy()
    B, t, slot = B[keep], t[keep], slot[keep]
    if not len(B):
        return pd.DataFrame({k: np.zeros(0, "int64" if k in ("i", "t", "slot") else float) for k in ("i", "t", "slot", "usd") + BAR})
    c, name = codes(B["symbol"]); key, first, back = np.unique(c * T + t, return_index=True, return_inverse=True)
    sc, sid = codes(B["stock_id"]); x = pd.DataFrame({"name": ticker(name).to_numpy()[key // T], "t": key % T, "stock_id": sid.to_numpy()[sc[first]], "key": np.arange(len(key))})
    x = x.merge(m["names"].drop_duplicates(["name", "t"], keep=False)[["name", "t", "i"]], on=["name", "t"], how="left")
    y = x[x["i"].isna()].drop(columns="i").merge(m["names"].drop_duplicates(["stock_id", "t"], keep=False)[["stock_id", "t", "i"]], on=["stock_id", "t"]); x = x[x["i"].notna()].drop_duplicates(["i", "t"])
    y = y[~np.isin(y["i"].to_numpy() * T + y["t"].to_numpy(), x["i"].to_numpy() * T + x["t"].to_numpy())].drop_duplicates(["i", "t"], keep=False)
    where, by_id = np.full(len(key), -1), np.zeros(len(key), bool); where[x["key"]] = x["i"].astype(int); where[y["key"]] = y["i"].astype(int); by_id[y["key"]] = True
    i = where[back]; raw = m["scale"][i, t]; vw = B["vw"].to_numpy(float)
    o = np.flatnonzero((slot >= OPEN) & (slot < (m["shut"][t] - 240) // 5)); o = o[np.argsort(slot[o], kind="stable")]; last = np.full(len(key), np.nan); last[back[o]] = B["c"].to_numpy(float)[o]
    with np.errstate(all="ignore"):
        off = np.abs(np.log(last[back] / (m["c"][i, t] * raw)))
    good = (i >= 0) & np.isfinite(raw) & np.where(by_id[back], off <= np.log(1.02), ~(off > np.log(1.5)))
    return pd.DataFrame({"i": i[good], "t": t[good], "slot": slot[good], "usd": (B["v"].to_numpy(float) * vw)[good], **{k: (B[k].to_numpy(float) / raw)[good] for k in BAR}})


def touches(m, files):
    """a +30% session: from 4:00 to the close, $10,000 or more traded in bars whose average price stands 30% or more above the close before. Without regular bars the day's own high decides.
    What is reached after the close belongs to the next session, whose close before it then is"""
    shape = m["c"].shape; usd, first, regular = np.zeros(shape), np.full(shape, 999, "int16"), np.zeros(shape, bool)
    for B in files():
        b = bars_of(B, m); i, t, s = (b[k].to_numpy() for k in ("i", "t", "slot")); end = (m["shut"][t] - 240) // 5; r = (s >= OPEN) & (s < end); regular[i[r], t[r]] = True
        with np.errstate(all="ignore"):
            k = (s < end) & (b["vw"].to_numpy() >= RUN * m["prev"][i, t] * (1 - 1e-9))
        np.add.at(usd, (i[k], t[k]), b["usd"].to_numpy()[k]); np.minimum.at(first, (i[k], t[k]), s[k].astype("int16"))
    with np.errstate(all="ignore"):
        daily = ~regular & (m["h"] >= RUN * m["prev"] * (1 - 1e-9)) & (m["dv"] >= USD)
    m["touch"], m["first"], m["seen"] = (usd >= USD) | daily, first, usd >= USD
    old = np.cumsum(np.c_[np.zeros(shape[0]), m["touch"]], axis=1); T = np.arange(shape[1]); m["clear"] = old[:, T] - old[:, np.maximum(T - SPAN, 0)] == 0      # no touch in the 5 sessions before
    return m


# ---------------------------------------------------------------- the runs and their sessions
def eligible(m):
    return (m["cap"] < CAP) & (m["normal"] > 0) & (m["stock"] >= 0) & (m["inside"] > 0)


def runs(m):
    return np.nonzero(m["touch"] & m["clear"] & eligible(m))


def ahead(m, i, j):
    """(the window of 5 sessions ends inside the period read, every session of it traded on one scale, lowest low, highest high of the sessions there are)"""
    T = len(m["cal"]); whole, low, high = j + SPAN < T, np.full(len(i), np.nan), np.full(len(i), np.nan)
    for q in range(1, SPAN + 1):
        x = np.minimum(j + q, T - 1); there = (j + q < T) & m["traded"][i, x] & (m["part"][i, x] == m["part"][i, j]); whole = whole & there
        low, high = np.fmin(low, np.where(there, m["l"][i, x], np.nan)), np.fmax(high, np.where(there, m["h"][i, x], np.nan))
    return j + SPAN < T, whole, low, high


def sessions_after(m):
    """one line per run and session 0 to 5 after its touch on which $100,000 traded and the stock was not halted at the close"""
    T = len(m["cal"]); i, t = runs(m); out = []
    for k in range(SPAN + 1):
        a = t + k < T; r, i_, t_ = np.flatnonzero(a), i[a], t[a]; j_ = t_ + k; c, base = m["c"][i_, j_], m["prev"][i_, t_]
        ok = m["traded"][i_, j_] & (m["part"][i_, j_] == m["part"][i_, t_]) & (m["inside"][j_] == m["inside"][t_]) & np.isfinite(m["prev"][i_, j_]) & (m["dv"][i_, j_] >= OUT_USD) & ~m["frozen"][i_, j_]
        peak = np.fmax(np.fmax.reduce([m["h"][i_, t_ + q] for q in range(k + 1)]) / base, RUN)
        out.append(pd.DataFrame({"run": r, "i": i_, "t": t_, "j": j_, "k": k, "stock": m["stock"][i_, t_], "cap": m["cap"][i_, t_], "shake": m["shake"][i_, t_], "gain": c / base, "peak": peak, "times": m["v"][i_, j_] / m["normal"][i_, t_], "of_run": m["v"][i_, j_] / m["v"][i_, t_], "range": (m["h"][i_, j_] - m["l"][i_, j_]) / m["prev"][i_, j_],
                                 "move": c / m["prev"][i_, j_] - 1, "split": np.logical_or.reduce([m["split"][i_, np.clip(t_ + q, 0, T - 1)] for q in range(-NORMAL, k + SPAN + 1)])})[ok])
    R = pd.concat(out).sort_values(["run", "k"]).reset_index(drop=True); i, j = R["i"].to_numpy(), R["j"].to_numpy(); c = m["c"][i, j]
    R["ends"], R["whole"], low, high = ahead(m, i, j)
    with np.errstate(all="ignore"):
        fell, rose = low <= FALL * c * (1 + 1e-9), high >= RISE * c * (1 - 1e-9)
    R["fall"], R["rise"] = np.where(R["whole"], fell, np.nan), np.where(R["whole"], rose, np.nan)
    R["fall_seen"] = np.where(R["ends"], fell, np.nan)                                # also windows with missing sessions, by the sessions there are
    day = m["cal"][j]; R["quarter"] = day.to_period("Q").astype(str); R["late"] = m["inside"][j] == 2; R["small"] = R["cap"] < SMALL
    key = [day.strftime("%Y%m"), R["k"], np.digitize(R["gain"], GAIN_BANDS), np.digitize(R["peak"], PEAK_BANDS), np.digitize(R["cap"], CAP_BANDS)]; join = lambda v: pd.factorize(pd.Series(["|".join(map(str, x)) for x in zip(*v)], dtype=object))[0]
    x = R["shake"].to_numpy(); q = np.nanquantile(x, [1 / 3, 2 / 3]) if np.isfinite(x).any() else [0, 0]; wide = [np.digitize(R["range"], RANGE_BANDS)]; R["cell"], R["cell_plain"], R["cell_shake"] = join(key + wide), join(key), join(key + wide + [np.where(np.isfinite(x), np.digitize(x, q), 3)])
    return R


def all_hours(R, m, files):
    """the same falls and rises with the hours before and after the regular session: $10,000 traded in bars whose average price stands at or beyond the line.
    Beside it, the bars of the runs under $60M are kept for the third question: sorted by series, session and slot"""
    T = len(m["cal"]); at = np.full(m["c"].shape, -1, "int32"); at[R["i"], R["j"]] = np.arange(len(R)); c = m["c"][R["i"], R["j"]]; dn, up = np.zeros(len(R)), np.zeros(len(R)); kept = []
    want = np.zeros(m["c"].shape, bool); i, t = runs(m); s = m["cap"][i, t] < SMALL
    for q in range(2 * SPAN + 3):
        want[i[s], np.minimum(t[s] + q, T - 1)] = True
    for B in files():
        b = bars_of(B, m); i, t, s, vw, usd = (b[k].to_numpy() for k in ("i", "t", "slot", "vw", "usd")); w = want[i, t]
        kept.append(pd.DataFrame({"key": (i[w] * T + t[w]) * SLOTS + s[w], **{k: b[k].to_numpy("float32")[w] for k in BAR + ("usd",)}}))
        for q in range(SPAN + 1):
            k = (t >= q) & ((q > 0) | (s >= (m["shut"][t] - 240) // 5)); r = at[i[k], t[k] - q]; g = r >= 0; r, x, u = r[g], vw[k][g], usd[k][g]
            one = m["part"][i[k][g], t[k][g]] == m["part"][i[k][g], t[k][g] - q]
            dn += np.bincount(r, u * (one & (x <= FALL * c[r])), len(R)); up += np.bincount(r, u * (one & (x >= RISE * c[r])), len(R))
    R["fall_all"] = np.where(R["whole"], (R["fall"] == 1) | (dn >= USD), np.nan); R["rise_all"] = np.where(R["whole"], (R["rise"] == 1) | (up >= USD), np.nan)
    K = pd.concat(kept).sort_values("key", kind="stable").drop_duplicates("key"); return R, {k: K[k].to_numpy() for k in K}


def signs(R, stuck=STUCK, draft=False):
    """case: the run's first session 1 to 5 with the sign. like: a session 1 to 5 of a run that has shown no sign up to and with that session; what comes later is not looked at.
    Session 0 is judged for itself, and there, as in the first draft, against the stock's volume before the run"""
    later = (R["k"] >= 1).to_numpy(); big = np.where(later & (not draft), R["of_run"] >= HEAVY * (1 - 1e-6), R["times"] >= FIRST_DRAFT * (1 - 1e-6)); still = (R["move"].abs() <= stuck + 1e-9).to_numpy(); sign = big & still
    n = pd.Series(sign & later).groupby(R["run"].to_numpy()).cumsum().to_numpy()
    return pd.DataFrame({"case": np.where(later, sign & (n == 1), sign), "like": np.where(later, n == 0, ~sign), "big": big, "still": still}, index=R.index)


# ---------------------------------------------------------------- the comparison
def against(case, like, cell, stock, y, draws=DRAWS):
    """share of y among the cases, among their like rows (mean of the case's cell), the ratio, and its 90% interval with stocks drawn anew, both sides at once"""
    y, cell, stock = np.asarray(y, float), np.asarray(cell), np.asarray(stock); case, like = case & np.isfinite(y), like & np.isfinite(y); N = cell.max() + 1 if len(cell) else 0
    n, s = np.bincount(cell[like], minlength=N), np.bincount(cell[like], y[like], N); found = case.copy(); found[case] = n[cell[case]] > 0
    out = {"cases": int(found.sum()), "stocks": int(len(np.unique(stock[found]))), "cases_without_a_like_row": int((case & ~found).sum())}
    if out["cases"] < FEW_ROWS or out["stocks"] < FEW_STOCKS:
        return {"cases": out["cases"], "few": True}                                   # too few to show: no single stock may be read from a total
    used = np.zeros(N, bool); used[cell[found]] = True; own, other = float(y[found].mean()), float((s[cell[found]] / n[cell[found]]).mean())
    out.update(like_rows=int(n[used].sum()), share=own, like=other, times=own / other if other > 0 else None)
    if draws and other > 0:
        g, l = np.random.default_rng(SEED), like & used[cell]; code = np.zeros(len(y), int); names, code[found | l] = np.unique(stock[found | l], return_inverse=True)
        a, b, yc, yl = (cell[found], code[found]), (cell[l], code[l]), y[found], y[l]; z = np.full(draws, np.nan)
        for d in range(draws):
            w = np.bincount(g.integers(0, len(names), len(names)), minlength=len(names)).astype(float); wl = w[b[1]]; cn, cs = np.bincount(b[0], wl, N), np.bincount(b[0], wl * yl, N)
            k = cn[a[0]] > 0; wa = w[a[1]][k]; under = (wa * cs[a[0]][k] / cn[a[0]][k]).sum()
            z[d] = (wa * yc[k]).sum() / under if under > 0 else np.nan
        if np.isfinite(z).mean() >= 0.9:
            out["interval_90"] = [float(v) for v in np.nanpercentile(z, [5, 95])]
    return out


def verdict(fall, rise, quarters):
    """one of five answers. quarters: the falls' table of each quarter. OPEN: the numbers allow both a yes and a no"""
    if fall.get("few") or fall["cases"] < CASES or fall["stocks"] < STOCKS:
        return "TOO FEW"
    if fall.get("times") is None or "interval_90" not in fall:
        return "OPEN"
    good = sum((q.get("times") or 0) >= LINE for q in quarters.values() if q.get("cases", 0) >= QUARTER_CASES)
    if not (fall["times"] >= LINE and fall["interval_90"][0] > LOW and good >= GOOD_QUARTERS):
        return "NO WARNING" if fall["interval_90"][1] < LINE else "OPEN"
    low, high = rise.get("interval_90", [0, np.inf])
    return "ONLY WIDE SWINGS" if low >= LINE else "WARNING" if high < LINE else "OPEN"


def judged(both, quarter, inside):
    """the deciding pair, the nine quarters and the answer. Of July to December 2025 only the total and, for its two quarters, a yes or no leaves the program"""
    main = both(inside); q = {x: both(inside & (quarter == x), draws=0)["fall"] for x in QUARTERS}
    return {"deciding": main, "answer": verdict(main["fall"], main["rise"], q), "quarters_1.3_times": {x: bool((v.get("times") or 0) >= LINE and v.get("cases", 0) >= QUARTER_CASES) for x, v in q.items()}, "quarters": {x: v for x, v in q.items() if x < "2025Q3"}}


def question_one(R, draws=DRAWS):
    S = signs(R); stock, later, small, late = R["stock"].to_numpy(), (R["k"] >= 1).to_numpy(), R["small"].to_numpy(), R["late"].to_numpy()

    def both(inside, s=S, case=None, like=None, draws=draws, cell="cell", y=("fall", "rise")):
        c, l = s["case"].to_numpy() if case is None else case, s["like"].to_numpy() if like is None else like
        return {k: against(c & inside, l & inside, R[cell].to_numpy(), stock, R[v].to_numpy(float), draws) for k, v in zip(("fall", "rise"), y)}
    main = later & small; out = judged(both, R["quarter"].to_numpy(), main)
    b = {"to May 2025": both(main & ~late), "July to December 2025": both(main & late), "all hours": both(main, y=("fall_all", "rise_all")), "touch session itself": both(~later & small), "$60M to $300M": both(later & ~small), "all under $300M": both(later),
         "windows without a split": both(main & ~R["split"].to_numpy()), "windows with missing sessions too": both(main, y=("fall_seen",)), "like stocks also of like volatility before the run": both(main, cell="cell_shake")}
    b.update({"session %d" % k: both(main & (R["k"] == k).to_numpy(), draws=0) for k in range(1, SPAN + 1)}); b["the first draft: 5 times the volume before the run, the day's range not matched"] = both(main, s=signs(R, draft=True), cell="cell_plain"); b["close within 2%"] = both(main, s=signs(R, stuck=0.02))
    free, big, still = (S[k].to_numpy() for k in ("like", "big", "still")); neither = free & ~big & ~still; b["against sessions as heavy whose close moved more"] = both(main, like=free & big & ~still)
    b["heavy volume, price moved, against neither"] = both(main, case=free & big, like=neither); b["stuck price, volume not heavy, against neither"] = both(main, case=free & still, like=neither); out["beside"] = b
    ends, whole = R["ends"].to_numpy(), R["whole"].to_numpy()
    count = lambda k: {"sessions": int(k.sum()), "window_ends_after_2025": int((k & ~ends).sum()), "window_with_a_session_without_trade_or_a_break": int((k & ends & ~whole).sum()), "split_near": int((k & R["split"].to_numpy()).sum())}
    out["counts"] = {"runs_under_60M": int(R.loc[small, "run"].nunique()), "with_the_sign": count(S["case"].to_numpy() & main), "like": count(free & main)}
    return out, S


# ---------------------------------------------------------------- share sales
def kinds(F, signals, resale, texts):
    """one kind per filing. F: accession, form, items. signals: accession, source, type (the lab's reading). resale: 424B4 whose first page speaks of selling holders. texts: filings with a stored text.
    An open shelf, an at-the-market programme or an equity line is never a sale"""
    form, items = F["form"].astype(str), F["items"].fillna("").astype(str).str.replace(" ", "").str.split(",")
    of = signals[signals["source"].astype(str) == "form"].drop_duplicates("accession").set_index("accession")["type"].astype(str); typed = F["accession"].map(of).fillna("")
    x = signals[signals["source"].astype(str) == "text"]; said = lambda t: F["accession"].isin(set(x.loc[x["type"].astype(str).isin(t), "accession"])).to_numpy()
    sale, programme, note = said(SALE_TYPES), said({"atm_program", "equity_line"}), said({"convertible", "offering_announced"})
    has = lambda n: np.array([n in v for v in items], bool); k8, k6 = (form == "8-K").to_numpy(), (form == "6-K").to_numpy(); priced = (typed == "offering_priced").to_numpy(); held = F["accession"].isin(texts).to_numpy()
    b4, b5 = (form == "424B4").to_numpy(), (form == "424B5").to_numpy(); sold = F["accession"].isin(resale).to_numpy()
    tests = [(b5 & priced) | (b4 & priced & ~sold), k8 & has("1.01") & sale, k8 & has("3.02"), k6 & sale, (b5 & (typed == "atm_program").to_numpy()) | ((k8 | k6) & programme),
             b4 | b5 | (form == "424B1").to_numpy() | (k8 & (sale | note)) | (k6 & note) | (k8 & has("1.01") & ~held)]
    return np.select(tests, SALES + APART, "none").astype(object)                      # 424B3 and 424B7 are resales and routine supplements: none


def span_of(time, quality):
    """the earliest and the latest moment a filing can have become public. exact: one moment; stored: up to five hours late, never early; only a date: from 17:30 of the business day before (EDGAR gives the next day's date to what comes later)"""
    hi = pd.DatetimeIndex(pd.to_datetime(pd.Series(np.asarray(time)))).astype("datetime64[ns]"); q = pd.Series(np.asarray(quality)).astype(str); day = hi.normalize(); dated, late = q.str.startswith("date").to_numpy(), q.str.startswith("stored").to_numpy()
    exact = q.str.startswith("exact").to_numpy(); six = day + pd.Timedelta(hours=6); early = hi - pd.Timedelta(hours=5)
    lo = hi.where(exact, early.where((early >= six) | (hi < six), six)); lo = lo.where(~dated, day - pd.offsets.BDay(1) + pd.Timedelta(hours=17, minutes=30)); return lo, hi, exact, dated | ~(exact | late)


class Filed:
    """filings on half-sessions: 2p up to the close of session p, 2p + 1 after it until midnight. A filing counts only where its whole span lies in the window"""

    def __init__(self, stock, time, quality, m):
        T, S = len(m["cal"]), len(m["stocks"]); stock = np.asarray(stock); lo, hi, _, dated = span_of(time, quality); a, b = np.maximum(self.half(lo, m), 0), self.half(hi, m); ok = (stock >= 0) & (b < 2 * T); self.sum, self.last = {}, 2 * T
        for name, k in (("timed", ok & ~dated), ("dated", ok & dated)):
            for n in np.unique((b - a)[k]):
                x = np.zeros((S, 2 * T + 1), "int16"); z = k & (b - a == n); np.add.at(x, (stock[z], a[z] + 1), 1); self.sum[name, int(n)] = np.cumsum(x, axis=1, dtype="int16")

    @staticmethod
    def half(x, m):
        p = m["cal"].searchsorted(x.normalize()); q = np.minimum(p, len(m["cal"]) - 1); same = np.asarray(m["cal"][q] == x.normalize())
        return 2 * p + (same & np.asarray(x > m["cal"][q] + minutes(m["shut"][q])))

    def any(self, stock, a, b, name="timed"):
        """(a filing surely in half-sessions a to b, one that may lie in it or not)"""
        sure, near = np.zeros(len(stock), bool), np.zeros(len(stock), bool); clip = lambda v: np.clip(v, 0, self.last)
        for (kind, n), x in self.sum.items():
            if kind == name:
                sure |= (b - n >= a) & (x[stock, clip(np.maximum(b - n + 1, a))] - x[stock, clip(a)] > 0); near |= x[stock, clip(b + 1)] - x[stock, clip(a - n)] > 0
        return sure, near & ~sure


def filing_known(stock, time, m):
    """per stock and session: any filing of the stock in the 500 days before; without one, 'no sale' may not be said"""
    stock, day = np.asarray(stock), lambda x: np.asarray((x - D("2000-01-01")).days, "int64"); d = pd.DatetimeIndex(pd.to_datetime(pd.Series(np.asarray(time)))).astype("datetime64[ns]").normalize()
    x = np.full((len(m["stocks"]), len(m["cal"])), -10 ** 6, "int64"); p = m["cal"].searchsorted(d, side="right"); k = (stock >= 0) & (p < len(m["cal"])); np.maximum.at(x, (stock[k], p[k]), day(d)[k])
    return day(m["cal"]) - np.maximum.accumulate(x, axis=1) <= KNOWN_DAYS


def question_two(R, S, m, F, known, draws=DRAWS):
    """how often a share sale is filed. F: kind, stock, public_time, ts_quality of the period's filings"""
    of = lambda k: Filed(F.loc[k, "stock"].to_numpy(), F.loc[k, "public_time"], F.loc[k, "ts_quality"], m); sale = F["kind"].isin(SALES); sets, sold, out = {k: of(F["kind"] == k) for k in SALES + APART}, of(sale), {}
    # after the sign: from its close to the close of the fifth session after it
    st, j, ends = R["stock"].to_numpy(), R["j"].to_numpy(), R["ends"].to_numpy(); there = known[st, j] & ends; cell, later, small, late = R["cell"].to_numpy(), (R["k"] >= 1).to_numpy(), R["small"].to_numpy(), R["late"].to_numpy(); main = later & small
    after = lambda inside, y, draws=draws: against(S["case"].to_numpy() & inside & there, S["like"].to_numpy() & inside & there, cell, st, y, draws)
    a, b = 2 * j + 1, 2 * (j + SPAN); yes, may = sold.any(st, a, b); dated = np.logical_or(*sold.any(st, a, b, "dated"))
    q = {"share sale": after(main, yes), "to May 2025": after(main & ~late, yes), "July to December 2025": after(main & late, yes), "touch session itself": after(small & ~later, yes), "$60M to $300M": after(later & ~small, yes),
         "time too vague to say": after(main, may, 0), "only the date is known": after(main, dated & ~yes, 0), "share sale or perhaps one": after(main, yes | may | dated, 0)}
    q.update({"kind: " + k: after(main, x.any(st, a, b)[0], 0) for k, x in sets.items()}); out["after_the_sign"] = q; out["signs_of_stocks_without_any_filing_in_500_days"] = int((S["case"].to_numpy() & main & ends & ~known[st, j]).sum())
    # every +30% spike against like stock-days without one
    T = len(m["cal"]); t = np.arange(T); stock = np.maximum(m["stock"], 0); ok = eligible(m) & m["traded"] & (t + SPAN < T) & m["clear"] & known[stock, t] & np.isfinite(m["shake"]); third = np.zeros(ok.shape, "int8")
    for t in range(T):
        x = m["shake"][ok[:, t], t]
        if len(x):
            third[ok[:, t], t] = np.searchsorted(np.quantile(x, [1 / 3, 2 / 3]), x)
    i, t = np.nonzero(ok); case, cap, st, late = m["touch"][i, t], m["cap"][i, t], stock[i, t], m["inside"][t] == 2; small = cap < SMALL; cell = pd.factorize(t * 12 + np.digitize(cap, CAP_BANDS) * 3 + third[i, t])[0]

    def spike(inside, y, draws=draws):
        """the like stock-days are so many that only the spikes' stocks are drawn anew"""
        c, l, y = case & inside, ~case & inside, y.astype(float); N = cell.max() + 1; n, s = np.bincount(cell[l], minlength=N), np.bincount(cell[l], y[l], N); c[c] = n[cell[c]] > 0; r = {"spikes": int(c.sum()), "stocks": int(len(np.unique(st[c]))), "like_rows": int(l.sum())}
        if r["spikes"] < FEW_ROWS or r["stocks"] < FEW_STOCKS:
            return {"spikes": r["spikes"], "few": True}
        like, own = s[cell[c]] / n[cell[c]], y[c]; r.update(with_a_sale=int(own.sum()), without=int(len(own) - own.sum()), share=float(own.mean()), like=float(like.mean()), times=float(own.mean() / like.mean()) if like.mean() > 0 else None)
        if draws:
            code = np.unique(st[c], return_inverse=True)[1]; z = np.c_[np.bincount(code, own), np.bincount(code, like), np.bincount(code)]; g = np.random.default_rng(SEED); d = np.array([z[g.integers(0, len(z), len(z))].sum(0) for _ in range(draws)])
            r["share_interval_90"] = [float(v) for v in np.percentile(d[:, 0] / d[:, 2], [5, 95])]
            if (d[:, 1] > 0).all():
                r["interval_90"] = [float(v) for v in np.percentile(d[:, 0] / d[:, 1], [5, 95])]
        return r
    windows = {"spike session to one session later": (2 * t, 2 * (t + 1) + 1), "two to five sessions later": (2 * (t + 2), 2 * (t + SPAN) + 1), "evening before the spike session": (2 * t - 1, 2 * t - 1)}; W = {}
    for name, (a, b) in windows.items():
        yes, may = sold.any(st, a, b); dated = np.logical_or(*sold.any(st, a, b, "dated"))
        W[name] = {"share sale": spike(small, yes), "to May 2025": spike(small & ~late, yes), "July to December 2025": spike(small & late, yes), "$60M to $300M": spike(~small, yes), "time too vague to say": spike(small, may, 0), "only the date is known": spike(small, dated & ~yes, 0),
                   "share sale or perhaps one": spike(small, yes | may | dated, 0), **{"kind: " + k: spike(small, x.any(st, a, b)[0], 0) for k, x in sets.items()}}
    out["spikes"] = W; out["filings"] = {"kinds": {k: int((F["kind"] == k).sum()) for k in SALES + APART + ("none",)}, "sales_by_time": {k: int(v) for k, v in F.loc[sale, "ts_quality"].astype(str).value_counts().items()}}
    return out


# ---------------------------------------------------------------- after the filing
def first_price(K, T, i, p, slot, extra=1):
    """position of the first five-minute bar with $2,000 traded from that slot of session p on, at the latest in the next session; -1: none"""
    rich = np.flatnonzero(K["usd"] >= PRICE_USD); at = np.searchsorted(K["key"][rich], (i * T + p) * SLOTS + slot); ok = at < len(rich); pos = np.where(ok, rich[np.minimum(at, len(rich) - 1)], -1) if len(rich) else np.full(len(i), -1)
    return np.where((pos >= 0) & (K["key"][pos] < (i * T + np.minimum(p + extra, T - 1) + 1) * SLOTS), pos, -1)


def slot_after(minute):
    """the first five-minute slot that begins 5 minutes or more after a minute of the day"""
    return np.maximum(-((240 - 5 - np.asarray(minute)) // 5), 0)


def gap_over(K, T, i, t, f, p, on, scale_part):
    """per filing: the last price before its acceptance time (close of the last five-minute bar with $2,000 that had ended) to the first after it (close of the first such bar that began then or later, by the next session). NaN without either"""
    rich = np.flatnonzero(K["usd"] >= PRICE_USD); key = K["key"][rich]; second = (f - f.normalize()).total_seconds().to_numpy() - 4 * 3600; day = (i * T + p) * SLOTS
    until, since = day + np.where(on, np.clip(second // 300, 0, SLOTS), 0).astype("int64"), day + np.where(on, np.clip(np.ceil(second / 300), 0, SLOTS), 0).astype("int64")
    a, b = np.searchsorted(key, until) - 1, np.searchsorted(key, since); ok = (a >= 0) & (b < len(key)); a, b = np.where(ok, a, 0), np.where(ok, b, 0)
    if not len(key):
        return np.full(len(i), np.nan)
    ja, jb = key[a] // SLOTS - i * T, key[b] // SLOTS - i * T; ok &= (ja >= t) & (jb <= np.minimum(p + 1, T - 1)) & (jb >= p); ja, jb = np.where(ok, ja, t), np.where(ok, jb, t)
    return np.where(ok & (scale_part[i, ja] == scale_part[i, jb]), K["c"][rich[b]] / K["c"][rich[a]].astype(float) - 1, np.nan)


def question_three(m, F, known, K, draws=DRAWS):
    """what follows once a share sale is public, against like runs without one at the same clock. The start is the close of the first bar with $2,000 that begins 5 minutes or more after the acceptance time (exact times only)"""
    T, cal = len(m["cal"]), m["cal"]; i, t = runs(m); g = (m["cap"][i, t] < SMALL) & m["seen"][i, t] & known[m["stock"][i, t], t] & (t >= 1); i, t = i[g], t[g]; n = len(i); st = m["stock"][i, t]
    touch = (cal[t] + minutes(240 + 5 * m["first"][i, t].astype(int))).to_numpy(); begin, end = (cal[t - 1] + minutes(m["shut"][t - 1])).to_numpy(), np.minimum(t + SPAN, T - 1); end = (cal[end] + minutes(m["shut"][end])).to_numpy()
    E = F[F["kind"].isin(SALES) & (F["stock"] >= 0)]; lo, hi, exact, _ = span_of(E["public_time"], E["ts_quality"]); E = pd.DataFrame({"stock": E["stock"].to_numpy(), "lo": lo, "hi": hi, "exact": exact, "kind": E["kind"].to_numpy()})
    x = pd.DataFrame({"run": np.arange(n), "stock": st, "begin": begin, "end": end}).merge(E, on="stock"); x = x[(x["hi"] > x["begin"]) & (x["lo"] <= x["end"])].sort_values(["run", "lo", "exact"]).drop_duplicates("run").set_index("run")
    first = np.full(n, np.datetime64("2100-01-01", "ns")); first[x.index] = x["lo"].to_numpy("datetime64[ns]"); own = np.zeros(n, bool); own[x.index] = x["exact"]; kind = np.full(n, "", object); kind[x.index] = x["kind"]
    before = first < touch; case = np.flatnonzero(own & ~before & (first <= end)); cap = np.digitize(m["cap"][i, t], CAP_BANDS); out = {"runs": n, "a_sale_already_filed_before_the_first_30": int(before.sum()), "first_sale_without_an_exact_time": int(((first < np.datetime64("2100-01-01")) & ~before & ~own).sum()), "first_sale_after_the_first_30": int(len(case))}
    # the clock of each case: sessions after the touch, and the slot from which a price is looked for
    f = pd.DatetimeIndex(first[case]); p = cal.searchsorted(f.normalize()); on = np.asarray(cal[np.minimum(p, T - 1)] == f.normalize()); minute = f.hour.to_numpy() * 60 + f.minute.to_numpy() + (f.second.to_numpy() > 0)
    use = p < T; g = np.full(len(case), np.nan); g[use] = gap_over(K, T, i[case][use], t[case][use], f[use], p[use], on[use], m["part"]); open_ = on & (minute > OPEN * 5 + 240) & (minute < m["shut"][np.minimum(p, T - 1)]); late = m["inside"][t[case]] == 2

    def loss(k):
        k = k & np.isfinite(g)
        return {"filings": int(k.sum()), "few": True} if k.sum() < FEW_ROWS or len(np.unique(st[case][k])) < FEW_STOCKS else {"filings": int(k.sum()), "median": float(np.median(g[k])), "below_minus_10": float((g[k] < -0.10).mean()), "below_minus_30": float((g[k] < -0.30).mean())}
    out["gap_over_the_filing"] = {"all": loss(np.ones(len(g), bool)), "to May 2025": loss(~late), "July to December 2025": loss(late), "filed in the regular session": loss(open_), "filed outside it": loss(~open_), **{"kind: " + x: loss(kind[case] == x) for x in SALES}, "without_both_prices": int((~np.isfinite(g)).sum())}
    slot = np.where(on, slot_after(minute), 0); p, slot = np.where(slot >= SLOTS, p + 1, p), np.where(slot >= SLOTS, 0, slot); k = p - t[case]; month = cal.year.to_numpy() * 12 + cal.month.to_numpy(); rows = []
    for c, r in enumerate(case):
        if p[c] >= T:
            continue
        q = np.minimum(t + k[c], T - 1); at = (cal[q] + minutes(np.full(n, 240 + 5 * slot[c]))).to_numpy()
        same = (t + k[c] < T) & (month[q] == month[p[c]]) & (cap == cap[r]) & (m["inside"][t] == m["inside"][t[r]]) & (at >= touch) & (at < first) & ~before; same[r] = False
        w = np.r_[r, np.flatnonzero(same)]; rows.append(np.c_[np.full(len(w), c), w, q[w], np.full(len(w), slot[c]), np.r_[1, np.zeros(len(w) - 1, int)]])
    if not rows:
        return {**out, "answer": "TOO FEW"}
    A = pd.DataFrame(np.concatenate(rows), columns=["cell", "run", "p", "slot", "case"]); I = i[A["run"]]; base = m["prev"][I, t[A["run"]]]; A["pos"] = first_price(K, T, I, A["p"].to_numpy(), A["slot"].to_numpy())
    out["cases_without_a_price_by_the_next_session"] = int(((A["pos"] < 0) & (A["case"] == 1)).sum()); g = (A["pos"] >= 0).to_numpy(); A, I, base = A[g].reset_index(drop=True), I[g], base[g]; pos = A["pos"].to_numpy(); j = (K["key"][pos] // SLOTS % T).astype(int); price = K["c"][pos].astype(float); tr = t[A["run"]]
    g = (m["part"][I, j] == m["part"][I, tr]) & (m["inside"][j] == m["inside"][tr]); A, I, base, pos, j, price, tr = A[g].reset_index(drop=True), I[g], base[g], pos[g], j[g], price[g], tr[g]
    start, stop, close = (np.searchsorted(K["key"], v) for v in ((I * T + tr) * SLOTS, (I * T + np.minimum(j + SPAN, T - 1) + 1) * SLOTS, (I * T + j) * SLOTS + (m["shut"][j] - 240) // 5)); opened = np.searchsorted(K["key"], (I * T + j) * SLOTS + OPEN)
    A["gain"] = np.digitize(price / base, GAIN_BANDS); mine = A[A["case"] == 1].set_index("cell"); g = (A["gain"] == A["cell"].map(mine["gain"])).to_numpy(); peak = np.full(len(A), -1); rest_l, rest_h = np.full(len(A), np.nan), np.full(len(A), np.nan); dn, up = np.zeros(len(A)), np.zeros(len(A))
    for z in np.flatnonzero(g):
        peak[z] = np.digitize(max(K["vw"][start[z]:pos[z] + 1].max() / base[z], RUN), PEAK_BANDS); a = max(pos[z] + 1, opened[z])
        if close[z] > a:                                                              # the rest of the regular session, never beyond the day's own low and high
            rest_l[z], rest_h[z] = max(K["l"][a:close[z]].min(), m["l"][I[z], j[z]]), min(K["h"][a:close[z]].max(), m["h"][I[z], j[z]])
        v, u = K["vw"][pos[z] + 1:stop[z]], K["usd"][pos[z] + 1:stop[z]]; dn[z], up[z] = u[v <= FALL * price[z]].sum(), u[v >= RISE * price[z]].sum()
    A["peak"] = peak; g &= (A["peak"] == A["cell"].map(A[A["case"] == 1].set_index("cell")["peak"])).to_numpy(); ends, whole, low, high = ahead(m, I, j); low, high = np.fmin(low, rest_l), np.fmax(high, rest_h)
    with np.errstate(all="ignore"):
        y = {"fall": np.where(whole & g, low <= FALL * price * (1 + 1e-6), np.nan), "rise": np.where(whole & g, high >= RISE * price * (1 - 1e-6), np.nan)}
    y["fall_all"], y["rise_all"] = np.where(whole & g, (y["fall"] == 1) | (dn >= USD), np.nan), np.where(whole & g, (y["rise"] == 1) | (up >= USD), np.nan); is_case, stock, cell = (A["case"] == 1).to_numpy(), m["stock"][I, tr], A["cell"].to_numpy(); where = kind[case][cell]; late, all_ = m["inside"][j] == 2, np.ones(len(A), bool)
    both = lambda inside, draws=draws, v=("fall", "rise"): {a: against(is_case & inside, ~is_case & inside, cell, stock, y[b], draws) for a, b in zip(("fall", "rise"), v)}
    own_j = pd.Series(j[is_case], index=cell[is_case]); own_q = pd.Series(cal[own_j.to_numpy()].to_period("Q").astype(str), index=own_j.index); quarter = pd.Series(cell).map(own_q).fillna("").to_numpy()
    late_case = pd.Series(cell).map(pd.Series(late[is_case], index=cell[is_case])).fillna(False).to_numpy(bool); out.update(judged(both, quarter, all_))
    out["beside"] = {"to May 2025": both(~late_case), "July to December 2025": both(late_case), "all hours": both(all_, v=("fall_all", "rise_all")), **{"kind: " + x: both(where == x) for x in SALES}}
    out["cases_whose_window_is_not_whole"] = {"ends_after_2025": int((is_case & ~ends).sum()), "a_session_without_trade_or_a_break": int((is_case & ends & ~whole).sum())}; return out


# ---------------------------------------------------------------- the run
def read(get, name, columns, filters=None, when=None):
    """only the named columns, cut by the reader itself before 2026 and checked again"""
    import pyarrow.parquet as pq
    p = get(FILES[name]); there = pq.ParquetFile(p).schema_arrow.names
    if [c for c in columns if c not in there]:
        raise Stop("COLUMNS_DIFFER")
    x = pd.read_parquet(p, columns=columns, filters=filters)
    if when and len(x) and pd.to_datetime(x[when]).max() >= END:
        raise Stop("A_DAY_OF_2026")
    return x


def main(get, out, min_priced=300, draws=DRAWS, months=BAR_MONTHS):
    import pyarrow.parquet as pq
    days = [("date", ">=", READ_FROM), ("date", "<", END)]
    U = read(get, "universe", ["stock_id", "sid", "symbol", "date", "sec_type", "is_dup", "mcap", "spac_shell", "member"], days + [("sec_type", "==", "common")], "date")
    ever = U.loc[pd.to_numeric(U["mcap"], errors="coerce") < CAP, "sid"].astype(str).unique(); U = U[U["sid"].astype(str).isin(ever)]          # a series never under $300M cannot enter
    P = read(get, "prices", ["sid", "date", "h", "l", "c", "raw_c", "v", "n", "dv", "traded"], days, "date")
    span = [("public_time", ">=", READ_FROM), ("public_time", "<", END)]; near = [("public_time", ">=", READ_FROM - pd.Timedelta(days=10)), ("public_time", "<", END)]
    m = panel(P, U, read(get, "fixes", ["sid", "date", "kind"], [("date", "<", END)], "date"), read(get, "halts", ["stock_id", "public_time", "resume_time"], span, "public_time"), min_priced); del P, U

    def files():
        for x in months:
            yield pq.read_table(get(FILES["bars"] % x), columns=["stock_id", "symbol", "ts", "h", "l", "c", "v", "vw"], read_dictionary=["stock_id", "symbol"]).to_pandas()
    R, K = all_hours(sessions_after(touches(m, files)), m, files)
    A = read(get, "filings", ["stock_id", "public_time"], [("public_time", ">=", READ_FROM - pd.Timedelta(days=KNOWN_DAYS)), ("public_time", "<", END)], "public_time"); A = A[A["stock_id"].notna()]
    known = filing_known(m["stocks"].get_indexer(A["stock_id"].astype(str)), A["public_time"], m); del A
    F = read(get, "filings", ["stock_id", "accession", "form", "items", "public_time", "ts_quality"], span + [("form", "in", FORMS)], "public_time"); F = F[F["stock_id"].notna()].drop_duplicates("accession").reset_index(drop=True)
    G = read(get, "signals", ["accession", "source", "type", "public_time"], near + [("source", "in", ["form", "text"])], "public_time")
    X, L = read(get, "releases", ["evidence_id", "accession", "form", "public_time"], near, "public_time"), read(get, "eightk", ["accession", "public_time"], span, "public_time"); four = X[X["form"].astype(str) == "424B4"]
    w = read(get, "wording", ["evidence_id", "kind", "resale"], [("evidence_id", "in", sorted(four["evidence_id"].astype(str)) or [""])]); w = w[(w["kind"].astype(str) == "pros") & w["resale"].isin([True])]
    F["kind"] = kinds(F, G, set(four.loc[four["evidence_id"].isin(w["evidence_id"]), "accession"]), set(X["accession"]) | set(L["accession"])); F["stock"] = m["stocks"].get_indexer(F["stock_id"].astype(str)); del G, X, L
    if not (F["kind"].isin(SALES) & (F["stock"] >= 0)).any() or not known.any():
        raise Stop("NO_SHARE_SALES_FOUND")                                            # two tables that do not meet must not read as "no sale"
    if not len(R) or not len(K["key"]):
        raise Stop("NO_RUNS_FOUND")
    one, S = question_one(R, draws); two, three = question_two(R, S, m, F, known, draws), question_three(m, F, known, K, draws); sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.exists(p) else None
    json.dump({"note": "Research only, not trading advice. Totals of past prices and filings.", "rules_sha256": sha(os.path.join(HERE, "RULES.md")), "program_sha256": sha(os.path.abspath(__file__)), "question_1_the_sign": one, "question_2_share_sales": two, "question_3_after_the_filing": three}, open(out, "w"), indent=1)


def once(api, get, work, **k):
    """refuses before anything is read when a result is stored, and again before storing"""
    there = lambda: api.file_exists(REPO, RESULT, repo_type="dataset")
    if there():
        raise Stop("REFUSED")
    p = os.path.join(work, "result.json"); main(get, p, **k)
    if there():
        raise Stop("REFUSED")
    api.upload_file(path_or_fileobj=p, path_in_repo=RESULT, repo_id=REPO, repo_type="dataset", commit_message="exit warning: one count"); print("STORED")


if __name__ == "__main__":
    from huggingface_hub import HfApi, hf_hub_download
    token = os.environ["HF_TOKEN"]
    try:
        once(HfApi(token=token), lambda p: hf_hub_download(REPO, p, repo_type="dataset", token=token), tempfile.mkdtemp())
    except Stop as e:
        print(e); sys.exit(1)
