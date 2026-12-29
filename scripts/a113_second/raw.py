"""Second program, amendment 113, part 2: the raw files as plain arrays, one stock at a time. Written from the texts (amendment 111 section 1, amendment 113 sections 2.1 to 2.4). No row after `until` is kept.
Research only, not trading advice."""
import numpy as np, pandas as pd, pyarrow.parquet as pq

HALF = {np.datetime64(x) for x in ("2023-11-24", "2024-07-03", "2024-11-29", "2024-12-24")}
S1 = "v11r/stage1/"


def bars_paths(first, last):
    return ["full_real/intraday5m/%s.parquet" % m for m in pd.period_range(first, last, freq="M")]


def load(box, until, first="2023-12-15", prices_from="2016-01-01"):
    """(prices, account lines, all common lines, splits) as frames; until: the last day that may be known"""
    end = pd.Timestamp(until)
    U = pq.read_table(box.get(S1 + "universe_daily.parquet"), columns=["stock_id", "sid", "date", "sec_type", "is_dup", "spac_shell", "member", "close", "dv20", "shares", "mcap", "shares_age", "shares_src", "listed", "cik"], filters=[("date", ">=", pd.Timestamp("2023-06-01")), ("date", "<=", end), ("sec_type", "=", "common")]).to_pandas()
    for c in ("stock_id", "sid", "member", "shares_src"):
        U[c] = U[c].astype(str)
    U["date"] = U["date"].astype("datetime64[ns]"); U = U[~U["is_dup"].astype(bool)]; shell = U["spac_shell"].fillna(False).astype(bool)
    L = U[~shell]; acc = L[(L["member"] == "in") & ~(L["mcap"] >= 3e8) & (L["date"] >= pd.Timestamp(first))].sort_values(["stock_id", "date", "sid"]).drop_duplicates(["stock_id", "date"], keep="last").reset_index(drop=True)
    P = pq.read_table(box.get(S1 + "prices_daily.parquet"), columns=["sid", "date", "o", "h", "l", "c", "v", "n", "dv", "raw_c", "fac"], filters=[("date", ">=", pd.Timestamp(prices_from)), ("date", "<=", end), ("sid", "in", sorted(set(U.loc[U["stock_id"].isin(set(acc["stock_id"])), "sid"])))]).to_pandas()
    P["sid"] = P["sid"].astype(str); P["date"] = P["date"].astype("datetime64[ns]"); P = P.sort_values(["sid", "date"]).drop_duplicates(["sid", "date"], keep="last").reset_index(drop=True)
    X = pq.read_table(box.get(S1 + "splits.parquet"), columns=["sid", "eff", "split_ratio", "announced"]).to_pandas(); X["sid"] = X["sid"].astype(str)
    return P, acc, L, X


def sessions(P):
    n = P.loc[(P["n"] > 0) & (P["v"] > 0) & (P["date"] >= pd.Timestamp("2023-06-01")), "date"].value_counts()
    return pd.DatetimeIndex(np.sort(n.index[n >= 0.2 * n.median()])).astype("datetime64[ns]")


# ------------------------------------------------ the 40 daily inputs of one price series
def look(x, w, shift=0):
    """windows of the last w values up to each row (shift 1: up to the row before), nan before the first row"""
    y = np.concatenate([np.full(w - 1 + shift, np.nan), np.asarray(x, float)])
    return np.lib.stride_tricks.sliding_window_view(y, w)[:len(x)]


def roll(x, w, f, least, shift=0, at=slice(None)):
    W = look(x, w, shift)[at]; ok = np.isfinite(W).sum(1) >= least; out = np.full(len(W), np.nan)
    if ok.any():
        out[ok] = f(W[ok])
    return out


mean, total, most, least_, mid = (lambda W: np.nanmean(W, 1)), (lambda W: np.nansum(W, 1)), (lambda W: np.nanmax(W, 1)), (lambda W: np.nanmin(W, 1)), (lambda W: np.nanmedian(W, 1))


def back(x, k):
    return np.concatenate([np.full(min(k, len(x)), np.nan), np.asarray(x, float)[:max(len(x) - k, 0)]])


def daily_40(o, h, l, c, v, n, dv, at):
    """34 inputs of one series from its own rows, at the row numbers `at`; nothing after a row is looked at"""
    with np.errstate(all="ignore"):
        x, traded = {}, ((n > 0) & (v > 0)).astype(float); pc = back(c, 1); ret, up = c / pc - 1, h / pc - 1; rng = (h - l) / pc; q = lambda a, b: np.where(np.isfinite(b) & (b != 0), a / np.where(b == 0, np.nan, b), np.nan)
        run, big = ((up >= 0.3) & (dv >= 50000)).astype(float), ((up >= 0.15) & (dv >= 50000)).astype(float); i = np.arange(len(c)); last = np.maximum.accumulate(np.where(run > 0, i, -1))
        for w in (20, 60, 250):
            x["runner_c%d" % w] = roll(run, w, total, 1, at=at)
        x["big_c20"] = roll(big, 20, total, 1, at=at); x["sess_since_run"] = np.where(last >= 0, np.minimum(i - last, 250), 250)[at].astype(float); x["fade_run"] = np.where(last >= 0, (c / h)[last], np.nan)[at]
        x["relvol"], x["relDV"] = q(v[at], roll(v, 20, mid, 5, 1, at)), q(dv[at], roll(dv, 20, mid, 5, 1, at)); m = roll(rng, 250, mean, 20, 1, at); x["rng_z"], x["own_rng250"] = q(rng[at], m), m
        x["gap"], x["cpos"], x["ret1"], x["rng"] = (o / pc - 1)[at], q(c - l, h - l)[at], ret[at], rng[at]
        x["up3"] = roll((ret > 0).astype(float), 3, total, 3, at=at); x["max_ret5"] = roll(ret, 5, most, 5, at=at)
        for name, y in (("v5_50", v), ("rng5_50", rng), ("dv_5_50", dv)):
            z = roll(y, 5, mean, 3, at=at) / roll(y, 50, mean, 20, at=at); x[name] = np.where(np.isinf(z), np.nan, z)
        hi, lo = roll(h, 20, most, 5, at=at), roll(l, 20, least_, 5, at=at); x["near_hi20"], x["pos_rng20"] = c[at] / hi, q(c[at] - lo, hi - lo)
        x["hl_up5"], x["dn_streak"] = roll((l > back(l, 1)).astype(float), 5, total, 5, at=at), roll((c < pc).astype(float), 5, total, 5, at=at)
        for k in (5, 10, 20, 60):
            x["ret%d" % k] = (c / back(c, k) - 1)[at]
        x["zero20"], x["trd20"] = 1 - roll(traded, 20, mean, 5, at=at), roll(traded, 20, total, 5, at=at); x["vol20d"] = roll(ret, 20, lambda W: np.nanstd(W, 1, ddof=1), 10, at=at)
        x["off_high"] = c[at] / roll(h, 252, most, 20, at=at); x["lndv0"] = np.log1p(dv[at]); x["hist_n"] = np.minimum(np.cumsum(traded), 250)[at]; x["dv20_own"] = roll(dv, 20, mean, 10, at=at)
    return x


def size_6(close, dv20, shares, mcap, dv, dv20_own):
    """price and size of the night; turnover = dollars over market value (section 2.3)"""
    with np.errstate(all="ignore"):
        pos = lambda a: np.where(a > 0, a, np.nan); d = np.where(np.isfinite(dv20), dv20, dv20_own)
        return {"lpx": np.log(np.maximum(close, 1e-4)), "ldv20": np.log1p(d), "lmcap": np.log(pos(mcap)), "mcap_known": np.isfinite(mcap).astype(float), "lshares": np.log(pos(shares)), "turnover": dv / pos(mcap), "sub10c": (close < 0.10).astype(float)}


FORTY = ["runner_c20", "runner_c60", "runner_c250", "big_c20", "sess_since_run", "fade_run", "relvol", "relDV", "rng_z", "own_rng250", "gap", "cpos", "ret1", "up3", "max_ret5", "rng", "v5_50", "rng5_50", "dv_5_50", "near_hi20", "pos_rng20", "hl_up5",
         "dn_streak", "ret5", "ret10", "ret20", "ret60", "zero20", "trd20", "vol20d", "off_high", "lndv0", "lpx", "ldv20", "lmcap", "mcap_known", "lshares", "turnover", "sub10c", "hist_n"]
STATE = ["eve_move", "touch_ago", "cooled", "sparks10", "spark_ago"]


def daily_inputs(P, acc):
    """every account line with its 40 inputs"""
    where = {s: (a, b) for s, a, b in zip(*(lambda f: (P["sid"].to_numpy()[f], f, np.append(f[1:], len(P))))(np.flatnonzero(np.append(True, P["sid"].to_numpy()[1:] != P["sid"].to_numpy()[:-1]))))}
    col = {c: P[c].to_numpy(float) for c in ("o", "h", "l", "c", "v", "n", "dv")}; D = P["date"].to_numpy(); out = {k: np.full(len(acc), np.nan) for k in FORTY}; got = np.zeros(len(acc), bool); ad = acc["date"].to_numpy("datetime64[ns]"); size = {c: acc[c].to_numpy(float) for c in ("close", "dv20", "shares", "mcap")}
    for s, pos in acc.groupby("sid").indices.items():
        if s not in where:
            continue
        a, b = where[s]; d = D[a:b]; i = np.searchsorted(d, ad[pos]); ok = (i < len(d)) & (d[np.minimum(i, len(d) - 1)] == ad[pos]); pos, i = pos[ok], i[ok]
        if len(i):
            f = daily_40(*(col[c][a:b] for c in ("o", "h", "l", "c", "v", "n", "dv")), i); f.update(size_6(size["close"][pos], size["dv20"][pos], size["shares"][pos], size["mcap"][pos], col["dv"][a:b][i], f["dv20_own"])); got[pos] = True
            for k in FORTY:
                out[k][pos] = f[k]
    return pd.DataFrame(out).assign(there=got)
