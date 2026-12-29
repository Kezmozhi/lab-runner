"""Fast clock: the count of RULES.md. Two steps: sparks (stored rows and bars), clock (Alpaca history). Public print: one word. Inputs only: nothing after the first print at the line is looked at."""
import json, os, sys, time, traceback, urllib.error, urllib.parse, urllib.request
import numpy as np, pandas as pd, pyarrow.parquet as pq
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "a113_second"))
import prints as B, raw as R

HOME, REPO, SEED = "fast_clock_v1/", "Kemo2026/microcap-research-archive", 20261229
FIRST, LAST, CAP, ALL, WATCH, TRADES, WAIT = "2024-01-03", "2025-05-30", 60e6, 4000, 2000, 1000, 20
HOURS = ([0, 420, 480, 570, 600, 660, 780, 960], ["4:00-7:00", "7:00-8:00", "8:00-9:30", "9:30-10:00", "10:00-11:00", "11:00-13:00", "13:00-15:55"])
DOLLARS = ([0, 1e4, 5e4, 25e4, 1e6, np.inf], ["under $10k", "$10k-50k", "$50k-250k", "$250k-1M", "over $1M"])
SIZES = ([0, 5e6, 15e6, 30e6, 60e6], ["under $5M", "$5M-15M", "$15M-30M", "$30M-60M"])
num = lambda d: np.asarray(d, "datetime64[D]").astype(np.int64)


# ------------------------------------------------ step 1: the sparks
def sparks_of(bars, base):
    """bars: arrays stock, t (minutes since 1970), h (hundredths of a cent), usd, sorted by stock and time; base: {(stock, day): last close on that day's scale}.
    Returns one row a stock-day: the first bar from 4:00 to 15:55 (12:55 on half days) at +10%, its line and the dollars up to its end"""
    day, m = bars["t"] // B.DAY, bars["t"] % B.DAY; key = bars["stock"].astype(np.int64) * 100000 + day
    line = np.round(B.cents(pd.Series(key).map(base).to_numpy(float)) * 110, 6); end = np.where(np.isin(day, list(B.HALF)), 780, 960)
    up = np.flatnonzero((100 * bars["h"] >= line) & (m >= B.FOUR) & (m < end)); _, a = np.unique(key[up], return_index=True); i = up[a]
    run = np.cumsum(bars["usd"]); first = np.searchsorted(key, key[i])                       # key ascends: sorted by stock and time
    return pd.DataFrame({"code": bars["stock"][i], "day": day[i], "m5": m[i], "line": line[i] / 1e6, "usd": run[i] - run[first] + bars["usd"][first]})


def evening_up(bars, base_next):
    """the stock-days whose evening printed 10% over that day's close. base_next: {(stock, day): the day's close}"""
    day, m = bars["t"] // B.DAY, bars["t"] % B.DAY; key = bars["stock"].astype(np.int64) * 100000 + day; close = pd.Series(key).map(base_next).to_numpy(float)
    bell = np.where(np.isin(day, list(B.HALF)), 780, 960) + 5
    return np.unique(key[(m >= bell) & (100 * bars["h"] >= np.round(B.cents(close) * 110, 6))])


def draw(S, seed=SEED):
    """one random order of all sparks; group a: the first ALL, group w: the first WATCH re-starts not begun"""
    S = S.sample(frac=1, random_state=seed).reset_index(drop=True); S["a"] = S.index < ALL; k = S["watch"].to_numpy(bool); S["w"] = k & (np.cumsum(k) <= WATCH)
    return S


def make_sparks(box):
    import build as U
    P, acc, L, X = R.load(box, LAST, prices_from="2023-06-01"); cal = num(R.sessions(P)); acc = acc[np.isin(num(acc["date"]), cal)].reset_index(drop=True)
    codes = {s: k for k, s in enumerate(sorted(set(acc["stock_id"])))}; D = U.daily(P, acc, L, cal); D = D[np.isin(num(D["date"]), cal)].reset_index(drop=True); D["code"] = D["stock_id"].map(codes); del P
    b, _, _ = U.tapes(box, codes, D, "2023-12", LAST[:7], (int(num(LAST)) + 1) * B.DAY)
    k = D["code"].to_numpy(np.int64) * 100000 + num(D["date"]); S = sparks_of(b, dict(zip(k, D["prev"].astype(float)))); late = evening_up(b, dict(zip(k, D["raw_c"].astype(float)))); del b
    own = pq.read_table(box.get("a113_second_v1/own.parquet"), columns=["stock_id", "date", "mcap", "rng", "touch_ago", "cooled", "sparks10", "spark_ago"]).to_pandas()
    own = own[own["stock_id"].isin(codes)]; own["key"] = own["stock_id"].map(codes).astype(np.int64) * 100000 + num(own["date"])
    S = S[(S["day"] >= num(FIRST)) & (S["day"] <= num(LAST))]; before = cal[np.maximum(np.searchsorted(cal, S["day"]) - 1, 0)]; S = S.assign(key=S["code"].astype(np.int64) * 100000 + before)
    S = S.merge(own.drop(columns=["date"]), on="key", how="inner"); S = S[S["mcap"] < CAP].reset_index(drop=True); began = S["key"].isin(late); out = {"sparks_under_60M": len(S), "began_the_evening_before": int(began.sum())}
    own["watch"] = (own["touch_ago"] <= 10) & (own["cooled"] == 1) & (own["spark_ago"] != 1) & ~own["key"].isin(late) & (own["mcap"] < CAP)
    q = own[own["watch"]].sort_values(["date", "rng", "stock_id"], ascending=[True, False, True]); top = q[q.groupby("date").cumcount() < 20]
    S = S.assign(watch=S["key"].isin(q["key"]), top20=S["key"].isin(top["key"]))[~began]
    I = pq.read_table(box.get(R.S1 + "ids_daily.parquet"), columns=["stock_id", "sid", "date", "symbol", "symbol_day"], filters=[("date", ">=", pd.Timestamp(FIRST)), ("date", "<=", pd.Timestamp(LAST))]).to_pandas(); I["date"] = num(I["date"])
    sid = D.assign(day=num(D["date"]))[["code", "day", "sid", "stock_id"]]; S = S.drop(columns="stock_id").merge(sid, on=["code", "day"], how="inner").merge(I.drop(columns="stock_id").rename(columns={"date": "day"}).drop_duplicates(["sid", "day"]), on=["sid", "day"], how="left")
    out["sparks_that_can_be_drawn"], out["of_them_watch"], out["of_them_top20"] = len(S), int(S["watch"].sum()), int(S["top20"].sum()); out["sessions"] = int(S["day"].nunique())
    out["all_by_hour"] = pd.cut(S["m5"], HOURS[0], labels=HOURS[1], right=False).value_counts().sort_index().to_dict(); out["watch_by_hour"] = pd.cut(S.loc[S["watch"], "m5"], HOURS[0], labels=HOURS[1], right=False).value_counts().sort_index().to_dict()
    S = draw(S.sort_values(["day", "code"]).reset_index(drop=True)); S = S[S["a"] | S["w"]].reset_index(drop=True); S.to_parquet("/tmp/sample.parquet"); box.file("/tmp/sample.parquet", "sample.parquet"); box.put("sparks.json", out)


# ------------------------------------------------ step 2: the two clocks
class Alpaca:
    URL = "https://data.alpaca.markets/v2/stocks/"

    def __init__(self, a_minute=60):
        self.gap, self.last, self.calls = 60 / a_minute + 0.05, 0.0, 0
        self.head = {"APCA-API-KEY-ID": os.environ["ALPACA_KEY_ID"], "APCA-API-SECRET-KEY": os.environ["ALPACA_SECRET"]}

    def get(self, what, **q):
        for n in range(6):
            now = time.gmtime(); m = now.tm_hour * 60 + now.tm_min
            if 30 <= m < 450:
                raise TimeoutError("the closed hours")
            time.sleep(max(0, self.last + self.gap - time.time())); self.last = time.time(); self.calls += 1
            try:
                return json.load(urllib.request.urlopen(urllib.request.Request(self.URL + what + "?" + urllib.parse.urlencode(q), headers=self.head), timeout=60))
            except urllib.error.HTTPError as e:
                if e.code not in (429, 500, 502, 503, 504):
                    raise
            except (urllib.error.URLError, OSError):
                pass
            time.sleep(10 * (n + 1))
        raise ConnectionError("no answer")

    def pages(self, what, **q):
        out = {}
        while True:
            x = self.get(what, limit=10000, **q)
            for s, v in (x.get(what) or {}).items():
                out.setdefault(s, []).extend(v)
            if not x.get("next_page_token"):
                return out
            q["page_token"] = x["next_page_token"]


def clock_of(t):
    """the minute of the New York day of UTC texts"""
    x = pd.DatetimeIndex(pd.to_datetime(list(t), utc=True, format="ISO8601")).tz_convert("America/New_York")
    return np.asarray(x.hour * 60 + x.minute)


def first_minute(minutes, high, line, a, b):
    """the first minute from a to before b with a price at the line; -1 without one"""
    k = np.flatnonzero((np.asarray(minutes) >= a) & (np.asarray(minutes) < b) & (np.asarray(high, float) >= line * (1 - 1e-9))); return int(np.min(np.asarray(minutes)[k])) if len(k) else -1


def utc(day, minute):
    return (pd.Timestamp("1970-01-01") + pd.Timedelta(days=int(day), minutes=int(minute))).tz_localize("America/New_York").tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")


def one_day(api, g):
    """(first full-market minute, first IEX minute, the name that worked) of the rows of one day. A stock is asked for only around its spark: sparks of the same hour go together"""
    out = {i: [-1, -1, ""] for i in g.index}; day = int(g["day"].iloc[0]); date = str((pd.Timestamp("1970-01-01") + pd.Timedelta(days=day)).date())
    for _, h in g.groupby(g["m5"] // 60):
        a, b = int(h["m5"].min()), int(h["m5"].max()) + 5 + WAIT
        for name, extra in (("symbol_day", {"asof": date}), ("symbol", {})):                  # the ticker of that day; without bars, the ticker of today
            r = h[np.array([out[i][0] < 0 for i in h.index]) & h[name].notna().to_numpy()]
            for feed in ("sip", "iex"):
                r = r if feed == "sip" else r[[out[i][0] >= 0 for i in r.index]]
                if not len(r) or (feed == "iex" and b <= 480):                                # IEX opens at 8:00
                    continue
                got = api.pages("bars", symbols=",".join(sorted(set(r[name]))), timeframe="1Min", start=utc(day, a), end=utc(day, b), feed=feed, adjustment="raw", **extra)
                for i, x in r.iterrows():
                    v = got.get(x[name]) or []; m, hi = clock_of([y["t"] for y in v]) if v else [], [y["h"] for y in v]
                    if feed == "iex":
                        out[i][1] = first_minute(m, hi, x["line"], out[i][0], out[i][0] + WAIT + 1)
                    elif (k := first_minute(m, hi, x["line"], x["m5"], x["m5"] + 5)) >= 0:
                        out[i] = [k, -1, name]
    return [tuple(out[i]) for i in g.index]


def one_trade(api, x):
    """the first IEX trade at the line, odd lots included, from the spark's minute on: the minute, -1 without one"""
    date = str((pd.Timestamp("1970-01-01") + pd.Timedelta(days=int(x["day"]))).date()); s = x[x["how"]]; q = {"asof": date} if x["how"] == "symbol_day" else {}
    v = api.pages("trades", symbols=s, start=utc(x["day"], x["sip"]), end=utc(x["day"], x["sip"] + WAIT + 1), feed="iex", **q).get(s) or []
    return first_minute(clock_of([y["t"] for y in v]) if v else [], [y["p"] for y in v], x["line"], x["sip"], x["sip"] + WAIT + 1)


def table(S, col="iex"):
    """shares of the rows whose IEX print came within 1, 2, 5, 15 minutes"""
    d = np.where(S[col] >= 0, S[col] - S["sip"], 999); n = len(S)
    return {"n": n, **{"within_%d" % k: round(float((d <= k).mean()), 4) if n else None for k in (1, 2, 5, 15)}, "minutes_earlier_median_when_seen_in_15": float(np.median(15 - d[d <= 15])) if (d <= 15).any() else None}


def tables(S, col="iex"):
    S = S[S["sip"] >= 0]; m = S["sip"]; by = lambda v, e: {k: table(g, col) for k, g in S.groupby(pd.cut(v, e[0], labels=e[1], right=False), observed=False)}
    reg = (m >= 570) & (m < 960); r = S[reg]
    return {"all_hours": table(S, col), "4:00-8:00": table(S[m < 480], col), "8:00-9:30": table(S[(m >= 480) & (m < 570)], col), "regular_hours": table(r, col), "by_hour": by(m, HOURS), "by_dollars_so_far": by(S["usd"], DOLLARS), "by_value": by(S["mcap"], SIZES),
            "regular_by_dollars": {k: table(g, col) for k, g in r.groupby(pd.cut(r["usd"], DOLLARS[0], labels=DOLLARS[1], right=False), observed=False)}, "by_quarter": {str(k): table(g, col) for k, g in S.groupby(pd.PeriodIndex(pd.to_datetime(S["day"], unit="D"), freq="Q"))}}


def clock(box, api=None, minutes=330):
    S = pd.read_parquet(box.get(HOME + "sample.parquet")); api = api or Alpaca(); t0 = time.time(); got = []
    for _, g in S.groupby("day"):
        got += list(zip(g.index, one_day(api, g)))
        if time.time() - t0 > 60 * minutes:
            raise TimeoutError("too slow")
    S[["sip", "iex", "how"]] = pd.DataFrame([x for _, x in got], index=[i for i, _ in got], columns=["sip", "iex", "how"]).reindex(S.index)
    k = S.index[S["a"] & (S["sip"] >= 480)][:TRADES]; S["iex_trade"] = -1; S.to_parquet("/tmp/clock.parquet"); box.file("/tmp/clock.parquet", "clock.parquet")
    for i in k:
        S.at[i, "iex_trade"] = one_trade(api, S.loc[i])
    A, W = S[S["a"]], S[S["w"]]; T = S.loc[k]; bad = lambda x: int((x["sip"] < 0).sum())
    S.to_parquet("/tmp/clock.parquet"); box.file("/tmp/clock.parquet", "clock.parquet")
    box.put("result.json", {"rules": "scripts/fast_clock/RULES.md", "calls": api.calls, "drawn": {"all": len(A), "watch": len(W)}, "not_reproduced": {"all": bad(A), "watch": bad(W)}, "ticker_of_today": int((S["how"] == "symbol").sum()), "months": int(pd.PeriodIndex(pd.to_datetime(A["day"], unit="D"), freq="M").nunique()),
                            "all": tables(A), "watch": tables(W), "watch_top20": tables(S[S["top20"] & (S["a"] | S["w"])]), "trades_beside": {"with_trades": tables(T, "iex_trade"), "the_same_with_bars": tables(T)}})


def main(step):
    from box import Box

    class Mine(Box):
        def file(self, path, name):
            self.api.upload_file(path_or_fileobj=path, path_in_repo=HOME + name, repo_id=REPO, repo_type="dataset")

        def put(self, name, obj):
            open("/tmp/out.json", "w").write(json.dumps(obj, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)) if isinstance(obj, dict) else str(obj)); self.file("/tmp/out.json", name)
    box = Mine()
    try:
        {"sparks": make_sparks, "clock": clock}[step](box); print("STORED")
    except BaseException as e:
        box.put("log_%s.txt" % step, traceback.format_exc()); print(type(e).__name__); sys.exit(1)


if __name__ == "__main__":
    main(sys.argv[1])
