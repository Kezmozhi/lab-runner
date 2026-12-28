"""False prints under the spike record: the check of RULES.md. Reads Alpaca's trades for each spike of 2 October 2023 to 31 December 2025 and asks whether the line still stands without bad trades.
Public print: one word (STORED, PART, SHORT, REFUSED, CHECK, ERROR). Nothing of 2026 is read. Of July to December 2025 only sums are kept, never a stock. Research only, not trading advice."""
import collections, concurrent.futures, datetime as dt, gzip, hashlib, json, math, os, re, sys, threading, time, traceback, urllib.error, urllib.parse, urllib.request
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ARCHIVE, OUT = "Kemo2026/microcap-research-archive", "false_prints_v1/"
CATALOGUE, LABELS, BARS = "spikes3y_a_v1/catalogue.parquet", "spike_groups_v1/labels.parquet", "full_real/intraday5m/%s.parquet"
URL = "https://data.alpaca.markets/v2/stocks/trades"
FIRST, LAST_NAMED, LAST = pd.Timestamp("2023-10-02"), pd.Timestamp("2025-06-30"), pd.Timestamp("2025-12-31")      # after LAST_NAMED: sums only
LEVELS, EXPECTED, SMALL = {"prev30": 1.3, "prev100": 2.0}, {"prev30": 13190, "prev100": 2749}, "under $60M"
START, USD, MOVED, SEED, LIKE = 1.1, 10000.0, 300, 20261228, 500
PART, THREADS, RATE, FLOOR, PAGE, TRIES = 400, 8, 170, 20, 10000, 8
TOTAL_MIN, RUN_MIN, LOST_MIN, LEAST = 330, 165, 15, 2000                                        # minutes of all runs, of one run, counted for a run that left no part; fewest spikes for a sample
LOW, HIGH, REBUILT, UNKNOWN = 0.01, 0.03, 0.95, 0.03

# ---------------------------------------------------------------- the codes, tape by tape (sources in RULES.md)
KINDS = {"cancelled": 1, "late or out of sequence": 2, "average price": 4, "prior reference price": 8, "derivatively priced": 16}
BESIDE = {"08:00 to 08:15 off exchange": 32, "special terms": 64, "corrected": 128}
MAIN, STRICT = sum(KINDS.values()), 255
FAULT = {t: {"Z": 2, "U": 2, "L": 2, "P": 8, "4": 16, **x} for t, x in {"A": {"B": 4}, "B": {"B": 4}, "C": {"W": 4, "G": 2}}.items()}      # B is an average price on tapes A and B, an ordinary bunched trade on C
SPECIAL = set("CNRHV7")                                                                          # other settlement, contingent, price variation: beside only
NO_HIGH, NO_VOLUME = set("ZUP4CNRHV7I") | set("MQ9"), set("MQ9")                                 # Alpaca's table: codes that leave a bar's high alone, and its volume
NORMAL = set("@ FTEKOX56YAD1B")


def codes(c, tape):
    """(may set a high, counts as volume, fault bits, codes the tables do not hold)"""
    f = FAULT.get(tape, FAULT["C"]); bits = 0; high = volume = True; unknown = 0
    for x in c:
        x = x or " "
        bits |= f.get(x, 0) | (64 if x in SPECIAL else 0)
        high &= not (x in NO_HIGH or f.get(x) == 4 or (x == "G" and tape == "C")); volume &= x not in NO_VOLUME
        unknown |= x not in f and x not in SPECIAL and x not in NORMAL and x not in NO_VOLUME and x != "I"
    return high, volume, bits, int(unknown)


def line(base, times):
    """the lowest price that stands on the line, as the spike study reads it: hundredths of a cent, exactly on it counts"""
    return math.ceil(base * times * 1e4 - 1e-3)


class Stop(RuntimeError):
    def __init__(self, word, why):
        super().__init__(why); self.word = word


# ---------------------------------------------------------------- one stock-day
class Day:
    """the trades of one stock-day, page by page: only those at or above the start line are kept, of the others counts and the five-minute highs"""
    def __init__(self, date, base, slot, levels, count_to):
        self.t0 = pd.Timestamp("%s 04:00" % str(pd.Timestamp(date).date()), tz="America/New_York").as_unit("ns").value
        self.low, self.lines = (line(base, START), {k: line(base, LEVELS[k]) for k in levels}) if levels else (10**15, {})
        self.begin, self.count_to, self.keep, self.n = 0 if slot is None else slot * 300, count_to, [], collections.Counter()
        self.high, self.with_cancelled, self.last, self.whole, self.cache = np.zeros(192, "int64"), np.zeros(192, "int64"), -1.0, False, {}

    def add(self, page):
        if not page:
            return
        look = []
        for b in page:
            k = (tuple(b.get("c") or ()), b.get("z") or "")
            if k not in self.cache:
                self.cache[k] = codes(*k)
            look.append(self.cache[k])
        t = (np.array([b["t"].rstrip("Z") for b in page], "datetime64[ns]").astype("int64") - self.t0) / 1e9
        p, s = np.rint(np.array([b["p"] for b in page], float) * 1e4).astype("int64"), np.array([b["s"] for b in page], float)
        high, volume, bits, unknown = (np.array(x) for x in zip(*look)); u = [b.get("u") or "" for b in page]
        bits = bits | np.array([{"canceled": 1, "incorrect": 1, "corrected": 128}.get(x, 0) for x in u]) | np.where(np.array([b.get("x") == "D" for b in page]) & (t >= 14400) & (t < 15300), 32, 0)
        inside = (t >= 0) & (t < 57600); self.last = max(self.last, float(t.max())); self.n["other u"] += sum(x not in ("", "canceled", "incorrect", "corrected") for x in u); self.n["unknown code"] += int(unknown.sum())
        c = inside & (t < self.count_to); self.n["trades"] += int(c.sum())
        for k, b in {**KINDS, **BESIDE}.items():
            self.n[k] += int((c & (bits & b > 0)).sum())
        slot = (t // 300).astype(int); a = inside & high & (s > 0)
        np.maximum.at(self.with_cancelled, slot[a], p[a]); a &= bits & 1 == 0; np.maximum.at(self.high, slot[a], p[a])
        k = inside & volume & (p >= self.low)
        self.keep.append(np.stack([t[k], p[k], s[k] * p[k] / 1e4, high[k], bits[k]]))

    def trades(self):
        return np.concatenate(self.keep, 1) if self.keep else np.zeros((5, 0))

    def holds(self, x, level, leave):
        """the line touched by a trade that may set a high, with $10,000 traded at or above it"""
        m = (x[4].astype(int) & leave == 0) & (x[1] >= self.lines[level])
        return bool((m & (x[3] > 0)).any() and x[2][m].sum() >= USD - 1e-6)

    def begins(self, x, leave):
        """seconds after 04:00 of the first price 10% up, looked for from the beginning of the record's own five minutes"""
        t = x[0][(x[4].astype(int) & leave == 0) & (x[3] > 0) & (x[1] >= self.low) & (x[0] >= self.begin)]
        return float(t.min()) if len(t) else math.inf

    def settled(self):
        """reading on cannot change an answer: the strictest choice still holds every line"""
        if self.last < self.count_to:
            return False
        x = self.trades()
        return all(self.holds(x, k, STRICT) for k in self.lines) and (not self.lines or self.begins(x, STRICT) < math.inf)


def judge(day, level, start_known):
    """one spike. Left out alone: which kinds end it by themselves"""
    x = day.trades(); b = x[4].astype(int); at = (x[1] >= day.lines[level]) & (x[3] > 0)
    out = {"spikes": 1}
    if not at.any():
        return {**out, "not reproduced": 1}
    out["touch gone without them"] = int(not (at & (b & MAIN == 0)).any())
    if not day.holds(x, level, 0):
        return {**out, "under $10,000 with every trade": 1}
    out["judged"], ok = 1, day.holds(x, level, MAIN)
    for k, v in BESIDE.items():
        out["vanished, also without: " + k] = int(not day.holds(x, level, MAIN | v))
    if not ok:
        alone = [k for k, v in KINDS.items() if not day.holds(x, level, v)]
        return {**out, "vanished": 1, **{"vanished by: " + k: 1 for k in alone or ["only several together"]}}
    out["stays"] = 1
    if start_known:
        t = day.begins(x, 0); moved = lambda leave: int(day.begins(x, leave) - t > MOVED) if t < math.inf else 0
        out["stays, start known"], out["start not in its five minutes"], out["moved"] = 1, int(not t < day.begin + 300), moved(MAIN)
        out["moved, also without: 08:00 to 08:15 off exchange"] = moved(MAIN | 32)
        out.update({"moved by: " + k: moved(v) for k, v in KINDS.items()} if out["moved"] else {})
        if out["moved"]:
            out["_new"] = day.begins(x, MAIN)
    return out


# ---------------------------------------------------------------- Alpaca
class Alpaca:
    def __init__(self, key, secret, opener=urllib.request.urlopen, sleep=time.sleep, clock=time.time):
        self.head = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret, "Accept-Encoding": "gzip"}
        self.open, self.sleep, self.clock, self.next, self.lock, self.calls = opener, sleep, clock, 0.0, threading.Lock(), 0

    def wait(self):
        with self.lock:
            at = max(self.next, self.clock()); self.next = at + 60 / RATE; self.calls += 1
        self.sleep(max(0.0, at - self.clock()))

    def hold(self, seconds):
        with self.lock:
            self.next = max(self.next, self.clock() + seconds)

    def get(self, q):
        for i in range(TRIES):
            self.wait()
            try:
                with self.open(urllib.request.Request(URL + "?" + urllib.parse.urlencode(q), headers=self.head), timeout=120) as r:
                    raw = r.read(); left = r.headers.get("X-RateLimit-Remaining"); reset = r.headers.get("X-RateLimit-Reset")
                    if left and reset and int(left) < FLOOR:
                        self.hold(min(61.0, max(1.0, float(reset) - self.clock() + 0.5)))
                    return json.loads(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)
            except urllib.error.HTTPError as e:
                if e.code in (400, 422):
                    return None                                                                  # the service does not take this symbol
                if e.code in (401, 403):
                    raise Stop("ERROR", "the service refused the key")
                self.hold(30) if e.code == 429 else self.sleep(5 * (i + 1))
            except Stop:
                raise
            except Exception:
                self.sleep(5 * (i + 1))
        raise Stop("ERROR", "no answer after %d tries" % TRIES)

    def fill(self, day, symbol, date, end):
        """from 04:00 on, until the answer is settled, else to `end` (seconds after 04:00)"""
        iso = lambda s: pd.Timestamp(day.t0 + int(s * 1e9), tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
        q = {"symbols": symbol, "start": iso(0), "end": iso(end), "feed": "sip", "asof": str(pd.Timestamp(date).date()), "sort": "asc", "limit": PAGE}
        while True:
            j = self.get(q)
            if j is None:
                day.whole = True; return day
            for page in (j.get("trades") or {}).values():
                day.add(page)
            token = j.get("next_page_token")
            if not token:
                day.whole = True; return day
            if token == q.get("page_token"):
                raise Stop("ERROR", "the same page twice")
            if day.settled():
                return day
            q["page_token"] = token


# ---------------------------------------------------------------- the stock-days
def ticker(s):
    """one spelling, as the spike study writes it"""
    return s.astype(str).str.strip().str.replace(r"~.*$", "", regex=True).str.replace("-", ".", regex=False).str.upper()


def spikes(path, expected):
    C = pd.read_parquet(path, columns=["definition", "first_of_its_episode", "ticker", "stock_id", "date", "size_group", "from_price", "start_time"])
    C = C[C["definition"].isin(list(LEVELS)) & C["first_of_its_episode"].astype(bool) & (C["size_group"] == SMALL)].copy(); C["date"] = pd.to_datetime(C["date"]).astype("datetime64[ns]").dt.normalize()
    if C["definition"].value_counts().to_dict() != expected:
        raise Stop("CHECK", "not the spikes of the record")
    if not ((C["date"] >= FIRST) & (C["date"] <= LAST)).all() or not (C["from_price"] > 0).all():
        raise Stop("CHECK", "a day outside the months, or no price")
    C["stock_id"], C["ticker"] = C["stock_id"].astype(str), ticker(C["ticker"]); hhmm = C["start_time"].fillna("").astype(str)
    C["slot"] = [None if not x else (int(x[:2]) * 60 + int(x[3:5]) - 240) // 5 for x in hhmm]
    return C


def stock_days(C, L):
    """one line a stock-day: spikes with their levels, then the like stock-days in a drawn order"""
    days = [{"stock_id": s, "date": d, "ticker": g["ticker"].iat[0], "base": float(g["from_price"].iat[0]), "slot": g["slot"].iat[0], "levels": sorted(g["definition"])} for (s, d), g in C.groupby(["stock_id", "date"])]
    L = L[(L["kind"] == "same-day alike") & (L["set_of"] == "spike30") & (L["view"] == SMALL) & L["slot"].notna()].copy(); L["stock_id"], L["date"] = L["stock_id"].astype(str), pd.to_datetime(L["f"]).astype("datetime64[ns]").dt.normalize()
    L = L[(L["date"] >= FIRST) & (L["date"] <= LAST)].drop_duplicates(["stock_id", "date"]).sort_values(["date", "stock_id"]).sample(frac=1, random_state=SEED).head(3 * LIKE)
    return days, [{"stock_id": s, "date": d, "ticker": None, "base": None, "slot": int(x), "levels": []} for s, d, x in zip(L["stock_id"], L["date"], L["slot"])]


def with_bars(days, like, get):
    """each stock-day gets the symbol under which the lab holds its bars and their five-minute highs; without bars the record's ticker is asked for. The first 500 like stock-days with bars are taken"""
    D = pd.DataFrame(days + like); month, found = D["date"].dt.strftime("%Y-%m"), {}
    for m in sorted(month.unique()):
        d = D[(month == m).to_numpy()]; B = pd.read_parquet(get(BARS % m), columns=["stock_id", "symbol", "ts", "h", "v"]); ts = pd.to_datetime(B["ts"]); ts = ts.dt.tz_localize(None) if ts.dt.tz is not None else ts
        B = B.assign(date=ts.dt.normalize().astype("datetime64[ns]"), slot=(ts.dt.hour * 60 + ts.dt.minute - 240) // 5, stock_id=B["stock_id"].astype(str), symbol=B["symbol"].astype(str))
        B = B[(B["slot"] >= 0) & (B["slot"] < 192) & (B["v"] > 0) & B["date"].isin(d["date"])]; B["ticker"] = ticker(B["symbol"])
        by_name, by_id = ({k: g for k, g in B[B[c].isin(set(d[c].dropna()))].groupby([c, "date"])} for c in ("ticker", "stock_id"))
        for i, t, s, f in zip(d.index, d["ticker"], d["stock_id"], d["date"]):
            g = by_name.get((t, f)); g = by_id.get((s, f)) if g is None else g
            if g is not None and g["symbol"].nunique() == 1:
                found[i] = (g["symbol"].iat[0].strip().replace("-", "."), {int(a): int(b) for a, b in zip(g["slot"], np.rint(g["h"].to_numpy(float) * 1e4))})
    out = []
    for i, d in enumerate(days + like):
        if i < len(days) or i in found:
            d["symbol"], d["bars"] = found.get(i, (d["ticker"], {})); out.append(d)
        if len(out) == len(days) + LIKE:
            break
    return out


def one(client, d):
    """(sums, lines for the private list)"""
    slot = None if d["slot"] is None or d["slot"] != d["slot"] else int(d["slot"])
    count_to = 0 if slot is None else (slot + 1) * 300
    day = client.fill(Day(d["date"], d["base"], slot, d["levels"], count_to), d["symbol"], d["date"], 57600 if d["levels"] else count_to)
    S, rows, named = collections.Counter(), [], d["date"] <= LAST_NAMED
    if slot is not None:                                                                         # the bad trades from 04:00 to the end of the start's five minutes, spikes and like stock-days alike
        who = "spike days" if d["levels"] else "like days"; S["trades|%s|stock-days" % who] += 1
        for k in ["trades"] + list(KINDS) + list(BESIDE):
            S["trades|%s|%s" % (who, k)] += day.n[k]; S["trades|%s|stock-days with: %s" % (who, k)] += int(day.n[k] > 0)
    S["trades|all|unknown code"] += day.n["unknown code"]; S["trades|all|other u"] += day.n["other u"]
    if d["levels"]:                                                                              # do the stored bars follow the table of codes, and do they hold cancelled prices?
        for s, h in d["bars"].items():
            if day.whole or (s + 1) * 300 <= day.last:
                same = lambda x: abs(x - h) <= max(1, 1e-6 * h)
                S["bars|compared"] += 1; S["bars|same high"] += int(same(day.high[s]))
                if day.with_cancelled[s] != day.high[s]:
                    S["bars|a cancelled price was the highest"] += 1; S["bars|and the bar holds it"] += int(same(day.with_cancelled[s]))
    for level in d["levels"]:
        r = judge(day, level, slot is not None); new = r.pop("_new", None)
        hour = "not known" if slot is None else "%02d:00" % (4 + slot // 12)
        for table in ("all|all", "hour|" + hour, "quarter|%dQ%d" % (d["date"].year, d["date"].quarter)):
            for k, v in r.items():
                S["%s|%s|%s" % (level, table, k)] += v
        if named and (r.get("vanished") or r.get("moved") or r.get("touch gone without them")):
            rows.append({"level": level, "ticker": d["symbol"], "stock_id": d["stock_id"], "date": str(d["date"].date()), "start_slot": slot, "what": [k for k, v in r.items() if v and k.startswith(("vanished", "moved", "touch"))], "new_start_seconds_after_4": new})
    return S, rows


# ---------------------------------------------------------------- the result
def wilson(k, n, z=1.96):
    if not n:
        return None
    p, d = k / n, 1 + z * z / n; m, h = (p + z * z / 2 / n) / d, z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / d
    return [max(0.0, m - h), min(1.0, m + h)]


def result(S, whole, info):
    T = {}
    for k, v in S.items():
        a = k.split("|"); x = T
        for y in a[:-1]:
            x = x.setdefault(y, {})
        x[a[-1]] = int(v)
    for level in LEVELS:
        for g in T.get(level, {}).values():
            for r in g.values():
                n = r.get("judged", 0); r["share vanished"] = r.get("vanished", 0) / n if n else None; r["95%"] = wilson(r.get("vanished", 0), n)
                m = r.get("stays, start known", 0); r["share moved"] = r.get("moved", 0) / m if m else None
    a, b = T.get("prev30", {}).get("all", {}).get("all", {}), T.get("bars", {}); n = a.get("spikes", 0)
    share, gap, same = a.get("share vanished"), a.get("not reproduced", 0) / n if n else 1.0, b.get("same high", 0) / b["compared"] if b.get("compared") else 0.0
    if share is None or gap > UNKNOWN or same < REBUILT:
        word = "no verdict"
    else:
        top = share if whole else a["95%"][1]                                                    # a sample is read at the careful end of its interval
        word = "closed" if top < LOW else "repair the record before any new count" if top > HIGH else "repair the record, no result is redone"
    return {"verdict": word, "whole_record": whole, "not_reproduced": gap, "bars_with_the_same_high": same, "tables": T, **info}


# ---------------------------------------------------------------- the job
def run(store, client, expected=EXPECTED, part=PART, clock=time.time, total=TOTAL_MIN, one_run=RUN_MIN, least=LEAST):
    t0 = clock(); minutes = lambda: (clock() - t0) / 60
    names = store.names()
    if "result.json" in names:
        raise Stop("REFUSED", "done before")
    read = lambda n: json.loads(store.get(n)); parts = {n: read(n) for n in names if re.fullmatch(r"parts/p\d{3}\.json", n)}
    spent = collections.Counter({read(n)["run"]: LOST_MIN for n in names if n.startswith("runs/")})
    for p in parts.values():
        spent[p["run"]] = max(spent[p["run"]], p["minutes"])
    limit = min(one_run, total - sum(spent.values())); me = "r%02d" % (len(spent) + 1)
    if limit >= LOST_MIN:
        store.put("runs/%s.json" % me, json.dumps({"run": me}).encode())
    cat, lab = store.archive(CATALOGUE), store.archive(LABELS); sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
    key = hashlib.sha256("".join(map(sha, [os.path.abspath(__file__), os.path.join(HERE, "RULES.md"), cat, lab])).encode()).hexdigest()
    if any(p["key"] != key for p in parts.values()):
        raise Stop("CHECK", "a stored part was made by another text, program or file")
    days, like = stock_days(spikes(cat, expected), pd.read_parquet(lab, columns=["kind", "set_of", "view", "stock_id", "f", "slot"]))
    n_days = len(days) + min(LIKE, len(like)); todo = None
    for k in range(math.ceil(n_days / part)):
        name = "parts/p%03d.json" % k
        if name in parts:
            continue
        if todo is None:
            if limit < LOST_MIN:
                break
            todo = with_bars(days, like, store.archive); order = np.random.default_rng(SEED).permutation(n_days)       # a drawn order: whatever is done when the time ends is a random sample
        if minutes() > limit - 12:                                                               # a part takes about 8 minutes
            break
        S, rows, calls, pool = collections.Counter(), [], client.calls, concurrent.futures.ThreadPoolExecutor(THREADS)
        try:
            for s, r in pool.map(lambda i: one(client, todo[i]) if i < len(todo) else (collections.Counter(), []), order[k * part:(k + 1) * part]):
                S.update(s); rows += r
        finally:
            pool.shutdown(cancel_futures=True)                                                   # one fault ends the part at once
        parts[name] = {"key": key, "run": me, "minutes": minutes(), "calls": client.calls - calls, "sums": dict(S), "rows": rows}
        store.put(name, json.dumps(parts[name]).encode())
    whole = len(parts) == math.ceil(n_days / part)
    if not whole and total - sum(spent.values()) - minutes() >= 2 * LOST_MIN:
        return "PART"
    S = collections.Counter()
    for p in parts.values():
        S.update(p["sums"])
    if not whole and S["prev30|all|all|spikes"] < least:
        return "SHORT"
    store.put("vanished.json", json.dumps([r for n in sorted(parts) for r in parts[n]["rows"]], indent=0).encode())      # private; 2 October 2023 to 30 May 2025 only
    store.put("result.json", json.dumps(result(S, whole, {"key": key, "requests": sum(p["calls"] for p in parts.values()), "parts": len(parts), "stock_days": n_days}), indent=1).encode())
    return "STORED"


class Hub:
    """the private archive: this job's own folder, and the files it names"""
    def __init__(self, token):
        from huggingface_hub import HfApi
        self.api, self.token = HfApi(token=token), token
        if self.api.repo_info(ARCHIVE, repo_type="dataset").private is not True:
            raise Stop("ERROR", "the archive is not private")

    def names(self):
        from huggingface_hub.utils import EntryNotFoundError
        try:
            return {x.path[len(OUT):] for x in self.api.list_repo_tree(ARCHIVE, path_in_repo=OUT.rstrip("/"), repo_type="dataset", recursive=True)}
        except EntryNotFoundError:
            return set()

    def archive(self, path):
        from huggingface_hub import hf_hub_download
        if path not in (CATALOGUE, LABELS) and not (path.startswith("full_real/intraday5m/202") and path[21:28] <= "2025-12") and not path.startswith(OUT):
            raise Stop("CHECK", "a file outside the rules")
        return hf_hub_download(ARCHIVE, path, repo_type="dataset", token=self.token)

    def get(self, name):
        return open(self.archive(OUT + name), "rb").read()

    def put(self, name, data):
        for i in range(5):
            try:
                return self.api.upload_file(path_or_fileobj=data, path_in_repo=OUT + name, repo_id=ARCHIVE, repo_type="dataset", commit_message="false prints: " + name)
            except Exception:                                                                    # another job may have written in between, or the hourly limit
                if i == 4:
                    raise
                time.sleep(30 * (i + 1))


def main():
    store = None
    try:
        store = Hub(os.environ["HF_TOKEN"]); word = run(store, Alpaca(os.environ["ALPACA_KEY_ID"], os.environ["ALPACA_SECRET"]))
    except BaseException as e:                                                                   # the public log gets the word; the archive the kind of the fault and its lines, never a message of a call
        word = getattr(e, "word", "ERROR"); where = ["%s:%d" % (f.name, f.lineno) for f in traceback.extract_tb(e.__traceback__)][-6:]
        try:
            if store is not None and word != "REFUSED":
                store.put("logs/%s.json" % dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ"), json.dumps({"word": word, "kind": type(e).__name__, "why": str(e) if isinstance(e, Stop) else "", "where": where}).encode())
        except Exception:
            pass
    print(word); sys.exit(0 if word in ("STORED", "PART") else 1)


if __name__ == "__main__":
    main()
