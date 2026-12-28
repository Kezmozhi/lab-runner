"""Re-starts, and all lists together: the two counts of RULES.md. Reads stored rows of amendment 111's round 2 once and stores one table of totals in the private archive. Public print: one word."""
import json, os
import numpy as np, pandas as pd

ROUND = "a111_rounds_v2/round_2/"
FILES = {"result": ROUND + "result.json", **{k: ROUND + "parts/" + k + ".parquet" for k in ("day_all_rows", "night_all_rows", "day_scores", "night_scores")}}
OUT = "restart_looks_v1/result.json"
CAL_FIRST, CAL_LAST = pd.Timestamp("2024-04-01"), pd.Timestamp("2025-06-30")                 # what the stored files hold; never a list day after it
FIRST, LAST = pd.Timestamp("2024-07-02"), pd.Timestamp("2025-05-30")                         # the sessions of the two counts: both lists exist on each of them
CLOSED = ["2024-05-27", "2024-06-19", "2024-07-04", "2024-09-02", "2024-11-28", "2024-12-25", "2025-01-01", "2025-01-09", "2025-01-20", "2025-02-17", "2025-04-18", "2025-05-26", "2025-06-19"]
CAP, WINDOW, NEAR, BESIDE = 60e6, 5, 10, (5, 10, 20)
MORNING, EVENING, NIGHT_END = 9 * 60 + 25, 20 * 60 + 40, 20 * 60
TOTALS, PLACES, DRAWS, SEED, PURGE = (30, 60, 100, 150), 20, 1000, 20261228, 5
LINE_A, LINE_B, LINE_60, LINE_150 = 0.25, 9.0, 0.15, 0.30
ZERO, NEVER, KEY = pd.Timestamp("2024-01-01"), 1 << 21, 1 << 22                              # times are whole minutes since ZERO; NEVER = no such time
KNOWN = {"events": 9215, "V1": 672, "V4": 650}                                               # all six quarters, Day, under $60M: is it the right stored result?


class NotReproducedError(Exception): pass
class CalendarError(Exception): pass
class DataError(Exception): pass
class DoneBeforeError(Exception): pass


def calendar():
    d = pd.bdate_range(CAL_FIRST, CAL_LAST)
    return d[~d.isin(pd.DatetimeIndex(CLOSED))]


def minutes(x):
    t = pd.DatetimeIndex(x); m = np.full(len(t), NEVER)
    ok = ~t.isna(); m[ok] = ((t[ok] - ZERO) // pd.Timedelta(minutes=1)).to_numpy()
    return m


def session_of(m, cal):
    """the session number of a time in minutes; NEVER gives the end of the calendar"""
    return np.searchsorted(minutes(cal), m, "right") - 1


def check_calendar(rows, cal):
    for k, d in rows.items():
        have = pd.DatetimeIndex(np.sort(d["date"].unique()))
        if len(have) != len(cal) or not (have == cal).all():
            raise CalendarError(k)
        if d.duplicated(["stock", "date"]).any():
            raise DataError(k)


# ---------------------------------------------------------------- round 2's own way of counting, made again
def place(s, v):
    """round 2's place: the share of the day's rows of the same own model at or below the row"""
    g = s.groupby(["date", "own"])[v]
    return g.rank() / g.transform("count")


def round2_events(rows, days, minute):
    """one stock's first touch, counted once; a new one begins when the stock had no touching row in the 4 sessions before. rows: with sess"""
    d = rows[rows["date"].isin(days) & (rows["already"] != 1) & (rows["touch30"] == 1)].sort_values(["stock", "sess"])
    d = d[(d["stock"] != d["stock"].shift()) | (d["sess"] - d["sess"].shift() > WINDOW - 1)]
    touch, start = minutes(d["first_touch"]), minutes(d["first_10"])
    return pd.DataFrame({"stock": d["stock"].to_numpy(), "at": minutes(d["date"]) + minute, "touch": touch, "start": np.where(start == NEVER, touch, start), "mcap": d["mcap"].to_numpy(float)})


def round2_table(rows, scores, line):
    """{size: (events, {list: {rows: {depth: (held up to the touch, named before the first +10%)}}})} on the list days that round 2 judged"""
    minute = MORNING if line == "day" else EVENING
    s = scores[scores["V1"].notna()]
    days = np.sort(s.loc[s["base"] == "dxt", "date"].unique() if line == "day" else s["date"].unique())
    s = s.assign(V1=place(s, "V1"), V4=place(s, "V4"))[s["date"].isin(days)]
    ev, at = round2_events(rows, days, minute), minutes(days) + minute
    first, last = np.searchsorted(at, ev["at"], "left"), np.searchsorted(at, ev["touch"], "right") - 1
    before = np.minimum(np.searchsorted(at, ev["start"], "left") - 1, last)
    names = pd.Index(np.sort(rows["stock"].unique())); who = names.get_indexer(ev["stock"])
    size = {"under $60M": (ev["mcap"] < CAP).to_numpy(), "all": np.ones(len(ev), bool)}; out = {z: (int(m.sum()), {}) for z, m in size.items()}
    for v in ("V1", "V4", "range1"):
        for kind in ("all_rows", "fresh_rows"):
            x = s[s[v].notna() & (s["fresh"].astype(bool) | (kind == "all_rows"))].sort_values(["date", v, "stock"], ascending=[True, False, True], kind="stable")
            R = np.full((len(days), len(names)), np.inf, "float32")
            R[np.searchsorted(days, x["date"].to_numpy()), names.get_indexer(x["stock"])] = x.groupby("date").cumcount() + 1
            best = []
            for end in (last, before):
                b = np.full(len(ev), np.inf)
                for k in range(WINDOW + 1):
                    m = first + k <= end; b[m] = np.minimum(b[m], R[(first + k)[m], who[m]])
                best.append(b)
            for z, m in size.items():
                out[z][1].setdefault(v, {})[kind] = {n: tuple(int((b[m] <= n).sum()) for b in best) for n in (10, 20, 50, 100)}
    return out


def reproduce(rows, scores, result):
    """stops the program unless round 2's stored numbers to 30 June 2025 come out again, every one"""
    six = result["new_spikes"]["day"]; e = six["events"]["under $60M"]
    f = lambda v: round(six["table"]["under $60M"][v]["fresh_rows"]["20"]["named_before_the_start"] * e)
    if (e, f("V1"), f("V4")) != tuple(KNOWN.values()):
        raise NotReproducedError("another result file")
    n = 0
    for line in ("day", "night"):
        said, mine = result[line]["new_spikes_to_30_June_2025"], round2_table(rows[line], scores[line], line)
        for z, (events, lists) in mine.items():
            if events != said["events"][z]:
                raise NotReproducedError("events")
            for v, kinds in lists.items():
                for kind, depths in kinds.items():
                    for d, got in depths.items():
                        x = said["table"][z][v][kind][str(d)]
                        if any(abs(a * events - b) > 1e-6 * max(events, 1) for a, b in zip((x["held"], x["named_before_the_start"]), got)):
                            raise NotReproducedError("lists")
                        n += 2
    return {"numbers_equal": n, **{line + "_events_under_60M": int(result[line]["new_spikes_to_30_June_2025"]["events"]["under $60M"]) for line in ("day", "night")}}


# ---------------------------------------------------------------- quiet sessions, touches, spikes
class World:
    """the stored rows of both lines as one table and, per stock and session, what was seen. w = the first session of a row's window (Day: its own day; Night: the session after)"""
    def __init__(self, rows, cal):
        self.cal, self.T = cal, minutes(cal); n = len(cal)
        self.names = pd.Index(np.sort(np.unique(np.concatenate([rows[k]["stock"].unique() for k in rows]))))
        a = []
        for line, shift, minute in (("night", 1, EVENING), ("day", 0, MORNING)):
            d = rows[line]
            a.append(pd.DataFrame({"s": self.names.get_indexer(d["stock"]), "w": cal.get_indexer(pd.DatetimeIndex(d["date"])) + shift, "at": minutes(d["date"]) + minute, "night": line == "night", "touch30": (d["touch30"] == 1).to_numpy(), "touch": minutes(d["first_touch"]),
                                   "known": minutes(d["first_known_touch"]), "ten": minutes(d["first_10"]), "mcap": d["mcap"].to_numpy(float), "already": (d["already"] == 1).to_numpy(), "broken": ((d["crosses_a_split"] == 1) | (d["splits_contradict"] == 1) | ~(d["close"] > 0)).to_numpy(), "lost": d["sessions_not_covered"].to_numpy(float)}))
        a = self.a = pd.concat(a, ignore_index=True)
        if (a["touch30"] & ((a["touch"] == NEVER) | (a["known"] == NEVER))).any():
            raise DataError("a touch without its time")
        ok, covered = (~a["broken"] & (a["lost"] == 0)).to_numpy(), np.zeros((len(self.names), n + WINDOW + 1), bool)
        past = np.zeros((len(self.names), n + WINDOW + 1), bool); past[a["s"][ok], a["w"][ok] + WINDOW - 1] = True      # known by the end of that session: the window that ends with it missed none
        for k in range(WINDOW):                                                              # a session is covered when any window that holds it misses no session
            covered[a["s"][ok], a["w"][ok] + k] = True
        quiet, q = np.zeros((len(self.names), n), bool), a[a["night"] & ~a["broken"] & (a["w"] < n)]      # a full session without a print 10% above the close before, looked for from that close on
        end = self.T[q["w"].to_numpy()] + NIGHT_END
        quiet[q["s"], q["w"]] = q["ten"].to_numpy() >= end
        z = np.zeros((len(self.names), 1), int); self.Q_past = np.concatenate([z, (quiet & past[:, :n]).cumsum(1)], 1)
        quiet &= covered[:, :n]
        self.Q = np.concatenate([np.zeros((len(self.names), 1), int), quiet.cumsum(1)], 1)      # Q[s, c] = quiet sessions of the stock before session c
        k = a[a["touch30"]]
        self.known = np.unique(k["s"].to_numpy(np.int64) * KEY + k["known"].to_numpy())

    def last_touch(self, s, t):
        """the time at which the stock's last +30% touch up to t was complete (line and $10,000); -1 without one"""
        s = np.asarray(s, np.int64); i = np.searchsorted(self.known, s * KEY + np.asarray(t), "right") - 1
        x = self.known[np.maximum(i, 0)] if len(self.known) else np.zeros(len(s), np.int64)
        return np.where((i >= 0) & (x // KEY == s), x % KEY, -1)

    def cooled(self, s, t, q, Q=None):
        """(sessions from the last complete touch up to t to session q, or 0 when no full quiet session lies between them; the time of that touch)"""
        n, last, q, Q = len(self.cal), self.last_touch(s, t), np.asarray(q), self.Q if Q is None else Q
        p = np.where(last >= 0, session_of(last, self.cal), n)
        quiet = np.where(p + 1 < q, Q[s, np.minimum(q, n)] - Q[s, np.minimum(p + 1, n)], 0)
        return np.where((last >= 0) & (quiet > 0), q - p, 0), last

    def spikes(self, first, last):
        """every spike whose first list day lies in sessions first to last. A touching row opens one when
        - no row of its stock with a window that begins in the 4 sessions before touches (round 2's rule), or
        - it is a re-start: list time after the open spike's touch, and between the last complete touch and the new start a full quiet session.
        The start is round 2's: the first print 10% above the close before the first list day. After a spike that close can be the high one, and a stock that fell and then rose 40% would count as not
        begun. So for a spike after a touch and a quiet session the start is the first print up to the touch that stands 10% above the close before ANY of its list days (never later than round 2's)"""
        a = self.a.sort_values(["s", "at"], kind="stable").reset_index(drop=True); S, A_, ten = (a[c].to_numpy() for c in ("s", "at", "ten"))
        d = a[a["touch30"] & ~a["already"] & (a["w"] <= last)]; i = d.index.to_numpy()
        s, w, at, touch = (d[c].to_numpy() for c in ("s", "w", "at", "touch")); strict = touch.copy(); ten_seen = np.zeros(len(d), bool)
        for k in range(2 * WINDOW + 1):
            j = np.minimum(i + k, len(a) - 1); ten_seen |= (S[j] == s) & (A_[j] <= touch) & (ten[j] <= touch); strict = np.where((S[j] == s) & (A_[j] <= touch), np.minimum(strict, ten[j]), strict)
        plain = np.where(d["ten"] == NEVER, touch, d["ten"]); far, known = self.cooled(s, strict, session_of(strict, self.cal)); start = np.where(far > 0, strict, plain)
        new, again = np.zeros(len(d), bool), np.zeros(len(d), bool); one, seen, opened = -1, 0, 0
        for i in range(len(d)):
            if s[i] != one or w[i] - seen > WINDOW - 1:
                new[i] = True
            elif far[i] > 0 and at[i] > opened and known[i] >= opened:
                new[i] = again[i] = True
            if new[i]:
                opened = touch[i]
            one, seen = s[i], w[i]
        e = pd.DataFrame({"s": s, "w": w, "at": at, "touch": touch, "start": start, "round_2s_start": plain, "mcap": d["mcap"].to_numpy(), "far": far, "rose_10": ten_seen, "only_by_the_restart_rule": again})[new]
        return e[e["w"] >= first].reset_index(drop=True)


# ---------------------------------------------------------------- lists and what they catch
class Lists:
    """who is shown when. E: evening lists (20:40 before session w), D: the Day list (9:25 of session w); a mark per stock and session"""
    def __init__(self, W, first, last):
        self.W, self.first, self.last = W, first, last; n = len(W.cal)
        self.eve, self.day = np.r_[-1, W.T[:-1] + EVENING], W.T + MORNING; self.shape = (len(W.names), n)

    def windows(self, ev):
        """per spike the sessions whose lists count: (first, last before the start, last up to the touch), evening and morning"""
        out, lim = [], (self.first, self.last)
        for t in (self.eve, self.day):
            a = np.maximum(np.searchsorted(t, ev["at"], "left"), lim[0]); z = np.minimum(np.searchsorted(t, ev["touch"], "right") - 1, lim[1])
            out.append((a, np.minimum(np.searchsorted(t, ev["start"], "left") - 1, z), z))
        return out

    def caught(self, E, D, ev, win):
        """per spike: (named before the first +10%, named before +30%)"""
        s, got = ev["s"].to_numpy(), []
        C = [np.concatenate([np.zeros((self.shape[0], 1), np.int16), M.cumsum(1, dtype=np.int16)], 1) if M is not None else None for M in (E, D)]
        for k in (1, 2):
            g = np.zeros(len(ev), bool)
            for c, x in zip(C, win):
                if c is not None:
                    g |= (x[k] >= x[0]) & (c[s, np.maximum(x[k], 0) + 1] > c[s, np.minimum(x[0], self.shape[1])])
            got.append(g)
        return got

    def order(self, d, key):
        """per session the stock numbers, best first; equal values in the order of the stocks"""
        d = d.sort_values(["w", key, "s"], ascending=[True, False, True], kind="stable"); s, w = d["s"].to_numpy(), d["w"].to_numpy()
        a = np.searchsorted(w, np.arange(self.shape[1] + 1)); return [s[a[i]:a[i + 1]] for i in range(self.shape[1])]

    def share(self, evening, quota, morning, total, sessions=None):
        """the places of a day: the evening lists take turns, each up to its quota; a name that is there is skipped (one name, one place). In the morning the Day lists take turns until the total is reached.
        Places that an evening list cannot fill go to the Day lists. Returns E, D, the places used"""
        E, D, used = np.zeros(self.shape, bool), np.zeros(self.shape, bool), 0
        for w in range(self.first, self.last + 1) if sessions is None else sessions:
            there = set()
            for lists, quotas, M, room in ((evening, quota, E, total), (morning, [total] * len(morning), D, total)):
                at, n = [0] * len(lists), [0] * len(lists); going = [i for i in range(len(lists)) if quotas[i] > 0]
                while going and len(there) < room:
                    for i in list(going):
                        x = lists[i][w]
                        while at[i] < len(x) and x[at[i]] in there:
                            at[i] += 1
                        if at[i] == len(x):
                            going.remove(i); continue
                        there.add(x[at[i]]); M[x[at[i]], w] = True; n[i] += 1
                        if n[i] == quotas[i]:
                            going.remove(i)
                        if len(there) == room:
                            break
            used += len(there)
        return E, D, used


def quotas(total, k):
    """equal shares of k lists; the places left over go to the first lists"""
    return [total // k + (i < total % k) for i in range(k)]


def answer(line, x):
    """yes: the whole interval stands at or above the line; no: all of it below; else open"""
    return "open" if x is None else "yes" if x[1] >= line else "no" if x[2] < line else "open"


def drawn(top, below, weeks=None, draws=2000):
    """top over below, sums per session, with its 90% interval: blocks of 5 sessions in a row drawn anew"""
    top, below = np.asarray(top, float), np.asarray(below, float); n = len(top)
    if not below.sum():
        return None
    k = np.arange(n) // 5; a, b = np.bincount(k, top), np.bincount(k, below); g = np.random.default_rng(SEED).integers(0, len(a), (draws, len(a))); x = a[g].sum(1) / np.maximum(b[g].sum(1), 1)
    return [float(top.sum() / below.sum()), float(np.percentile(x, 5)), float(np.percentile(x, 95))]


def numbers(got, m):
    n = int(m.sum())
    return {"spikes": n, "before_10": int(got[0][m].sum()), "before_30": int(got[1][m].sum()), "share_before_10": float(got[0][m].mean()) if n else None, "share_before_30": float(got[1][m].mean()) if n else None}


def candidates(W, scores):
    """ranked Night rows whose stock has cooled: its last complete touch lies at most 10 sessions back, with a full quiet session since. Known at 20:40 of the evening before session w"""
    d = scores[scores["range1"].notna()]
    d = pd.DataFrame({"s": W.names.get_indexer(d["stock"]), "w": W.cal.get_indexer(pd.DatetimeIndex(d["date"])) + 1, "at": minutes(d["date"]) + EVENING, "range1": d["range1"].to_numpy(float), "mcap": d["mcap"].to_numpy(float)})
    far, _ = W.cooled(d["s"].to_numpy(), d["at"].to_numpy(), d["w"].to_numpy(), W.Q_past)
    return d[(far >= 1) & (far <= NEAR)].reset_index(drop=True)


def question_1(W, L, ev, old, C, draws):
    out = {"a": {}, "b": {}}
    for size, cap in (("under $60M", CAP), ("under $300M", np.inf)):
        f = lambda e: {"spikes": int(len(e)), **{"within_%d" % n: float(((e["far"] >= 1) & (e["far"] <= n)).mean()) if len(e) else None for n in BESIDE}}
        cut = lambda e: e if cap == np.inf else e[e["mcap"] < cap]
        e = cut(ev); out["a"][size] = {**f(e), "of_them_seen_only_by_the_restart_rule": int(e["only_by_the_restart_rule"].sum()), "round_2s_own_new_spikes_Day": f(cut(old))}
        c = cut(C); c = c[(c["w"] >= L.first) & (c["w"] <= L.last)].reset_index(drop=True); win = L.windows(e); every = np.ones(len(e), bool)
        def of(take, win=win):
            M = np.zeros(L.shape, bool); M[c["s"][take], c["w"][take]] = True; n = int(take.sum()); g = L.caught(M, None, e, win)
            return {"places": n, **numbers(g, every), "per_100_before_10": float(100 * g[0].sum() / n) if n else None, "per_100_before_30": float(100 * g[1].sum() / n) if n else None}
        def first(key):
            o = np.lexsort((c["s"], key, c["w"])); w = c["w"].to_numpy()[o]; t = np.zeros(len(c), bool); t[o] = np.arange(len(c)) - np.searchsorted(w, w, "left") < PLACES; return t
        rng, z = np.random.default_rng(SEED), []
        for _ in range(draws):
            r = of(first(rng.random(len(c)))); z.append((r["per_100_before_10"], r["per_100_before_30"]))
        z, ok = np.array(z, float), len(c) > 0
        spread = lambda x: [float(x.mean()), float(np.percentile(x, 5)), float(np.percentile(x, 95))] if ok else None
        n = L.last - L.first + 1; per = lambda w, m=None: np.bincount(np.asarray(w)[slice(None) if m is None else m] - L.first, minlength=n)[:n]; near = ((e["far"] >= 1) & (e["far"] <= NEAR)).to_numpy(); t = first(-c["range1"].to_numpy())
        M = np.zeros(L.shape, bool); M[c["s"][t], c["w"][t]] = True; hit = L.caught(M, None, e, win)[0]
        out["a"][size]["within_10_and_10%_above_a_close_before"] = drawn(per(e["w"], near & e["rose_10"].to_numpy()), per(e["w"])); per_place = drawn(per(e["w"], hit), per(c["w"], t))
        out["b"][size] = {"interval_per_100_before_10": [100 * v for v in per_place] if per_place else None, "the_list": of(first(-c["range1"].to_numpy())), "at_random": {"per_100_before_10": spread(z[:, 0]), "per_100_before_30": spread(z[:, 1]), "draws": draws}, "all_candidates": of(np.ones(len(c), bool)), "the_list_with_round_2s_start": of(first(-c["range1"].to_numpy()), L.windows(e.assign(start=e["round_2s_start"]))), "candidates_a_day": float(len(c) / (L.last - L.first + 1)), "days_with_fewer_than_20": int((np.bincount(c["w"], minlength=L.shape[1])[L.first:L.last + 1] < PLACES).sum())}
    out["deepest_fall_within_5_sessions"] = "not stored in round 2's rows"
    b, z = out["b"]["under $60M"], out["b"]["under $60M"]["at_random"]["per_100_before_10"]; got = answer(LINE_B, b["interval_per_100_before_10"])
    if got == "yes" and (z is None or not b["the_list"]["per_100_before_10"] > z[2]):
        got = "open" if b["days_with_fewer_than_20"] > (L.last - L.first + 1) / 2 else "no"      # too few candidates: the list is all of them and no draw can differ
    out["lines"] = {"a": answer(LINE_A, out["a"]["under $60M"]["within_10_and_10%_above_a_close_before"]), "b": got}
    return out


def question_2(W, L, ev, C, scores):
    out, small = {}, (ev["mcap"] < CAP).to_numpy(); e = ev[small].reset_index(drop=True); win = L.windows(e); every, again = np.ones(len(e), bool), ((e["far"] >= 1) & (e["far"] <= NEAR)).to_numpy()
    half = L.first + (L.last - L.first + 1) // 2; early, late = (e["w"] < half - PURGE).to_numpy(), (e["w"] >= half).to_numpy()
    def lists(v, line, cap):
        s = scores[line]; s = s[s[v].notna()]; s = s.assign(p=place(s, v)); s = s[s["fresh"].astype(bool) & (s["mcap"] < cap if cap < np.inf else True)]
        return L.order(pd.DataFrame({"s": W.names.get_indexer(s["stock"]), "w": W.cal.get_indexer(pd.DatetimeIndex(s["date"])) + (line == "night"), "p": s["p"]}), "p")
    for name, night, days, cap in (("main: V1, all sizes compete", "V1", ["V1"], np.inf), ("light: V4, all sizes compete", "V4", ["V4"], np.inf), ("four lists: Night V1, Day V1, Day V4, re-start", "V1", ["V1", "V4"], np.inf), ("V1, only names under $60M", "V1", ["V1"], CAP), ("V4, only names under $60M", "V4", ["V4"], CAP)):
        c = C if cap == np.inf else C[C["mcap"] < cap]; evening, morning = [lists(night, "night", cap), L.order(c, "range1")], [lists(v, "day", cap) for v in days]; r = out[name] = {}
        for N in TOTALS:
            q = quotas(N, 2 + len(days)); eq = [q[0], q[-1]]; E, D, used = L.share(evening, eq, morning, N); g = L.caught(E, D, e, win); R = np.zeros(L.shape, bool); H = np.zeros(L.shape, bool)
            for w in range(L.first, L.last + 1):
                R[evening[1][w][:eq[1]], w] = True; H[evening[0][w][:eq[0]], w] = True
            x = r[str(N)] = {"places": N * (L.last - L.first + 1), "places_filled": used, "equal": numbers(g, every), "interval_before_10": drawn(*(np.bincount(e["w"].to_numpy()[m] - L.first, minlength=L.last - L.first + 1) for m in (g[0], every))), "equal_with_round_2s_start": numbers(L.caught(E, D, e, L.windows(e.assign(start=e["round_2s_start"]))), every), "of_the_restarts": numbers(g, again), "of_the_others": numbers(g, ~again), "each_list_by_its_first_names": {k: numbers(L.caught(a, b, e, win), every) for k, a, b in (("night", E & H, None), ("re-start", E & R, None), ("day", None, D))}}
            if len(days) > 1:
                continue
            fit, alone = [], {}
            for i in range(11):                                                              # shares in tenths: Night i, re-start j, Day the rest
                for j in range(11 - i):
                    one = {(10, 0): "night", (0, 10): "re-start", (0, 0): "day"}.get((i, j))
                    E, D, filled = L.share(evening, [N * i // 10, N * j // 10], morning if i + j < 10 else [], N)
                    g = L.caught(E, D, e, win); fit.append((-int(g[0][early].sum()), max(i, j, 10 - i - j) - min(i, j, 10 - i - j), i, j, numbers(g, late)))
                    if one:
                        alone[one] = {"places_filled": filled, **numbers(g, every)}
            b = min(fit, key=lambda t: t[:4]); E, D, _ = L.share(evening, eq, morning, N)
            x["one_list_alone_with_all_places"] = alone
            x["shares_learned_on_the_first_half"] = {"night": b[2] / 10, "re-start": b[3] / 10, "day": (10 - b[2] - b[3]) / 10, "second_half": b[4], "equal_shares_second_half": numbers(L.caught(E, D, e, win), late), "learned_from_spikes": int(early.sum())}
    out["lines"] = {v: {"15%_at_60": answer(LINE_60, out[k]["60"]["interval_before_10"]), "30%_at_150": answer(LINE_150, out[k]["150"]["interval_before_10"])} for v, k in (("V4 decides", "light: V4, all sizes compete"), ("V1 beside", "main: V1, all sizes compete"))}
    return out


def counts(rows, scores, result, draws=DRAWS):
    cal = calendar(); check_calendar(rows, cal)
    rows = {k: d.assign(sess=cal.get_indexer(pd.DatetimeIndex(d["date"]))) for k, d in rows.items()}
    again = reproduce(rows, scores, result)
    scores = {k: s.merge(rows[k][["stock", "date", "mcap"]], on=["stock", "date"], how="left", validate="one_to_one") for k, s in scores.items()}
    first, last = cal.get_loc(FIRST), cal.get_loc(LAST); W = World(rows, cal); L = Lists(W, first, last); ev = W.spikes(first, last)
    old = round2_events(rows["day"], cal[(cal >= "2024-07-01") & (cal <= LAST)], MORNING); old = old[old["at"] >= W.T[first]]
    b = np.minimum(old["start"], old["touch"]).to_numpy(); old["far"] = W.cooled(W.names.get_indexer(old["stock"]), b, session_of(b, cal))[0]
    C = candidates(W, scores["night"])
    out = {"note": "Research only, not trading advice. Workshop months, read before: a diagnosis, never a proof. Rules: scripts/restart_looks/RULES.md", "sessions": int(last - first + 1), "first_session": str(FIRST.date()), "last_session": str(LAST.date()), "round_2_again": again,
           "spikes": {z: {"spikes": int(len(x)), "a_session": float(len(x) / (last - first + 1))} for z, x in (("under $60M", ev[ev["mcap"] < CAP]), ("under $300M", ev))}, "question_1": question_1(W, L, ev, old, C, draws), "question_2": question_2(W, L, ev, C, scores)}
    return out


# ---------------------------------------------------------------- files
ROWS = ["stock", "date", "close", "mcap", "touch30", "already", "sessions_not_covered", "crosses_a_split", "splits_contradict", "first_touch", "first_10", "first_known_touch"]
SCORES = ["stock", "date", "base", "own", "fresh", "range1", "V1", "V4"]


def load(get):
    rows, scores = {}, {}
    for line in ("day", "night"):
        for box, name, cols in ((rows, "_all_rows", ROWS), (scores, "_scores", SCORES)):
            d = pd.read_parquet(get(FILES[line + name]), columns=cols); d["stock"], d["date"] = d["stock"].astype(str), pd.to_datetime(d["date"]).astype("datetime64[ns]")
            if d["date"].max() > CAL_LAST:
                raise DataError("a list day after 30 June 2025")
            if d.duplicated(["stock", "date"]).any():
                raise DataError("a stock-day stands twice")
            box[line] = d[d["date"] >= CAL_FIRST].sort_values(["date", "stock"]).reset_index(drop=True)
    return rows, scores, json.load(open(get(FILES["result"])))


def main(exists, get, put, out, draws=DRAWS):
    """exists, get, put: the archive. Refuses when the result is there; asks again before it stores"""
    if exists(OUT):
        raise DoneBeforeError
    r = counts(*load(get), draws)
    text = json.dumps(r, indent=1, allow_nan=False)
    with open(out, "w") as f:
        f.write(text)
    if exists(OUT):
        raise DoneBeforeError
    put(out, OUT)


if __name__ == "__main__":
    from huggingface_hub import HfApi, hf_hub_download
    REPO, t = "Kemo2026/microcap-research-archive", os.environ["HF_TOKEN"]; api = HfApi(token=t)
    def fetch(p):
        if p not in FILES.values():
            raise DataError("a file that this count may not open")
        return hf_hub_download(REPO, p, repo_type="dataset", token=t)
    main(lambda p: api.file_exists(REPO, p, repo_type="dataset"), fetch, lambda a, b: api.upload_file(path_or_fileobj=a, path_in_repo=b, repo_id=REPO, repo_type="dataset"), "/tmp/result.json"); print("STORED")
