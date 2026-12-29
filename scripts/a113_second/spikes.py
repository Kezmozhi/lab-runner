"""Second program, amendment 113, part 1: spikes, starts and lists, written from the words of the frozen text and of scripts/restart_looks/RULES.md alone. Pure functions. Research only, not trading advice.

A row: one stock, one list time. Night row of evening t: list time 20:40 of t, its window begins in session w = t + 1. Day row of f: list time 9:25 of f, w = f. A window holds sessions w to w + 4.
T  first print at +30% of the row's own price (first_touch), touching rows only.  K  the end of the bar with which line and $10,000 are both there.  F  first print 10% above the close before the row (first_10).
quiet session s: seen, and no print 10% above the close of s - 1, counted from that close on (so the evening of s - 1 belongs to s)."""
import numpy as np, pandas as pd

EVE, MORN, SPAN, NEAR, CAP = np.timedelta64(20 * 60 + 40, "m"), np.timedelta64(9 * 60 + 25, "m"), 5, 10, 60e6
NAT = np.datetime64("NaT", "ns")
EVENING_TOUCH_IS_NEXT = False                 # the text does not say to which session a touch after 16:05 belongs; both readings are counted

FULL_DAY_QUIET, START_ON_ITS_DAY = True, True         # a full session ends at 20:00: a print of its own evening spoils it too (as well as the next one); a start at 17:00 lies on its own day
ALREADY = "opens none"                         # "left out" of touches altogether; "opens none": opens no spike and is a touch all the same; "counts": like any other row


class Stock:
    """the rows of one stock, both lines, in the order of their list times"""
    def __init__(self, g, cal):
        self.cal = cal; n = len(cal); night = g["night_line"].to_numpy(bool); d = g["date"].to_numpy("datetime64[ns]"); i = cal.get_indexer(pd.DatetimeIndex(d))
        if (i < 0).any():
            raise ValueError("a row on a day that is no session")
        self.at, self.w = d + np.where(night, EVE, MORN), i + night
        o = np.argsort(self.at, kind="stable"); self.at, self.w, night, i = self.at[o], self.w[o], night[o], i[o]; self.night = night
        x = lambda c: g[c].to_numpy()[o]
        self.hit = x("touch30").astype(float) == 1; stood = self.stood = x("already").astype(float) == 1; self.blank = np.isnan(x("touch30").astype(float)); self.row = g.index.to_numpy()[o]; self.T, self.K, self.F = (x(c).astype("datetime64[ns]") for c in ("first_touch", "first_known_touch", "first_10")); self.mcap = x("mcap").astype(float)
        lost, odd = x("sessions_not_covered").astype(float), (x("crosses_a_split").astype(float) == 1) | (x("splits_contradict").astype(float) == 1)
        # what is known of each session
        self.quiet, self.quiet_past = np.zeros(n + 6, bool), np.zeros(n + 6, bool); whole, whole_past = np.zeros(n + 6, bool), np.zeros(n + 6, bool)
        for w, l in zip(self.w, lost):
            if l == 0:
                whole[w:w + SPAN] = True; whole_past[w + SPAN - 1] = True
        for w, f, k, u in zip(self.w[night], self.F[night], lost[night], odd[night]):          # the night row of s - 1 looks from the close of s - 1 on
            up = not np.isnat(f) and (self.day_no if FULL_DAY_QUIET else self.session)(f) <= w
            if not up and not u and np.isfinite(k):
                self.quiet[w] = whole[w]; self.quiet_past[w] = whole_past[w]
        self.night_f = dict(zip(self.w[night].tolist(), self.F[night]))
        self.hit &= ~(stood & (ALREADY != "counts"))                                              # amendment 111, section 1: a Night row that stood at the line when the list was made is not judged
        self.done = np.sort(self.K[(self.hit | (stood & (x("touch30").astype(float) == 1) & (ALREADY == "opens none"))) & ~np.isnat(self.K)])

    def session(self, t):
        """the session to which a print belongs: after 20:00 none is printed, and the evening after the close of s - 1 belongs to s only for the word quiet, so evening prints are counted as s here"""
        d = np.datetime64(t, "D").astype("datetime64[ns]"); i = int(self.cal.searchsorted(pd.Timestamp(d)))
        m = (t - d) / np.timedelta64(1, "m")
        return i + 1 if m >= self.close(i) + 5 else i

    HALF = {pd.Timestamp(x) for x in ("2024-07-03", "2024-11-29", "2024-12-24", "2025-07-03")}

    def close(self, i):
        return 780 if i < len(self.cal) and self.cal[i] in self.HALF else 960

    def day_no(self, t):
        """the calendar session of a moment"""
        return int(self.cal.searchsorted(pd.Timestamp(np.datetime64(t, "D"))))

    def last_done(self, t):
        """the last complete touch known at t, or NaT"""
        k = np.searchsorted(self.done, t, side="right")
        return self.done[k - 1] if k else NAT

    def rested(self, t, q, past=False):
        """(sessions from the last complete touch known at t to session q, a quiet session strictly between?)"""
        k = self.last_done(t)
        if np.isnat(k):
            return None, False
        a = (self.session if EVENING_TOUCH_IS_NEXT else self.day_no)(k - np.timedelta64(300, "s")); Q = self.quiet_past if past else self.quiet
        return q - a, bool(Q[a + 1:q].any())

    def begin(self, r, end):
        """the start of the spike that row r opens and that touches at `end`: (round 2's, that of a spike after a touch and a quiet session)"""
        f = self.F[r]; first = f if not np.isnat(f) and f <= end else end
        mine = np.flatnonzero((np.arange(len(self.at)) >= r) & (self.at < end)); fs = self.F[mine]; fs = fs[~np.isnat(fs)]; fs = fs[fs <= end]
        return first, min([first, *fs]) if len(fs) else first

    def rose(self, r, end):
        """did a print up to the touch stand 10% above the close before one of the list days?"""
        f = self.F[r:][self.at[r:] <= end]; f = f[~np.isnat(f)]; return (f <= end).any()

    def classes(self):
        """section 2.2, per row in the order of the list times: 0 begun, 1 low base, 2 yes, 3 not known, 4 no; and the number of its spike"""
        e = self.spikes(); ats = np.array([x["at"] for x in e], "datetime64[ns]"); c, k = np.full(len(self.at), 4), np.full(len(self.at), -1)
        for r in range(len(self.at)):
            i = int(np.searchsorted(ats, self.at[r], side="right")) - 1; x = e[i] if i >= 0 else None; touch = self.hit[r]; ahead = x is not None and self.at[r] < x["start"] and not self.stood[r]
            if self.stood[r] or (touch and self.at[r] >= x["start"]):
                c[r] = 0
            elif (touch and (np.isnat(self.F[r]) or self.F[r] > self.T[r])) or (ahead and not x["rose"]):
                c[r] = 1
            elif ahead:
                c[r] = 2
            elif self.blank[r]:
                c[r] = 3
            k[r] = i if touch or ahead else -1
        return c, k

    def spikes(self):
        out, before, open_T = [], None, None
        for r in np.flatnonzero(self.hit):
            first, any_ = self.begin(r, self.T[r]); far, rest = self.rested(any_, (self.day_no if START_ON_ITS_DAY else self.session)(any_)); new = before is None or self.w[r] - before > SPAN - 1; last = self.last_done(any_)
            if new or (self.at[r] > open_T and rest and last >= open_T):
                out.append(dict(w=int(self.w[r]), at=self.at[r], touch=self.T[r], start=any_ if rest else first, start_round2=first, rose=bool(self.rose(r, self.T[r])), mcap=self.mcap[r], restart=bool(rest and far <= NEAR), by_rule_2=not new)); open_T = self.T[r]
            before = self.w[r]
        return out


def world(night, day, cal):
    keep = ["stock", "date", "already", "touch30", "first_touch", "first_known_touch", "first_10", "mcap", "sessions_not_covered", "crosses_a_split", "splits_contradict"]
    d = pd.concat([night[keep].assign(night_line=True), day[keep].assign(night_line=False)], ignore_index=True)
    return {s: Stock(g, cal) for s, g in d.groupby("stock", sort=True)}


def all_spikes(W, first, last):
    """spikes whose first list day w lies in sessions first to last"""
    e = pd.DataFrame([dict(stock=s, **x) for s, S in W.items() if S.hit.any() for x in S.spikes()])
    return e[(e["w"] >= first) & (e["w"] <= last)].reset_index(drop=True)


def evening_of(cal, w):
    """the moment at which the evening list of session w is made"""
    return cal[np.asarray(w) - 1].to_numpy("datetime64[ns]") + EVE


def restart_state(W, night, cal):
    """per night row (session w): far, rested, not_begun, as known at 20:40 of the evening"""
    far, rest, calm = np.full(len(night), np.nan), np.zeros(len(night), bool), np.zeros(len(night), bool)
    w = cal.get_indexer(pd.DatetimeIndex(night["date"])) + 1; s = night["stock"].to_numpy()
    for r in range(len(night)):
        S = W[s[r]]
        t = S.cal[w[r] - 1].to_datetime64().astype("datetime64[ns]") + EVE
        f = S.night_f.get(int(w[r]), NAT); calm[r] = S.quiet_past[w[r] - 1] and (np.isnat(f) or f > t)
        if len(S.done):
            a, b = S.rested(t, w[r], True)
            if a is not None:
                far[r], rest[r] = a, b
    return pd.DataFrame({"far": far, "rested": rest, "not_begun": calm}, index=night.index)


def top(d, keys, n):
    """the first n of every session: keys = [(column, highest first?)], equal ones by stock"""
    o = np.lexsort([d["stock"].to_numpy(str)] + [(-d[c] if down else d[c]).to_numpy(float) for c, down in keys[::-1]] + [d["w"].to_numpy()]); x = d["w"].to_numpy()[o]
    return d.iloc[o[np.arange(len(o)) - np.searchsorted(x, x, side="left") < n]][["stock", "w"]]


def named(list_, ev, cal):
    """per spike (named before +10%, before +30%) by an evening list: stock and session w"""
    on = {}
    for s, w in zip(list_["stock"].tolist(), list_["w"].tolist()):
        on.setdefault(s, []).append(w)
    a, b = np.zeros(len(ev), bool), np.zeros(len(ev), bool)
    for i, (s, at, start, touch) in enumerate(zip(ev["stock"], ev["at"].to_numpy("datetime64[ns]"), ev["start"].to_numpy("datetime64[ns]"), ev["touch"].to_numpy("datetime64[ns]"))):
        for w in on.get(s, ()):
            t = cal[w - 1].to_datetime64().astype("datetime64[ns]") + EVE
            if t >= at:
                a[i] |= t < start; b[i] |= t <= touch
    return a, b


def interval(x, y, w, first, last, draws=2000, seed=20261228):
    """share of x less share of y on the same spikes, with its 90% interval: blocks of 5 sessions drawn anew"""
    b = (np.asarray(w) - first) // 5; n = (last - first) // 5 + 1; f = lambda v: np.bincount(b, np.asarray(v, float), n); d, m = f(x) - f(y), f(np.ones(len(b)))
    g = np.random.default_rng(seed).integers(0, n, (draws, n)); r = d[g].sum(1) / m[g].sum(1)
    return [float(d.sum() / m.sum()), float(np.percentile(r, 5)), float(np.percentile(r, 95))]
