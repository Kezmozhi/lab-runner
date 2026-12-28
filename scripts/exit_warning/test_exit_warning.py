"""Tests of exit_warning.py on made-up data; nothing in it is real. usage: python3 test_exit_warning.py   (the exit code decides)"""
import json, os, sys, tempfile
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exit_warning as T

CAL = pd.bdate_range("2023-08-01", "2026-01-09"); N, S = len(CAL), 300; DAY = lambda t, hm: CAL[t] + pd.Timedelta(hours=hm // 100, minutes=hm % 100)
CLOCK = np.array([240 // 5, 330 // 5, 420 // 5, 540 // 5, 715 // 5, 780 // 5])                                    # bars at 8:00, 9:30, 11:00, 13:00, 15:55 and 17:00, as slots from 4:00


def world(seed=1, fall=1.0, rise=1.0, sale=1.0, filed_fall=1.0, sale_at=None, quality="exact", wild=None):
    """300 quiet stocks, a run every 26 sessions. After a sign the chance of a deep low or of a new high is multiplied by `fall` and `rise`, of a share sale by `sale`; after a sale a deep low by `filed_fall`.
    wild (chance of a stuck close in calm runs, in wild runs): volume stays high after every run, and half of the runs swing widely each day and see four times the deep lows and new highs; nothing else"""
    g = np.random.default_rng(seed); c = np.full((S, N), 2.0) * (1 + g.normal(0, 0.004, (S, N))); v = g.uniform(8e4, 1.2e5, (S, N)); lo, hi = np.full((S, N), 0.985), np.full((S, N), 1.015); bars, files, signs = np.zeros((S, N), bool), [], 0; where = []
    for s in range(S):
        for t in range(25 + s % 26, N - 1, 26):
            bars[s, max(t - 2, 0):min(t + 14, N)] = True; m = 1.4; where.append((s, t)); left = 0; sold = -99; rough = wild is not None and g.random() < 0.5; swing = 4 if rough else 1; stuck = 0.15 if wild is None else wild[int(rough)]
            c[s, t] = 2.0 * m; hi[s, t], v[s, t] = 1.1, 9e5
            if sale_at is None and g.random() < 0.10:
                files.append((s, DAY(t, 1130), quality)); sold = t
            if sale_at is not None:
                files.append((s, DAY(t + sale_at[0], sale_at[1]), quality))
            for k in range(1, 12):
                if t + k >= N:
                    break
                sign = k <= 5 and g.random() < stuck; m *= 1 + (g.uniform(-0.01, 0.01) if sign else g.choice([-0.08, 0.08])); m = min(max(m, 1.15), 1.38 * 1.2); u = t + k
                c[s, u], v[s, u] = 2.0 * m, (8e5 if sign or wild is not None else 2e5); boost = left > 0; after = 0 < u - sold <= 5; left -= 1
                if rough:
                    lo[s, u], hi[s, u] = 0.93, 1.07
                if g.random() < 0.02 * swing * (fall if boost else 1) * (filed_fall if after else 1):
                    lo[s, u] = 0.5
                if g.random() < 0.02 * swing * (rise if boost else 1):
                    hi[s, u] = 1.7
                if sale_at is None and sold < t and g.random() < 0.03 * (sale if boost else 1):
                    files.append((s, DAY(u, 1130), quality)); sold = u
                if sign:
                    left = 5
            if t + 12 < N:                                                                                       # back to the old level, below the line of a new touch
                c[s, t + 12:min(t + 14, N)] = 2.0 * 1.1
    return dict(c=c, v=v, lo=lo, hi=hi, bars=bars, files=files, scale=np.ones((S, N)), where=where)


def write(w, f, more=()):
    """the files as the archive writes them: daily prices and volumes adjusted, five-minute bars as traded"""
    p = lambda n: os.path.join(f, n.replace("/", "_")); s, t = np.repeat(np.arange(S), N), np.tile(np.arange(N), S); c, k = w["c"].ravel(), w["scale"].ravel(); name = np.array(["S%03d" % i for i in range(S)], object)
    P = pd.DataFrame({"sid": name[s], "date": CAL[t], "h": c * w["hi"].ravel(), "l": c * w["lo"].ravel(), "c": c, "raw_c": c * k, "v": w["v"].ravel(), "n": 500.0, "dv": c * w["v"].ravel(), "traded": True}); P = P[~np.isin(s * N + t, [a * N + b for a, b in w.get("gone", [])])]
    P.to_parquet(p(T.FILES["prices"])); U = pd.DataFrame({"stock_id": name[s], "sid": name[s], "symbol": name[s], "date": CAL[t], "sec_type": "common", "is_dup": False, "mcap": 5e6 + 1e5 * s, "spac_shell": False, "member": "in"}); U.to_parquet(p(T.FILES["universe"]))
    pd.DataFrame({"sid": ["S000"], "date": [CAL[3]], "kind": ["bad print (one-day)"]}).to_parquet(p(T.FILES["fixes"]))
    pd.DataFrame(w.get("halts", [("S000", DAY(5, 1000), DAY(5, 1005))]), columns=["stock_id", "public_time", "resume_time"]).to_parquet(p(T.FILES["halts"]))
    a, b = np.nonzero(w["bars"]); a, b = np.repeat(a, 6), np.repeat(b, 6); x = np.tile(np.arange(6), len(a) // 6); C, K = w["c"][a, b], w["scale"][a, b]; h, l = np.where(x == 3, w["hi"][a, b], 1.004), np.where(x == 3, w["lo"][a, b], 0.996); touch = np.zeros((S, N), bool)
    for i, j in w["where"]:
        touch[i, j] = True
    prior = np.where(touch[a, b] & (x < 2), 0.72, 1.0)                                                            # on the day of the run the first two bars still stand at the old price: the touch comes at 11:00
    B = pd.DataFrame({"stock_id": name[a], "symbol": name[a], "ts": CAL[b] + pd.to_timedelta(240 + 5 * CLOCK[x], unit="m"), "h": C * h * prior * K, "l": C * l * prior * K, "c": C * prior * K, "vw": C * prior * (h + l) / 2 * K, "v": 3e4 / K}); B["vw"] = B["c"]; m = B["ts"].dt.strftime("%Y-%m")
    for y in T.BAR_MONTHS + ["2026-01"]:
        B[m == y].to_parquet(p(T.FILES["bars"] % y))
    F = pd.DataFrame(w["files"], columns=["s", "at", "ts_quality"]); F = pd.DataFrame({"stock_id": name[F["s"].astype(int)], "accession": ["A%06d" % i for i in range(len(F))], "form": "424B5", "items": None, "public_time": F["at"], "ts_quality": F["ts_quality"]})
    quiet = pd.DataFrame([(name[i], "Q%03d%03d" % (i, j), "10-Q", None, CAL[j] + pd.Timedelta(hours=17), "exact") for i in range(S) for j in range(0, N, 60)], columns=F.columns); early = quiet[quiet["accession"].str.endswith("000")].assign(accession=lambda x: "E" + x["accession"], public_time=pd.Timestamp("2023-07-03"))
    pd.concat([F, quiet, early]).to_parquet(p(T.FILES["filings"])); pd.DataFrame({"accession": F["accession"], "source": "form", "type": "offering_priced", "public_time": F["public_time"]}).to_parquet(p(T.FILES["signals"]))
    pd.DataFrame({"evidence_id": ["X:1"], "accession": ["none"], "form": ["8-K"], "public_time": [CAL[9]]}).to_parquet(p(T.FILES["releases"])); pd.DataFrame({"accession": ["none"], "public_time": [CAL[9]]}).to_parquet(p(T.FILES["eightk"]))
    pd.DataFrame({"evidence_id": ["X:1"], "kind": ["pros"], "resale": [False]}).to_parquet(p(T.FILES["wording"])); return p


def run(w, draws=200):
    with tempfile.TemporaryDirectory() as f:
        out = os.path.join(f, "out.json"); T.main(write(w, f), out, min_priced=50, draws=draws); return json.load(open(out))


Q1, Q2, Q3 = "question_1_the_sign", "question_2_share_sales", "question_3_after_the_filing"
SPIKE = lambda r, k="spike session to one session later", x="share sale": r[Q2]["spikes"][k][x]

# a planted warning is found, with the size it was given; and more sales after the sign
base = world(1, fall=3.0, sale=3.0); r = run(base); a = r[Q1]["deciding"]
assert r[Q1]["answer"] == "WARNING" and 1.8 < a["fall"]["times"] < 3.2 and 0.7 < a["rise"]["times"] < 1.3, r[Q1]
assert sum(r[Q1]["quarters_1.3_times"].values()) >= 6 and not {"2025Q3", "2025Q4"} & set(r[Q1]["quarters"])
assert r[Q2]["after_the_sign"]["share sale"]["times"] > 1.5 and r[Q1]["beside"]["heavy volume, price moved, against neither"]["fall"].get("few")          # heavy volume always came with a stuck price here
x = json.dumps(r); assert "S0" not in x and "2025-0" not in x and "A0" not in x                                                                             # totals only: no stock, no day, no filing

# nothing planted: nothing found, in none of the questions
r = run(world(2)); assert r[Q1]["answer"] == "NO WARNING" and 0.75 < r[Q1]["deciding"]["fall"]["times"] < 1.25, r[Q1]["deciding"]
assert r[Q3]["answer"] in ("NO WARNING", "TOO FEW", "OPEN") and 0.7 < r[Q3]["deciding"]["fall"]["times"] < 1.3, r[Q3]["deciding"]
s = SPIKE(r); assert 0.10 < s["share"] < 0.17 and s["like"] < 0.03 and s["with_a_sale"] + s["without"] == s["spikes"] and r[Q2]["filings"]["sales_by_time"].keys() == {"exact"}, s

# a stock that only swings more, both ways, is no warning
r = run(world(3, fall=3.0, rise=3.0)); assert r[Q1]["answer"] == "ONLY WIDE SWINGS", r[Q1]["deciding"]

# volume stays high after every run and only the swings differ: no warning, whether the stuck close is more common in calm runs or in wild ones. The first draft is fooled by it
DRAFT = "the first draft: 5 times the volume before the run, the day's range not matched"
r = run(world(8, wild=(0.35, 0.10))); a = r[Q1]; assert a["answer"] != "WARNING" and 0.75 < a["deciding"]["fall"]["times"] < 1.25 and 0.75 < a["deciding"]["rise"]["times"] < 1.25 and a["beside"][DRAFT]["fall"]["times"] < 0.85, (a["answer"], a["deciding"], a["beside"][DRAFT])
r = run(world(8, wild=(0.10, 0.35))); a = r[Q1]; assert a["answer"] != "WARNING" and 0.75 < a["deciding"]["fall"]["times"] < 1.25 and 0.75 < a["deciding"]["rise"]["times"] < 1.25 and a["beside"][DRAFT]["fall"]["times"] > 1.15, (a["answer"], a["deciding"], a["beside"][DRAFT])

# falls after a filed sale are found, from the first price after it
r = run(world(4, filed_fall=4.0)); assert r[Q3]["deciding"]["fall"]["times"] > 1.8 and r[Q3]["answer"] == "WARNING" and r[Q3]["deciding"]["fall"]["interval_90"][0] > 1.1, r[Q3]

# splits inside the windows (a reverse split 1 for 20, a forward split 3 for 1) change no number but the count of splits
w = dict(base, scale=base["scale"].copy()); g = np.random.default_rng(5)
for i, t in base["where"][::3]:
    w["scale"][i, :min(t + int(g.integers(-10, 9)), N)] *= g.choice([0.05, 3.0])
b, r = run(base), run(w); assert b[Q1]["deciding"] == r[Q1]["deciding"] and b[Q1]["quarters"] == r[Q1]["quarters"] and b[Q2] == r[Q2] and b[Q3] == r[Q3]
assert r[Q1]["counts"]["with_the_sign"]["split_near"] > 100 and b[Q1]["counts"]["with_the_sign"]["split_near"] == 0 and r[Q1]["beside"]["windows without a split"]["fall"]["cases"] < b[Q1]["deciding"]["fall"]["cases"]

# a filing the evening before the spike does not count as after it; the morning of the spike session does, but stands as filed before the touch
r = run(world(6, sale_at=(-1, 1800))); s = SPIKE(r); assert s["share"] == 0 and SPIKE(r, "evening before the spike session")["share"] == 1 and r[Q3]["a_sale_already_filed_before_the_first_30"] == r[Q3]["runs"], s
r = run(world(6, sale_at=(0, 700))); assert SPIKE(r)["share"] == 1 and r[Q3]["a_sale_already_filed_before_the_first_30"] == r[Q3]["runs"] and r[Q3]["answer"] == "TOO FEW"
r = run(world(6, sale_at=(1, 1800))); assert SPIKE(r)["share"] == 1 and SPIKE(r, "two to five sessions later")["share"] == 0 and 0.99 < r[Q3]["first_sale_after_the_first_30"] / r[Q3]["runs"] <= 1          # the runs of the last session have no next day

# only the date is known: counted apart, never as a sale and never in question 3
r = run(world(6, sale_at=(1, 2200), quality="date only (conservative)")); assert SPIKE(r)["share"] == 0 and SPIKE(r, x="only the date is known")["share"] == 1 and SPIKE(r, x="share sale or perhaps one")["share"] == 1
assert r[Q3]["first_sale_without_an_exact_time"] > 0.99 * r[Q3]["runs"] and r[Q3]["first_sale_after_the_first_30"] == 0
r = run(world(6, sale_at=(-1, 1800), quality="stored (late, never early)")); assert SPIKE(r, "evening before the spike session")["share"] == 0 and SPIKE(r, "evening before the spike session", "time too vague to say")["share"] == 1          # 13:00 to 18:00: before or after the close?

# the pieces on a small panel
def small(change=lambda w: None):
    w = world(1); change(w); cut = lambda x, c: x[x[c] < T.END]
    with tempfile.TemporaryDirectory() as f:
        p = write(w, f); q = lambda n: pd.read_parquet(p(T.FILES[n])); m = T.panel(cut(q("prices"), "date"), cut(q("universe"), "date"), q("fixes"), q("halts"), 50)
        return T.touches(m, lambda: (pd.read_parquet(p(T.FILES["bars"] % x)) for x in T.BAR_MONTHS)), w


m, w = small(); i, t = T.runs(m); assert {(int(a), int(b)) for a, b in zip(i, t)} == {(a, b) for a, b in w["where"] if b < len(m["cal"]) and m["inside"][b]} and (m["first"][i, t] == CLOCK[2]).all()
assert not (m["inside"][(CAL[:len(m["cal"])] > "2025-05-30") & (CAL[:len(m["cal"])] < "2025-07-01")]).any() and m["cal"].max() < T.END
R = T.sessions_after(m); L = T.signs(R); one = R[L["case"] & (R["k"] >= 1)]; assert one["run"].is_unique and ((one["of_run"] >= 0.5) & (one["move"].abs() <= 0.05)).all()
first = one.set_index("run")["k"]; x = R[L["like"] & (R["k"] >= 1)]; assert (x["k"] < x["run"].map(first).fillna(9)).all()                                     # a run with a later sign is like until then
assert set(x["run"]) & set(first[first > 1].index) and x["run"].isin(first.index).sum() == sum(R.loc[(R["k"] >= 1) & R["run"].isin(first.index), "k"] < R.loc[(R["k"] >= 1) & R["run"].isin(first.index), "run"].map(first))
e = R[R["quarter"] == "2025Q4"]; assert not e["ends"].all() and e.loc[~e["ends"], ["fall", "rise", "fall_seen"]].isna().all().all()                              # a window that reaches 2026 has no outcome

r0, k0 = [(a, b) for a, b in w["where"] if b > 60][0]
def jump(w):                                                                                                                                                # an unrecorded split: ten times the price on flat trading
    w["c"][r0, k0 + 3:] *= 10; w["v"][r0, k0 + 3:] /= 10
m, _ = small(jump); assert m["part"][r0, k0 + 3] == m["part"][r0, k0 + 2] + 1 and not m["touch"][r0, k0 + 3]; R = T.sessions_after(m); x = R[(R["i"] == r0) & (R["t"] == k0)]; assert x["k"].max() == 2 and x["fall"].isna().all()
def early(w):                                                                                                                                               # the same 8 sessions before the run: its normal volume stands on two scales, so it is no run of the count
    w["c"][r0, k0 - 8:] *= 10; w["v"][r0, k0 - 8:] /= 10
m, _ = small(early); a, b = T.runs(m); assert not ((a == r0) & (b == k0)).any() and m["touch"][r0, k0]
def gap(w):                                                                                                                                                 # two sessions without a bar or a trade
    w["gone"] = [(r0, k0 + 3), (r0, k0 + 4)]; w["bars"][r0, k0 + 3:k0 + 5] = False
m, _ = small(gap); R = T.sessions_after(m); x = R[(R["i"] == r0) & (R["t"] == k0)].set_index("k"); assert 3 not in x.index and x.loc[[0, 1, 2], "fall"].isna().all() and x["ends"].all() and x.loc[1, "fall_seen"] in (0, 1)
def halt(w):                                                                                                                                                # halted before the close, not resumed that day: a frozen price
    w["halts"] = [("S%03d" % r0, DAY(k0 + 2, 1000), DAY(k0 + 3, 1000)), ("S%03d" % r0, DAY(k0 + 4, 1000), DAY(k0 + 4, 1010))]
m, _ = small(halt); R = T.sessions_after(m); assert list(R.loc[(R["i"] == r0) & (R["t"] == k0), "k"]) == [0, 1, 3, 4, 5]

K = {"key": np.array([1, 3, 10, 192 + 2, 2 * 192 + 1, 10 * 192 + 5]), "usd": np.array([5e3, 100.0, 5e3, 5e3, 5e3, 5e3])}                                                # the first price: $2,000 or more, from the slot on, by the next session, of the same series (10 sessions a series)
assert list(T.first_price(K, 10, np.zeros(5, int), np.array([0, 0, 0, 1, 8]), np.array([0, 2, 11, 3, 0]))) == [0, 2, 3, 4, -1]

assert list(T.slot_after([690, 691, 695, 200, 1199])) == [91, 92, 92, 0, 193]                                                                                  # filed 11:30: the bar of 11:35, never an earlier one

K = {"key": np.array([90, 91, 92, 93, 191, 192 + 5]), "usd": np.array([5e3, 5e3, 1e2, 5e3, 5e3, 5e3]), "c": np.array([10.0, 8.0, 1.0, 4.0, 5.0, 2.0])}; f = pd.DatetimeIndex(["2024-01-02 11:37", "2024-01-02 11:40:00", "2024-01-02 21:00", "2024-01-02 11:32"]); z = np.zeros(4, int)
assert np.allclose(T.gap_over(K, 5, z, z, f, z, np.ones(4, bool), np.zeros((1, 5), int)), [-0.6, -0.5, -0.6, np.nan], equal_nan=True)                                               # from the last bar that had ended to the first that began later; the bar that holds the filing is neither; none before: no gap

F = pd.DataFrame([("a", "424B5", None), ("b", "424B5", None), ("c", "424B5", None), ("d", "424B4", None), ("e", "424B4", None), ("f", "424B3", None), ("g", "8-K", "1.01,9.01"), ("h", "8-K", "3.02"), ("i", "8-K", "1.01"), ("j", "8-K", "1.01"), ("k", "6-K", None), ("l", "6-K", None), ("m", "8-K", "8.01"), ("n", "8-K", "1.01, 3.02"), ("o", "8-K", "1.01")], columns=["accession", "form", "items"])
G = pd.DataFrame([("a", "form", "offering_priced"), ("b", "form", "atm_program"), ("c", "form", "prospectus_other"), ("d", "form", "offering_priced"), ("e", "form", "offering_priced"), ("f", "form", "resale_prospectus"), ("g", "text", "private_placement"), ("j", "text", "partnership"), ("k", "text", "registered_direct"), ("m", "text", "offering_closed"), ("o", "text", "equity_line"), ("h", "news", "offering_priced")], columns=["accession", "source", "type"])
assert list(T.kinds(F, G, {"e"}, {"g", "j", "k", "l", "m", "n", "o"})) == ["prospectus", "programme", "unclear", "prospectus", "unclear", "none", "agreement", "unregistered", "unclear", "none", "foreign", "none", "unclear", "unregistered", "programme"]          # a programme is never a sale

big = dict(cases=600, stocks=250, times=1.5, interval_90=[1.2, 1.9]); up = dict(times=1.0, interval_90=[0.8, 1.2]); q = lambda n: {i: dict(cases=50, times=1.4 if i < n else 1.0) for i in range(9)}
assert [T.verdict(big, up, q(6)), T.verdict(big, dict(times=1.6, interval_90=[1.3, 2]), q(6)), T.verdict(dict(big, cases=499), up, q(9)), T.verdict(dict(big, times=1.1, interval_90=[1.05, 1.29]), up, q(9))] == ["WARNING", "ONLY WIDE SWINGS", "TOO FEW", "NO WARNING"]
assert {T.verdict(big, dict(times=1.2, interval_90=[1.0, 1.4]), q(6)), T.verdict(big, up, q(5)), T.verdict(dict(big, interval_90=[1.1, 2]), up, q(9)), T.verdict(dict(big, times=1.2, interval_90=[0.9, 1.5]), up, q(0)), T.verdict(big, {}, q(6)), T.verdict(dict(big, times=None), up, q(6))} == {"OPEN"}
assert T.against(np.r_[np.ones(9, bool), np.zeros(50, bool)], np.r_[np.zeros(9, bool), np.ones(50, bool)], np.zeros(59, int), np.arange(59), np.ones(59), 0) == {"cases": 9, "few": True}

# a second run is refused before a single file is asked for; a day of 2026 stops the program
class Hub:
    def __init__(self, there):
        self.there, self.sent = there, 0
    def file_exists(self, *a, **k):
        return self.there
    def upload_file(self, **k):
        self.sent += 1; self.there = True
def never(p):
    raise AssertionError("a file was asked for")
def stops(word, f):
    try:
        f()
    except T.Stop as e:
        assert str(e) == word, e; return
    raise AssertionError("not stopped: " + word)
hub = Hub(True); stops("REFUSED", lambda: T.once(hub, never, "/nowhere")); assert hub.sent == 0
with tempfile.TemporaryDirectory() as f:
    p = write(world(7), f); hub = Hub(False); T.once(hub, p, f, min_priced=50, draws=20); assert hub.sent == 1; stops("REFUSED", lambda: T.once(hub, never, f)); assert hub.sent == 1
    P = pd.read_parquet(p(T.FILES["prices"])); assert P["date"].max() >= T.END; stops("A_DAY_OF_2026", lambda: T.panel(P, pd.read_parquet(p(T.FILES["universe"])), None, None))
    x = pd.read_parquet(p(T.FILES["filings"])); x.assign(stock_id="nobody").to_parquet(p(T.FILES["filings"])); stops("NO_SHARE_SALES_FOUND", lambda: T.main(p, f + "/r", min_priced=50, draws=20)); x.drop(columns="ts_quality").to_parquet(p(T.FILES["filings"])); stops("COLUMNS_DIFFER", lambda: T.main(p, f + "/r", min_priced=50, draws=20))
print("ok")
