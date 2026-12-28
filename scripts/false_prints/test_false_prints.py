import contextlib, gzip, io, json, os, re, sys, tempfile, urllib.error, urllib.parse
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import false_prints as F

DAY = pd.Timestamp("2024-03-05"); NONE = ("@", "T")


def tr(clock, p, s, c=NONE, z="C", x="Q", u=None, day=DAY):
    t = pd.Timestamp("%s %s" % (day.date(), clock), tz="America/New_York").tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%S.123456789Z")
    return {"t": t, "p": p, "s": s, "c": list(c), "z": z, "x": x, "i": 1, **({"u": u} if u else {})}


def ask(trades, clock="08:00", level="prev30", known=True):
    h, m = map(int, clock.split(":")); slot = (h * 60 + m - 240) // 5
    d = F.Day(DAY, 1.0, slot if known else None, [level], (slot + 1) * 300); d.add(trades); d.whole = True
    return F.judge(d, level, known), d


quiet = [tr("07:00:00", 1.0, 500), tr("15:00:00", 1.02, 500)]
good = [tr("08:01:00", 1.12, 1000), tr("08:02:00", 1.35, 5000), tr("08:03:00", 1.36, 5000)]
r, _ = ask(quiet + good); assert r["stays"] and r["moved"] == 0 and r["judged"] and "vanished" not in r
for u in ("canceled", "incorrect"):                                                               # made only by a cancelled trade
    r, _ = ask(quiet + [tr("08:01:00", 1.4, 20000, u=u)]); assert r["vanished"] and r["vanished by: cancelled"] and r["touch gone without them"]
r, _ = ask(quiet + [tr("08:01:00", 1.4, 20000, u="corrected")]); assert r["stays"] and r["vanished, also without: corrected"] == 1      # the replacement is a valid trade; beside it is left out too
r, _ = ask(quiet + [tr("08:00:01", 1.5, 20000, ("@", "L"))]); assert r["vanished"] and r["vanished by: late or out of sequence"]            # a late report on an old price
r, _ = ask(quiet + [tr("08:00:01", 1.5, 20000, ("@", "T", "U"))]); assert r == {"spikes": 1, "not reproduced": 1}                            # coded as out of sequence outside the main session: it never set a bar's high
r, _ = ask(quiet + [tr("08:00:01", 1.5, 200), tr("08:00:05", 1.5, 20000, ("@", "T", "U"))]); assert r["vanished"] and not r["touch gone without them"]                              # but its dollars counted
r, _ = ask(quiet + [tr("08:00:01", 1.5, 20000, x="D")]); assert r["stays"] and r["vanished, also without: 08:00 to 08:15 off exchange"] == 1        # an uncoded print off exchange at 8:00: beside only
r, _ = ask(quiet + [tr("08:15:00", 1.5, 20000, x="D")], "08:15"); assert r["vanished, also without: 08:00 to 08:15 off exchange"] == 0
r, _ = ask(quiet + good + [tr("08:02:30", 9.0, 9000, ("@", "Z")), tr("08:02:31", 1.4, 50, u="canceled")]); assert r["stays"] and r["moved"] == 0      # a true spike with bad trades inside
r, d = ask([tr("06:00:00", 1.15, 100, ("@", "L"))] + quiet + good, "06:00"); assert r["stays"] and r["moved"] and r["moved by: late or out of sequence"] and r["_new"] == 4 * 3600 + 60.123456789      # the start moves
r, _ = ask([tr("07:58:00", 1.15, 100, ("@", "L"))] + quiet + good, "07:55"); assert r["moved"] == 0                                                  # by 3 minutes only
assert "moved" not in ask(quiet + good, known=False)[0]
r, _ = ask([tr("06:00:00", 1.5, 100, ("@", "L"))] + quiet + good); assert r["moved"] == 0 and not r["start not in its five minutes"]                    # an odd print the record refused is not the start
_, d = ask(quiet + good + [tr("08:04:59", 1.0, 10, ("@", "Z")), tr("08:05:00", 1.0, 10, ("@", "Z"))]); assert d.n["late or out of sequence"] == 1 and d.n["trades"] == 5        # counted to the end of the start's five minutes
# the $10,000 rule
r, _ = ask(quiet + [tr("08:01:00", 1.30, 7692)]); assert r["under $10,000 with every trade"] and "judged" not in r                                     # $9,999.60
r, _ = ask(quiet + [tr("08:01:00", 1.30, 7693)]); assert r["stays"]                                                                                 # exactly on the line counts
r, _ = ask(quiet + [tr("08:01:00", 1.2999, 90000)]); assert r["not reproduced"]
r, _ = ask(quiet + [tr("08:01:00", 1.31, 5000), tr("08:02:00", 1.31, 5000, ("@", "4"))]); assert r["vanished by: derivatively priced"]
r, _ = ask(quiet + [tr("08:01:00", 1.31, 5000), tr("08:02:00", 1.31, 5000, ("@", "P"))]); assert r["vanished by: prior reference price"]
r, _ = ask(quiet + [tr("08:01:00", 1.31, 90, ("@", "T", "I"))] * 200); assert r["not reproduced"]                                                      # odd lots set no high
r, _ = ask(quiet + [tr("08:01:00", 1.31, 5000)] + [tr("08:01:00", 1.31, 90, ("@", "T", "I"))] * 40); assert r["stays"]                                  # but their dollars count
r, _ = ask(quiet + [tr("08:01:00", 1.31, 5500)] + [tr("08:02:00", 1.31, 2000, c) for c in (("@", "P"), ("@", "Z"))]); assert r["vanished"] and r["vanished by: late or out of sequence"] and r["vanished by: prior reference price"]
r, _ = ask(quiet + [tr("08:01:00", 1.31, 7000)] + [tr("08:02:00", 1.31, 2000, c) for c in (("@", "P"), ("@", "Z"))]); assert r["vanished by: only several together"]
r, _ = ask(quiet + [tr("08:01:00", 1.4, 20000)], level="prev100"); assert r["not reproduced"]
r, _ = ask(quiet + [tr("08:01:00", 1.4, 20000, ("@", "M"))]); assert r["not reproduced"]                                                               # the official close is no trade
# the codes of each tape
assert F.codes(["B"], "A") == (False, True, 4, 0) == F.codes([" ", "B"], "B") and F.codes(["@", "B"], "C") == (True, True, 0, 0)                      # average price on A and B, a bunched trade on C
assert F.codes(["@", "W"], "C") == (False, True, 4, 0) and F.codes(["@", "G"], "C") == (False, True, 2, 0) and F.codes([" ", "W"], "A")[3] == 1 and F.codes([], "A") == (True, True, 0, 0) == F.codes([" ", "F", "T"], "B")
r, _ = ask(quiet + [tr("08:01:00", 1.31, 500), tr("08:02:00", 1.31, 9000, ("B",), "A")]); assert r["vanished by: average price"]
r, _ = ask(quiet + [tr("08:01:00", 1.31, 500), tr("08:02:00", 1.31, 9000, ("@", "B"), "C")]); assert r["stays"]
# leaving out more never brings a spike back, whatever the trades
g = np.random.default_rng(5); K = [NONE, ("@", "L"), ("@", "Z"), ("@", "P"), ("@", "4"), ("@", "W"), ("@", "I"), ("@", "C")]
for _ in range(300):
    d = ask([tr("08:%02d:%02d" % (g.integers(0, 60), g.integers(0, 60)), float(np.round(g.uniform(1, 1.6), 2)), int(g.integers(1, 4000)), K[g.integers(8)], x="QD"[g.integers(2)], u=[None, None, "canceled"][g.integers(3)]) for _ in range(12)])[1]
    x = d.trades(); h = [d.holds(x, "prev30", m) for m in (0, F.MAIN, F.STRICT)]; assert h[0] >= h[1] >= h[2] and d.begins(x, 0) <= d.begins(x, F.MAIN) <= d.begins(x, F.STRICT)


# ---------------------------------------------------------------- the whole job on a made-up archive and a made-up Alpaca
class Answer(io.BytesIO):
    headers = {"X-RateLimit-Remaining": "150", "X-RateLimit-Reset": "0"}


class Service:
    """pages of 3 trades"""
    def __init__(self, tape): self.tape, self.asked, self.down = tape, [], None

    def __call__(self, request, timeout):
        q = dict(urllib.parse.parse_qsl(urllib.parse.urlparse(request.full_url).query)); self.asked.append(q)
        if self.down is not None and len(self.asked) > self.down:
            raise urllib.error.HTTPError("", 403, "", {}, None)
        if q["symbols"] == "GONE":
            raise urllib.error.HTTPError("", 422, "", {}, None)
        t = sorted((x for x in self.tape.get((q["symbols"], q["asof"]), []) if q["start"][:19] <= x["t"][:19] <= q["end"][:19]), key=lambda x: x["t"]); i = int(q.get("page_token", 0))
        return Answer(gzip.compress(json.dumps({"trades": {q["symbols"]: t[i:i + 3]} if t else {}, "next_page_token": str(i + 3) if i + 3 < len(t) else None}).encode()))


class Files:
    def __init__(self, folder): self.folder, self.kept, self.puts = folder, {}, []
    def names(self): return set(self.kept)
    def get(self, n): return self.kept[n]
    def put(self, n, data): self.kept[n] = data; self.puts.append(n)
    def archive(self, p): return os.path.join(self.folder, p.replace("/", "_"))


def world(folder, n=30):
    """n spikes (every third is one cancelled trade, every fifth of the others starts at a late report), half of them doubled; n quiet like stock-days"""
    days = list(pd.bdate_range("2024-03-04", periods=n // 2)) + list(pd.bdate_range("2025-09-01", periods=n - n // 2)); C, L, B, tape = [], [], [], {}
    for i, d in enumerate(days):
        s, bad = "AB%02d" % i, i % 3 == 0; k = dict(day=d); late = not bad and i % 5 == 0
        T = [tr("07:%02d:00" % m, 1.0, 100, **k) for m in range(4)] + ([tr("07:30:00", 1.12, 200, ("@", "L"), **k)] if late else [])
        T += [tr("08:01:00", 1.01, 10, **k), tr("08:01:01", 1.4, 200, **k), tr("08:02:00", 1.5, 20000, u="canceled", **k)] if bad else [tr("08:01:00", 1.4, 20000, **k), tr("08:02:00", 2.1, 20000, **k)]
        tape[(s, str(d.date()))] = T + [tr("15:%02d:00" % m, 1.05, 100, **k) for m in range(9)]; q = "%dQ%d" % (d.year, d.quarter)
        for lv in ["prev30"] + ["prev100"] * (i % 2 and not bad):
            C.append({"definition": lv, "first_of_its_episode": True, "ticker": s + "~1", "stock_id": "id%d" % i, "date": d, "size_group": F.SMALL, "from_price": 1.0, "start_time": "07:30" if late else "08:00", "quarter": q})
        L.append({"kind": "same-day alike", "set_of": "spike30", "view": F.SMALL, "stock_id": "like%d" % i, "f": d, "slot": 48.0})
        tape[("LK%02d" % i, str(d.date()))] = [tr("07:00:00", 1.0, 100, **k), tr("08:00:00", 1.0, 100, ("@", "Z"), **k), tr("08:30:00", 1.0, 100, ("@", "Z"), **k)]
        b = {}
        for x in T:
            if x.get("u") != "canceled":
                c = pd.Timestamp(x["t"]).tz_convert("America/New_York"); m = c.floor("5min").tz_localize(None); b[m] = max(b.get(m, 0), x["p"])
        B += [{"stock_id": "id%d" % i, "symbol": s, "ts": t, "h": np.float32(h), "v": 100} for t, h in b.items()] + [{"stock_id": "like%d" % i, "symbol": "LK%02d" % i, "ts": d + pd.Timedelta(hours=7), "h": np.float32(1.0), "v": 100}]
    C += [{**C[0], "size_group": "$60M to $300M", "stock_id": "big"}, {**C[0], "first_of_its_episode": False, "stock_id": "again"}, {**C[0], "definition": "open30"}]
    f = Files(folder); C, B = pd.DataFrame(C), pd.DataFrame(B); C.to_parquet(f.archive(F.CATALOGUE)); pd.DataFrame(L).to_parquet(f.archive(F.LABELS))
    for m, g in B.groupby(B["ts"].dt.strftime("%Y-%m")):
        g.to_parquet(f.archive(F.BARS % m))
    return f, tape, {"prev30": n, "prev100": int(sum(1 for i in range(n) if i % 2 and i % 3))}


def client(tape): s = Service(tape); return F.Alpaca("k", "s", s, sleep=lambda x: None), s


def stopped(word, *a, **k):
    try:
        F.run(*a, **k)
    except F.Stop as e:
        return e.word == word
    return False


with tempfile.TemporaryDirectory() as folder:
    f, tape, want = world(folder); go = dict(expected=want, part=16, least=5); c, s = client(tape); assert F.run(f, c, **go) == "STORED"
    R = json.loads(f.kept["result.json"]); a = R["tables"]["prev30"]["all"]["all"]; assert a["spikes"] == 30 and a["vanished"] == a["vanished by: cancelled"] == 10 and a["stays"] == 20 and a["moved"] == 4 == a["moved by: late or out of sequence"] and not a.get("not reproduced")
    assert R["tables"]["prev100"]["all"]["all"]["stays"] == want["prev100"] and R["verdict"].startswith("repair the record before") and R["whole_record"] and R["bars_with_the_same_high"] == 1.0 and R["tables"]["bars"]["a cancelled price was the highest"] == 10 and R["tables"]["bars"]["and the bar holds it"] == 0
    assert R["tables"]["trades"]["like days"]["stock-days"] == 30 and R["tables"]["trades"]["like days"]["late or out of sequence"] == 30                    # only to the end of the start's five minutes
    assert set(R["tables"]["prev30"]["quarter"]) == {"2024Q1", "2025Q3"} and {"07:00", "08:00"} == set(R["tables"]["prev30"]["hour"])
    # July to December 2025: in the sums, in no list
    V = json.loads(f.kept["vanished.json"]); assert V and all(x["date"] < "2025-07-01" for x in V) and sum("vanished" in x["what"] for x in V) == 5; second = [k for k in tape if k[1] >= "2025-07"]
    assert not any(k[0] in b.decode() for b in f.kept.values() for k in second) and all(q["end"] < "2026" for q in s.asked)
    assert stopped("REFUSED", f, client(tape)[0], **go)                                                                                                 # a second run
    # a run that is cut off goes on from its last stored part, and asks for nothing twice
    g = Files(folder); c, s2 = client(tape); s2.down = 90; assert stopped("ERROR", g, c, **go); done = [n for n in g.kept if n.startswith("parts/")]; assert 0 < len(done) < 4 and "result.json" not in g.kept
    g.puts = []; c, s3 = client(tape); assert F.run(g, c, **go) == "STORED" and not set(done) & set(g.puts) and len(s3.asked) < len(s.asked)
    R2 = json.loads(g.kept["result.json"]); assert R2["tables"] == R["tables"] and json.loads(g.kept["vanished.json"]) == V
    # another text or program may not add to stored parts; other spikes are refused before any call
    p = {**json.loads(g.kept[done[0]]), "key": "other"}; g.kept.pop("result.json"); g.kept[done[0]] = json.dumps(p).encode(); assert stopped("CHECK", g, client(tape)[0], **go)
    c, s4 = client(tape); assert stopped("CHECK", Files(folder), c, **{**go, "expected": {"prev30": 31, "prev100": want["prev100"]}}) and not s4.asked
    # out of time: a random sample, read at the careful end; with too little of it, no result
    ticks = iter(np.arange(0, 1e6, 240.0)); h = Files(folder); assert F.run(h, client(tape)[0], clock=lambda: next(ticks), total=30, one_run=30, **go) == "STORED"; x = json.loads(h.kept["result.json"]); assert not x["whole_record"] and 0 < x["parts"] < 4
    ticks = iter(np.arange(0, 1e6, 240.0)); h = Files(folder); assert F.run(h, client(tape)[0], clock=lambda: next(ticks), total=30, one_run=30, **{**go, "least": 99}) == "SHORT" and "result.json" not in h.kept
    ticks = iter(np.arange(0, 1e6, 240.0)); h = Files(folder); assert F.run(h, client(tape)[0], clock=lambda: next(ticks), total=300, one_run=30, **go) == "PART"
    # a day of 2026, or a symbol Alpaca does not take
    X = pd.read_parquet(f.archive(F.CATALOGUE)); X.assign(date=X["date"].where(X.index > 0, pd.Timestamp("2026-01-05"))).to_parquet(f.archive(F.CATALOGUE)); assert stopped("CHECK", Files(folder), client(tape)[0], **go)
    X.to_parquet(f.archive(F.CATALOGUE)); d = client(tape)[0].fill(F.Day(DAY, 1.0, 48, ["prev30"], 300), "GONE", DAY, 57600); assert F.judge(d, "prev30", True) == {"spikes": 1, "not reproduced": 1}
    # reading stops as soon as the answer stands
    many = {("AA", str(DAY.date())): good + [tr("12:%02d:%02d" % (i // 60, i % 60), 1.2, 10) for i in range(300)]}; c, s5 = client(many); d = c.fill(F.Day(DAY, 1.0, 48, ["prev30"], 14700), "AA", DAY, 57600); assert len(s5.asked) == 2 and F.judge(d, "prev30", True)["stays"]

# ---------------------------------------------------------------- the lines, and the public word
S = lambda v, j=1000, gap=0: {"prev30|all|all|spikes": j + gap, "prev30|all|all|judged": j, "prev30|all|all|vanished": v, "prev30|all|all|not reproduced": gap, "bars|compared": 100, "bars|same high": 99}
w = lambda *a, whole=True, **k: F.result({**S(*a), **k}, whole, {})["verdict"]
assert w(9) == "closed" and w(10) == w(30) == "repair the record, no result is redone" and w(31) == "repair the record before any new count" and w(9, whole=False) != "closed" and w(1, 1000, 40) == "no verdict" == w(1, **{"bars|same high": 90})
for k, v in {"HF_TOKEN": "x", "ALPACA_KEY_ID": "x", "ALPACA_SECRET": "x"}.items():
    os.environ[k] = v
for make, word, code in ((lambda t: (_ for _ in ()).throw(ValueError("AB01 2024-03-05")), "ERROR", 1), (lambda t: type("Done", (), {"names": lambda s: {"result.json"}})(), "REFUSED", 1)):
    F.Hub, out = make, io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            F.main()
    except SystemExit as e:
        assert e.code == code and out.getvalue() == word + "\n"                                 # no ticker, no day, no number
print("ok")
