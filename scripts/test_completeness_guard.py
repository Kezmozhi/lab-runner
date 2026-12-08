"""Tests for completeness_guard.py (no network). Research only, not trading advice."""
import datetime as dt, json, os, sys, tempfile, unittest
sys.path.insert(0, os.path.dirname(__file__))
import completeness_guard as cg

UTC = dt.timezone.utc


class FakeArchive:
    def __init__(self, files, manifests=None, counts=None, chunks=None):
        self.files, self.manifests, self.counts, self.chunks = files, manifests or {}, counts or {}, chunks or {}

    def list(self, prefix):
        return [p for p in self.files if p.startswith(prefix + "/")]

    def json(self, path):
        return self.manifests[path]

    def parquet_counts(self, path, symbol_col=True):
        return self.counts.get(path, {"rows": 100, "tickers": 50})

    def chunk_tickers(self, path):
        return self.chunks.get(path, {})


def src(sid):
    return next(s for s in cg.SOURCES if s["id"] == sid)


class Calendar(unittest.TestCase):
    def test_holidays_and_weekends(self):
        self.assertFalse(cg.is_session(dt.date(2026, 11, 26)))        # Thanksgiving
        self.assertFalse(cg.is_session(dt.date(2026, 12, 5)))         # Saturday
        self.assertFalse(cg.is_session(dt.date(2025, 1, 9)))          # national day of mourning closure
        self.assertTrue(cg.is_session(dt.date(2026, 11, 27)))         # half day still a session
        n = cg.dates_between(dt.date(2025, 8, 25), dt.date(2025, 10, 3), "session")
        self.assertEqual(len(n), 29)                                  # the open micro_hist hole of the 8 Dec audit

    def test_deadline(self):
        d = cg.deadline_utc(dt.date(2026, 12, 8), src("prices"))     # 16:00 New York (21:00 UTC) + 16 h
        self.assertEqual(d, dt.datetime(2026, 12, 9, 13, 0, tzinfo=UTC))


class Judge(unittest.TestCase):
    def _dates(self, n):
        return cg.dates_between(dt.date(2026, 11, 3), dt.date(2026, 12, 31), "session")[:n]

    def test_complete_short_missing_pending_declared(self):
        s = dict(src("news"))
        dates = self._dates(12)
        meas = {d.isoformat(): {"present": True, "rows": 1000, "tickers": None} for d in dates[:8]}
        meas[dates[8].isoformat()] = {"present": True, "rows": 500, "tickers": None}      # under 60% of 1000
        declared = {dates[9].isoformat(): "vendor ended"}
        now = cg.deadline_utc(dates[10], s) + dt.timedelta(hours=1)                         # dates[10] past deadline, [11] not
        out = {r["date"]: r["verdict"] for r in cg.judge(s, dates, meas, declared, now)}
        self.assertEqual(out[dates[7].isoformat()], "complete")
        self.assertEqual(out[dates[8].isoformat()], "short")
        self.assertEqual(out[dates[9].isoformat()], "unrecoverable")
        self.assertEqual(out[dates[10].isoformat()], "missing")
        self.assertEqual(out[dates[11].isoformat()], "pending")

    def test_floor_needs_five_sessions_and_short_not_in_history(self):
        s = dict(src("news"))
        dates = self._dates(8)
        vals = [1000, 1000, 1000, 1000, 1000, 100, 100, 1000]
        meas = {d.isoformat(): {"present": True, "rows": v, "tickers": None} for d, v in zip(dates, vals)}
        now = dt.datetime(2027, 1, 1, tzinfo=UTC)
        out = [r["verdict"] for r in cg.judge(s, dates, meas, {}, now)]
        self.assertEqual(out, ["complete"] * 5 + ["short", "short", "complete"])         # shorts never lower the median

    def test_not_tracked_and_presence_only(self):
        s = dict(src("borrow"))
        dates = cg.dates_between(dt.date(2026, 10, 15), dt.date(2026, 10, 21), "session")
        meas = {"2026-10-20": {"present": True, "rows": 1, "tickers": None}}
        out = {r["date"]: r["verdict"] for r in cg.judge(s, dates, meas, {}, dt.datetime(2027, 1, 1, tzinfo=UTC))}
        self.assertEqual(out["2026-10-15"], "not_tracked")
        self.assertEqual(out["2026-10-20"], "complete")
        self.assertEqual(out["2026-10-21"], "missing")

    def test_prices_mixed_kinds_do_not_share_a_median(self):
        s = dict(src("prices"))
        dates = self._dates(7)
        meas = {d.isoformat(): {"present": True, "rows": 118000, "tickers": 13000} for d in dates[:6]}
        meas[dates[6].isoformat()] = {"present": True, "rows": 118000, "tickers": None}    # chunk missing: rows only
        out = cg.judge(s, dates, meas, {}, dt.datetime(2027, 1, 1, tzinfo=UTC))
        self.assertEqual(out[-1]["verdict"], "complete")                                    # judged on rows, no rows history yet
        self.assertEqual(out[-1]["measured"], "rows")


class Measure(unittest.TestCase):
    def test_intake_folder_and_streams(self):
        day = "2026-12-04"
        base = "full_real/updates/daily_%s/" % day
        files = [base + "MANIFEST_ci.json", base + "nasdaq/halts.parquet", base + "reddit/posts.parquet",
                 base + "reddit/comments.parquet", base + "prices/chunk_20261204.parquet",
                 "full_real/micro_hist/micro_2026-12-03.parquet", "social_stream/stocktwits/2026-12-04.parquet",
                 "reddit_raw/gapfill_2026-12-09/2026-10-28.parquet"]
        man = {base + "MANIFEST_ci.json": {"feeds": {"prices": {"rows": 118518}, "news": {"rows": 621, "refused_calls": 0},
                                                    "filings": {"rows": 1886}, "short": {"rows": 10655}}}}
        arch = FakeArchive(files, man, chunks={base + "prices/chunk_20261204.parquet": {"2026-12-03": 13001, day: 13250}})
        m = cg.measure_all(arch, "/nonexistent", dt.date(2026, 10, 1), dt.date(2026, 12, 31), borrow_names=["2026-12-04_2130.csv.gz"])
        self.assertEqual(m["news"][day]["rows"], 621)
        self.assertEqual(m["sec"][day]["rows"], 1886)
        self.assertEqual(m["short_volume"][day]["rows"], 10655)
        self.assertTrue(m["halts"][day]["present"])
        self.assertEqual(m["reddit"][day]["rows"], 200)
        self.assertEqual(m["prices"][day]["tickers"], 13250)
        self.assertEqual(m["prices"]["2026-12-03"]["tickers"], 13001)
        self.assertEqual(m["micro_hist"]["2026-12-03"]["tickers"], 50)
        self.assertTrue(m["stocktwits"][day]["present"])
        self.assertTrue(m["reddit"]["2026-10-28"]["present"])                               # a gap-fill file counts
        self.assertEqual(m["borrow"][day]["rows"], 1)


class Repair(unittest.TestCase):
    def setUp(self):
        self.calls = []
        cg.dispatch_intake = lambda since, tok: self.calls.append(since) or 204

    def _ledger(self, verdicts):
        led = {s["id"]: [] for s in cg.SOURCES}
        led.update(verdicts)
        return led

    def test_one_dispatch_three_tries_six_hours(self):
        sessions = cg.dates_between(dt.date(2026, 11, 3), dt.date(2026, 12, 8), "session")
        led = self._ledger({"news": [{"date": "2026-12-08", "verdict": "missing"}],
                            "sec": [{"date": "2026-12-08", "verdict": "missing"}]})
        st, t = {}, dt.datetime(2026, 12, 9, 13, 0, tzinfo=UTC)
        cg.plan_repairs(led, st, t, sessions, True, "tok")
        self.assertEqual(self.calls, ["2026-12-07"])                                         # one dispatch per run, since = prior session
        cg.plan_repairs(led, st, t + dt.timedelta(hours=2), sessions, True, "tok")
        self.assertEqual(len(self.calls), 2)                                                 # sec's first try (news waits 6 h)
        for h in (6, 12, 18, 24, 30, 36):
            cg.plan_repairs(led, st, t + dt.timedelta(hours=h), sessions, True, "tok")
        self.assertEqual(st["news|2026-12-08"]["attempts"], 3)
        self.assertEqual(st["sec|2026-12-08"]["attempts"], 3)
        acts = cg.plan_repairs(led, st, t + dt.timedelta(hours=48), sessions, True, "tok")
        self.assertTrue(all(a["action"].startswith("attempts used up") for a in acts))

    def test_old_gap_and_other_owner_not_dispatched(self):
        sessions = cg.dates_between(dt.date(2026, 11, 3), dt.date(2026, 12, 8), "session")
        led = self._ledger({"news": [{"date": "2026-11-10", "verdict": "missing"}],
                            "micro_hist": [{"date": "2026-12-08", "verdict": "missing"}]})
        acts = cg.plan_repairs(led, {}, dt.datetime(2026, 12, 9, 13, tzinfo=UTC), sessions, True, "tok")
        self.assertEqual(self.calls, [])
        self.assertTrue(all(a["action"].startswith("reported") for a in acts))

    def test_short_session_is_an_open_gap(self):
        sessions = cg.dates_between(dt.date(2026, 11, 3), dt.date(2026, 12, 8), "session")
        led = self._ledger({"news": [{"date": "2026-12-08", "verdict": "short"}, {"date": "2026-12-07", "verdict": "complete"},
                                     {"date": "2026-12-04", "verdict": "pending"}]})
        acts = cg.plan_repairs(led, {}, dt.datetime(2026, 12, 9, 13, tzinfo=UTC), sessions, True, "tok")
        self.assertEqual([(a["date"], a["verdict"]) for a in acts], [("2026-12-08", "short")])
        self.assertEqual(self.calls, ["2026-12-07"])

    def test_repair_off(self):
        sessions = cg.dates_between(dt.date(2026, 11, 3), dt.date(2026, 12, 8), "session")
        led = self._ledger({"news": [{"date": "2026-12-08", "verdict": "missing"}]})
        acts = cg.plan_repairs(led, {}, dt.datetime(2026, 12, 9, 13, tzinfo=UTC), sessions, False, "tok")
        self.assertEqual(self.calls, [])
        self.assertIn("repair off", acts[0]["action"])


if __name__ == "__main__":
    unittest.main()
