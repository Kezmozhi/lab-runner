"""Step 4: questions on the new builds and on the five inputs from five-minute bars; stores its answers and those of diag1 in one commit."""
import numpy as np, pandas as pd, pyarrow.parquet as pq
import diag1
from diag1 import table, D
from load import read, S1, S2, REC
from card1 import calendar

HALF = {pd.Timestamp(x) for x in ("2023-11-24", "2024-07-03", "2024-11-29", "2024-12-24")}


class Keep:
    """collects what the steps would store"""
    def __init__(self, box):
        self.box, self.kept = box, {}

    def get(self, p):
        return self.box.get(p)

    def put(self, name, obj):
        self.kept[name] = obj


def guard(say, name, f, J):
    try:
        J[name] = f()
    except Exception as e:
        import traceback
        t = [x for x in traceback.extract_tb(e.__traceback__) if "feature_audit2" in x.filename][-1]; J[name] = "fault %s line %d %s" % (type(e).__name__, t.lineno, str(e)[:200]); say("fault in " + name.replace("_", " ") + " line", t.lineno)


def main(box, say):
    J, n = {}, lambda what, *v: say(what, [int(x) for x in v]); k = Keep(box); guard(say, "diag1", lambda: diag1.main(k, say), J); J["diag1"] = k.kept
    a = table(box, ["cash_quarters", "acc_age"], ["rs_days_to", "rs_pending", "merger_step", "close_auction_share", "exp_report_days", "sec_deadline_days", "md_runners_today", "w_breadth", "w_runners", "md_follow_through", "up_halts20", "nw_any3", "nw_after_close_asleep", "pt_prior_episode120", "ev_meeting_vote", "rs_vote_days", "deadline_days", "h83_h9", "h83_h10", "h83_h13", "pt_ipo_age", "ftd_shares", "room_atm"])
    cal = pd.DatetimeIndex(calendar(box)); nxt = dict(zip(cal[:-1], cal[1:])); a["next"] = a["date"].map(nxt); ids = sorted(set(a["stock"]))

    def splits():
        X = read(box, S1 + "splits.parquet", when="eff", start="2023-11-01"); X = X[X["split_ratio"] < .84].merge(a[["stock", "sid"]].drop_duplicates(), on="sid"); key = set(zip(X["stock"], X["eff"])); e = np.array([(p, q) in key for p, q in zip(a["stock"], a["next"])]); v = a["rs_days_to"]; n("evenings before a reverse split and clock known and clock right and pending on", e.sum(), (e & v.notna()).sum(), (e & (v == (a["next"] - a["date"]).dt.days)).sum(), (e & (a["rs_pending"] == 1)).sum()); m = v.notna(); n("clock known evenings", m.sum(), a.loc[m, "stock"].nunique())
        day = X.groupby("stock")["eff"].apply(list).to_dict(); told = a.loc[m, ["stock", "date"]].assign(e=a["date"] + pd.to_timedelta(v, unit="D"))[m]; ok = [any(abs((x - e).days) <= 3 for x in day.get(s, [])) for s, e in zip(told["stock"], told["e"])]; n("clock days that a split bore out within three days", sum(ok), len(ok))
    guard(say, "splits", splits, J)

    def steps():
        v = a["merger_step"].value_counts(dropna=False); return {str(x): int(y) for x, y in v.items()}
    guard(say, "merger_step", steps, J); say("merger step values", [int(J["merger_step"].get(x, 0)) for x in ("0.0", "1.0", "2.0", "3.0")] if isinstance(J["merger_step"], dict) else 0)

    def texts():
        X = pq.read_table(box.get("feature_wave1_v1/texts.parquet")).to_pandas(); n("texts and exhibits among them", len(X), X["is_exhibit"].sum()); h = read(box, REC + "releases.parquet", cols=["evidence_id", "headline"], stock=X["evidence_id"].tolist(), key="evidence_id"); X = X.merge(h, on="evidence_id"); r = {}
        for c in [c for c in X if c.startswith("c_")]:
            g = X[X[c]]; r[c] = g.sample(min(14, len(g)), random_state=4)["headline"].astype(str).str[:150].tolist(); n("class " + c + " all and exhibits", len(g), g["is_exhibit"].sum())
        g = X[~X["is_exhibit"].astype(bool)]; r["not_exhibit"] = g.sample(min(12, len(g)), random_state=4)["headline"].astype(str).str[:150].tolist(); g = X[X["usd"].notna() & (X["c_contract"] | X["c_partner"] | X["c_deal"]) & ~X["c_results"]]; r["usd"] = g.sample(min(20, len(g)), random_state=4)[["headline", "usd"]].astype(str).values.tolist(); same = X.groupby(["accession"]).size(); n("papers with two or more texts", (same > 1).sum(), len(same)); return r
    guard(say, "texts", texts, J)

    def reports():
        F = read(box, REC + "filings.parquet", cols=["stock_id", "form", "available_at", "items"], stock=ids, when="available_at", start="2022-06-01"); r = F[((F["form"] == "8-K") & F["items"].astype(str).str.contains("2.02", regex=False)) | F["form"].isin(["10-Q", "10-K"])]; r = r.assign(d=r["available_at"].dt.normalize()).sort_values(["stock_id", "d"]); z = a[["stock", "date", "exp_report_days", "sec_deadline_days"]].sort_values("date"); nx = pd.merge_asof(z.assign(c=z["date"] + pd.Timedelta(days=1)), r[["stock_id", "d"]].sort_values("d"), left_on="c", right_on="d", left_by="stock", right_by="stock_id", direction="forward"); real = (nx["d"] - nx["date"]).dt.days; e = nx["exp_report_days"]; m = e.between(1, 20) & real.notna(); err = (real - e)[m]; n("expected report within twenty days evenings and within three days and a week and over a month off", m.sum(), (abs(err) <= 3).sum(), (abs(err) <= 7).sum(), (abs(err) > 30).sum()); neg = e < 0; n("expected day already past", neg.sum()); w = real.between(1, 5); n("evenings with a report in five days and expected within ten", w.sum(), (w & e.between(0, 10)).sum())
        q = nx["sec_deadline_days"]; m = q.between(0, 30) & real.notna(); n("due day within thirty and report came by then and within ten days after", m.sum(), (m & (real <= q)).sum(), (m & (real <= q + 10)).sum()); n("due day passed", (q < 0).sum(), (q < -60).sum())
    guard(say, "reports", reports, J)

    def market():
        U = read(box, S1 + "universe_daily.parquet", cols=["stock_id", "sid", "date", "mcap", "member", "is_dup", "sec_type"], stock=["common"], key="sec_type", when="date", start="2023-12-15", end="2025-05-30"); U = U[~U["is_dup"].astype(bool) & (U["member"] == "in")]; P = read(box, S1 + "prices_daily.parquet", cols=["sid", "date", "h", "c", "v", "n", "dv"], stock=sorted(set(U["sid"])), key="sid", when="date", start="2023-08-01", end="2025-05-30"); P = P[(P["n"] > 0) & (P["v"] > 0)].sort_values(["sid", "date"]); g = P.groupby("sid"); P["up"] = P["h"] / g["c"].shift() - 1; P["ma"] = g["c"].transform(lambda x: x.rolling(50).mean()); M = U.merge(P, on=["sid", "date"]); s = M[M["mcap"] < 6e7]; run = s[(s["up"] >= .3) & (s["dv"] >= 5e4)].groupby("date").size(); br = M[M["ma"].notna()].assign(b=lambda d: d["c"] > d["ma"]).groupby("date")["b"].mean()
        o = a.groupby("date")[["md_runners_today", "w_breadth"]].first(); x = pd.concat([o, np.log1p(run).rename("run"), br.rename("br")], axis=1).dropna(); x["mine"] = x["run"] - x["run"].rolling(60, min_periods=20).median(); y = x.dropna(); n("days compared and runner number near mine and breadth near mine", len(y), (abs(y["mine"] - y["md_runners_today"]) < .15).sum(), (abs(y["br"] - y["w_breadth"]) < .02).sum()); return {"corr": x.corr().round(4).to_dict()}
    guard(say, "market", market, J)

    def fives():
        """evening move, sparks and touches of twenty evenings of two months, from the bars alone"""
        S = read(box, "feature_gate_v1/spine.parquet", cols=["stock", "date", "close", "mcap", "eve_move", "touch_ago", "cooled", "sparks10", "spark_ago", "sid"]); r = np.random.default_rng(9); T = []; tot = {x: [0, 0, 0, 0] for x in ("eve_move", "sparks10", "spark_ago", "touch_ago", "cooled")}; ex = []
        for m in ("2024-10", "2025-03"):
            p = pd.Period(m); nights = [d for d in cal if d.to_period("M") == p]; q = S[S["date"].isin(nights) & (S["mcap"] < 6e7)]; q = q[q["date"] >= nights[10]]; pick = q.sample(700, random_state=8); st = sorted(set(pick["stock"])); b = pd.concat([read(box, "full_real/intraday5m/%s.parquet" % z, cols=["stock_id", "symbol", "ts", "h", "l", "c", "v", "vw"], stock=st) for z in (str(p - 1), m)]); b = b[b["v"] > 0]; b["ts"] = pd.to_datetime(b["ts"]).astype("datetime64[ns]"); b["d"] = b["ts"].dt.normalize(); b["min"] = b["ts"].dt.hour * 60 + b["ts"].dt.minute
            U = read(box, S1 + "universe_daily.parquet", cols=["stock_id", "sid", "date", "close"], stock=st, when="date", start=str((p - 2).start_time.date())); cl = U.drop_duplicates(["stock_id", "date"], keep="last").set_index(["stock_id", "date"])["close"]; X = read(box, S1 + "splits.parquet", when="eff", start=str((p - 2).start_time.date())).merge(U[["stock_id", "sid"]].drop_duplicates(), on="sid"); cut = X.groupby("stock_id")["eff"].apply(list).to_dict(); B = {k_: g for k_, g in b.sort_values("ts").groupby("stock_id")}
            for z in pick.itertuples():
                g = B.get(z.stock)
                if g is None or any(z.date - D(25) <= x <= z.date for x in cut.get(z.stock, [])):
                    continue
                i = cal.get_loc(z.date); days = cal[i - 9:i + 1]; e = g[(g["d"] == z.date) & (g["min"] >= (780 if z.date in HALF else 960) + 5) & (g["min"] < 1200)]; mine = {"eve_move": float(e["c"].iloc[-1]) / z.close - 1 if len(e) else np.nan}; sp, tc = [], []
                for d in days:
                    pd_ = cal[cal.get_loc(d) - 1]; pc = cl.get((z.stock, pd_), np.nan); w = g[((g["d"] == d) & (g["min"] < 1200)) | ((g["d"] == pd_) & (g["min"] >= (780 if pd_ in HALF else 960) + 5))]; hi = w["h"].max() / pc - 1 if len(w) and pc > 0 else np.nan; sp.append(hi >= .1 - 1e-6); tc.append(hi >= .3 - 1e-6)
                mine["sparks10"] = float(sum(sp)); mine["spark_ago"] = float(9 - np.flatnonzero(sp)[-1]) if any(sp) else np.nan; mine["touch_ago"] = float(9 - np.flatnonzero(tc)[-1]) if any(tc) else np.nan
                for c, v in mine.items():
                    s = getattr(z, c); t = tot[c]; t[0] += 1
                    if np.isnan(s) and np.isnan(v):
                        t[1] += 1
                    elif np.isnan(s) != np.isnan(v):
                        t[2] += 1
                    elif abs(s - v) < (2e-3 if c == "eve_move" else .5):
                        t[1] += 1
                    else:
                        t[3] += 1
                    if len(ex) < 60 and not (np.isnan(s) and np.isnan(v)) and not abs(s - v) < (2e-3 if c == "eve_move" else .5):
                        ex.append([c, z.stock, str(z.date.date()), float(s), float(v)])
        for c, t in tot.items():
            n("five minute input " + c + " compared same one missing differ", *t)
        m = "2025-03"; b = pd.concat([pq.read_table(box.get("full_real/intraday5m/%s.parquet" % m), columns=["stock_id", "ts", "v", "vw"]).to_pandas()]); t = pd.to_datetime(b["ts"]); mi = t.dt.hour * 60 + t.dt.minute; u = b["v"] * b["vw"]; x = pd.DataFrame({"s": b["stock_id"], "d": t.dt.normalize(), "last": u.where(mi.between(930, 959), 0), "cross": u.where(mi == 960, 0), "day": u.where(mi.between(570, 959), 0)}).groupby(["s", "d"]).sum(); x = x[x["day"] > 0]; n("stock days and with a bar at four and that bar larger than the last half hour and middle share per thousand", len(x), (x["cross"] > 0).sum(), (x["cross"] > x["last"]).sum(), 1000 * (x["cross"] / (x["day"] + x["cross"])).median()); return ex
    guard(say, "fives", fives, J)

    def listing():
        n("first listed high share known and nonzero", a["h83_h9"].notna().sum(), (a["h83_h9"] > 0).sum()); v = a["ftd_shares"]; n("fails zero and known", (v == 0).sum(), v.notna().sum()); v = a["room_atm"]; n("programme room known zero above", v.notna().sum(), (v == 0).sum(), (v > 0).sum()); v = a["deadline_days"]; n("deadline known and past and more than sixty days past", v.notna().sum(), (v < 0).sum(), (v < -60).sum()); v = a["nw_after_close_asleep"]; n("paper after the close asleep and with a release in three sessions", (v == 1).sum(), ((v == 1) & (a["nw_any3"] == 1)).sum())
    guard(say, "listing", listing, J)
    box.put("diag2.json", J)
