"""Step 6: is a quarter's cash and revenue known in time? The quarterly table's own date against the first filing of the two facts; then the peers, the highs since listing, the halts' side and the names, by my own reading."""
import numpy as np, pandas as pd, pyarrow.parquet as pq
from diag2 import guard
from diag1 import table, D
from load import read, S1, S2, REC
from card1 import calendar, near
nan = np.nan


def main(box, say):
    J = {}; n = lambda what, *v: say(what, [int(x) for x in v]); a = table(box, ["cash_quarters", "t9_revenue_under_1m", "acc_age"], ["h83_h9", "h83_h10", "h83_h13", "rel_peer_ran", "rel_name_alike", "ftd_shares", "exp_report_days", "pt_raise_into_spike", "cash_trap"]); ids = sorted(set(a["stock"])); cal = calendar(box)
    U = read(box, S1 + "universe_daily.parquet", ["stock_id", "cik", "date"], stock=ids, when="date", start="2024-01-02", end="2025-05-30").dropna().drop_duplicates(["stock_id", "date"]); a = a.merge(U.rename(columns={"stock_id": "stock"}), on=["stock", "date"], how="left"); ck = sorted({int(x) for x in a["cik"].dropna().unique()})

    def dates():
        Q = read(box, S1 + "fin_quarterly.parquet", stock=ck, key="cik", when="end", start="2023-03-01", end="2025-04-30"); F = read(box, S1 + "fin_facts.parquet", ["cik", "field", "start", "end", "usable_from"], stock=ck, key="cik", when="end", start="2022-12-01", end="2025-04-30")
        for name, fields, col in (("cash runway", ["cash", "ocf"], "runway_q"), ("revenue", ["revenue"], "revenue")):
            r = Q[Q[col].notna()][["cik", "end", "usable_from"]]; own = pd.concat([F[F["field"] == f].groupby(["cik", "end"])["usable_from"].min().rename(f) for f in fields], axis=1).max(axis=1, skipna=False).rename("own").reset_index(); m = r.merge(own, on=["cik", "end"]).dropna(); d = (m["usable_from"] - m["own"]).dt.days; n(name + " quarters and usable more than five days late and over sixty and early", len(m), (d > 5).sum(), (d > 60).sum(), (d < 0).sum()); lag = (m["own"] - m["end"]).dt.days; n(name + " middle days from quarter end own and stored", lag.median(), (m["usable_from"] - m["end"]).dt.days.median())
            m["late"] = d > 5; z = a[["stock", "date", "cik", "u"]].dropna(subset=["cik"]).assign(cik=lambda x: x["cik"].astype("int64"), date=lambda x: x["date"].astype("datetime64[ns]")).sort_values("date"); m = m.assign(cik=m["cik"].astype("int64"), own=m["own"].astype("datetime64[ns]"), usable_from=m["usable_from"].astype("datetime64[ns]")); new = lambda c: pd.merge_asof(z, m.assign(q=m["end"]).sort_values([c, "end"])[["cik", c, "q"]].assign(q=lambda x: x.groupby("cik")["q"].cummax()), left_on="date", right_on=c, by="cik")["q"]; x, y = new("own"), new("usable_from"); k = x.notna(); n(name + " evenings and on an older quarter than already public", k.sum(), (k & ((y < x) | y.isna())).sum()); u = z["u"].to_numpy(); n(name + " the same under 60M", (k & u).sum(), (k & u & ((y < x) | y.isna())).sum())
        wide = F.groupby(["cik", "end", "field"])["usable_from"].min().unstack(); b = Q[Q["runway_q"].notna()].merge(wide.reset_index(), on=["cik", "end"], suffixes=("", "_x")); base = b[["cash_x", "ocf_x"]].max(axis=1) if "cash_x" in b else None; J["columns"] = list(b.columns)
        if base is not None:
            for f in ("warrants_x", "public_float_x", "shares_x", "equity_x", "liab_x", "assets_cur_x", "net_income_x", "revenue_x", "assets_x"):
                if f in b:
                    n("late because of " + f[:-2], ((b[f] - base).dt.days > 5).sum())
    guard(say, "dates", dates, J)

    def listing():
        s = a.sample(6000, random_state=11); sid = sorted(set(s["sid"])); P = read(box, S1 + "prices_daily.parquet", ["sid", "date", "c", "v", "n"], stock=sid, key="sid", when="date", end="2025-05-30"); P = P[(P["v"] > 0) & (P["n"] > 0)]; G = dict(tuple(P.sort_values("date").groupby("sid"))); t = {k: [0, 0, 0, 0, 0] for k in ("h83_h9", "h83_h10", "h83_h13")}; ties = 0
        for r in s.itertuples():
            g = G.get(r.sid)
            if g is None:
                continue
            g = g[g["date"] <= r.date]; c = g["c"].to_numpy(float); old = g["date"].iloc[0] < pd.Timestamp("2016-12-15") if len(g) else True; me = (nan,) * 3
            if not old and len(c) and g["date"].iloc[-1] == r.date:
                N = len(c); me = (float(sum(c[j] > c[:j].max() for j in range(max(1, N - 20), N))), float(sum(c[j] < c[:j].min() for j in range(max(1, N - 20), N))), c[-1] / c.max() - 1)
            for k, m in zip(t, me):
                v = getattr(r, k); q = t[k]; q[0] += 1; q[1 if (np.isnan(v) and np.isnan(m)) or near(v, m, 1e-3) else 2 if np.isnan(v) else 3 if np.isnan(m) else 4] += 1
        for k, v in t.items():
            n("since listing " + k, *v)

    def peers():
        nights = np.random.default_rng(12).choice(a["date"].unique(), 12, replace=False); hd = pd.concat([pq.read_table(box.get("feature_wave1_v1/sec/headers_%03d.parquet" % i)).to_pandas() for i in range(4)]); hd = hd[(hd["status"] == 200) & hd["biz"].notna()].sort_values("available_at"); S = a[a["date"].isin(nights)]; P = read(box, S1 + "prices_daily.parquet", ["sid", "date", "h", "c", "v", "n"], stock=sorted(set(S["sid"])), key="sid", when="date", start="2023-11-01", end="2025-05-30"); P = P[(P["v"] > 0) & (P["n"] > 0)].sort_values(["sid", "date"]); P["up"] = P["h"] / P.groupby("sid")["c"].shift() - 1; S = S.merge(P[["sid", "date", "up"]], on=["sid", "date"], how="left"); t = [0] * 4
        for d, g in S.groupby("date"):
            sic = pd.to_numeric(hd[hd["available_at"] <= d + pd.Timedelta(minutes=1240)].drop_duplicates("stock", keep="last").set_index("stock")["sic"], errors="coerce").reindex(g["stock"]).to_numpy(float); ran = (g["up"] >= .3 - 1e-6).to_numpy(); third = np.minimum((g["mcap"].fillna(-1).rank(pct=True).to_numpy() * 3).astype(int), 2); x = pd.DataFrame({"k": sic * 10 + third, "r": ran * 1.0}); o = x.groupby("k")["r"].transform("sum") - x["r"]; k = np.isfinite(sic) & g["rel_peer_ran"].notna().to_numpy(); t[0] += k.sum(); t[1] += ((o.to_numpy() > 0) == (g["rel_peer_ran"] == 1).to_numpy())[k].sum(); t[2] += (g["rel_peer_ran"] == 1).sum(); t[3] += ran.sum()
        n("peers rows same flagged ran", *t); f = a["rel_name_alike"] == 1; n("name alike evenings and share per thousand", f.sum(), 1000 * f.mean())

    def halts():
        tot = [0] * 9; three = [0] * 6
        for mo in ("2024-03", "2024-10", "2025-02"):
            p = pd.Period(mo); H = read(box, REC + "halts.parquet", ["evidence_id", "stock_id", "event_time", "reason_code", "pause_threshold_price"], stock=ids, when="event_time", start=p.start_time, end=p.end_time); H = H[H["reason_code"].isin(["LUDP", "M"])]; H = H.merge(pq.read_table(box.get("feature_wave1_v1/bars/halts_%s.parquet" % mo)).to_pandas()[["evidence_id", "up"]], on="evidence_id"); b = read(box, "full_real/intraday5m/%s.parquet" % mo, ["stock_id", "ts", "o", "h", "l", "c", "v", "vw"], stock=sorted(set(H["stock_id"]))); b = b[b["v"] > 0]; b["ts"] = pd.to_datetime(b["ts"]).astype("datetime64[ns]"); G = dict(tuple(b.sort_values("ts").groupby("stock_id")))
            for r in H.itertuples():
                g = G.get(r.stock_id); tot[0] += 1
                if g is None:
                    continue
                q = g[(g["ts"] <= r.event_time) & (g["ts"] > r.event_time - pd.Timedelta(minutes=10))]
                if len(q) < 2 or r.event_time - q["ts"].iloc[-1] >= pd.Timedelta(minutes=5):
                    tot[1] += 1; continue
                x, y = q.iloc[-1], q.iloc[-2]; hold = np.sign(x["c"] - y["vw"]); move = abs(x["c"] / y["vw"] - 1); tot[2] += 1; tot[3] += hold == r.up; tot[4] += hold == -r.up
                if move >= .05:
                    tot[5] += 1; tot[6] += hold == r.up; tot[7] += hold == -r.up
                th = pd.to_numeric(str(r.pause_threshold_price).replace("$", "").strip(), errors="coerce")
                if th == th and th > 0 and .3 < th / y["vw"] < 3 and abs(th / y["vw"] - 1) > .03:
                    s = np.sign(th - y["vw"]); three[0] += 1; three[1] += s == hold; three[2] += s == r.up
        n("halt side all no bar compared same opposite clear moves of them same opposite", *tot[:8]); n("halts with a threshold price and bar of the halt right and stored side right", *three[:3])
    guard(say, "halts", halts, J)

    def trap():
        FC = read(box, S1 + "fin_facts.parquet", ["cik", "unit", "field"], stock=ck, key="cik", when="usable_from", start="2023-06-01"); FC = FC[FC["field"].isin(["cash", "ocf"])]; bad = set(FC.loc[FC["unit"] != "USD", "cik"]) - set(FC.loc[FC["unit"] == "USD", "cik"]); m = a["cash_trap"].notna(); n("cash trap known above zero foreign currency", m.sum(), (a["cash_trap"] > 0).sum(), ((a["cash_trap"] > 0) & a["cik"].isin(bad)).sum(), (a["cash_trap"] >= 50).sum()); E = read(box, S2 + "events.parquet", ["stock_id", "type", "amount", "available_at"], stock=ids, when="available_at", start="2023-01-01"); s = E[E["type"].isin(["offering_priced", "registered_direct", "atm_program", "offering_closed"]) & (E["amount"] > 0)].sort_values(["stock_id", "available_at"]); again = (s["stock_id"] == s["stock_id"].shift()) & (s["available_at"] - s["available_at"].shift() <= D(10)) & ((s["amount"] / s["amount"].shift() - 1).abs() < .02); n("amount events programmes and the same amount again within ten days", len(s), (s["type"] == "atm_program").sum(), again.sum())
        n("dollars of programmes among them per thousand", 1000 * s.loc[s["type"] == "atm_program", "amount"].sum() / s["amount"].sum())
    box.put("late.json", J)
