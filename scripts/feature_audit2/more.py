"""Step 5: the rest of the card and of the new builds, on the sample and, for the combinations, on all rows."""
import re, traceback
import numpy as np, pandas as pd, pyarrow.parquet as pq
import bars as B, signals, sample, diag1
from diag2 import guard
from diag1 import D
from load import read, S1, S2, REC
import card1
nan = np.nan; NS = lambda s: pd.to_datetime(s).to_numpy("datetime64[ns]")
US = set("AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY PR X1".split())


def combos(box, say, J):
    n = lambda what, *v: say(what, [int(x) for x in v]); W = pq.read_table(box.get("feature_wave1_v1/wave1.parquet")).to_pandas(); s = read(box, "feature_gate_v1/spine.parquet", cols=["stock", "date", "close", "mcap", "sparks10", "spark_ago", "touch_ago", "cooled", "eve_usd_rel", "ret1", "ret5", "relvol"]); s["row"] = np.arange(len(s)); a = W.merge(s.drop(columns=["stock", "date"]), on="row"); c = pd.concat([pq.read_table(box.get("feature_gate_v1/card/%s.parquet" % q), columns=["row", "cash_quarters", "supply_open", "float_turn_sessions", "t3_float_under_20m", "off90"]).to_pandas() for q in card1.CARD]); a = a.merge(c, on="row", how="left"); g = a.groupby("date"); top = lambda k, q: g[k].rank(pct=True) > q; z = lambda k, lo, hi: a[k].between(lo, hi)
    M = {"c_rs_short": (a.rs20 == 1) & (top("si_float", .8) | (a.thr_on_list == 1) | (a.ftd_change > 0)), "c_pump_setup": (a.pt_prior_episode120 == 1) & (a.pt_registration120 == 1) & (a.first_volume3 == 1), "c_deadline_sub1": z("deadline_days", 0, 30) & (a.close < 1) & (a.rs_pending == 0), "c_restart_hot_market": (a.touch_ago <= 10) & (a.cooled == 1) & (a.md_runners_today > 0), "c_split_tomorrow": z("rs_days_to", 1, 4), "c_cash_out_news": (a.cash_quarters < 2) & (a.nw_any3 == 1) & (a.supply_open == 1),
         "c_theme_laggard": (a.rel_theme_ran > .2) & (a.ret5 < .1), "c_digested_restart": (a.offering_digested > 3) & (a.sparks10 >= 1), "c_report_quiet": z("exp_report_days", 0, 3) & (a.sparks10 == 0), "c_new_holder_tiny": (a.new_5pct_holder90 == 1) & (a.mcap < 2e7), "c_ring_registration": top("filer_agent_ring", .8) & (a.pt_registration120 == 1), "c_ten_cent_clock": z("ten_cent_left", 1, 5) & a.no_grace.notna(), "c_halt_then_cool": z("halt_up_first_age", 2, 5) & (a.cooled == 1), "c_insiders_quiet": (a.cluster_buy90 == 1), "c_squeeze_setup": top("si_float", .9) & (a.float_turn_sessions < 5),
         "c_news_asleep": (a.nw_good_tonight == 1) & (a.eve_usd_rel > 0), "c_faller_no_sale": (a.ret1 <= -.15 + 1e-6) & ~(a.touch_ago <= 10), "c_faller_after_sale": (a.ret1 <= -.15 + 1e-6), "c_tiny_sparks_nosale": (a.t3_float_under_20m == 1) & (a.sparks10 >= 2), "c_date_quiet": (z("exp_report_days", 0, 7) | z("ann_report_days", 0, 7) | z("ev_meeting_vote", 0, 7) | z("sec_deadline_days", 0, 7) | z("deadline_days", 0, 7) | z("rs_days_to", 0, 7)) & (a.relvol < 1) & ~(a.spark_ago <= 5)}
    for k, m in M.items():
        if k in a:
            f = a[k] == 1; n("combination " + k + " stored mine both missing and stocks", f.sum(), m.sum(), (f & m).sum(), a[k].isna().sum(), a.loc[f, "stock"].nunique())
    h = a["ev_halt_pending"] == 1; n("halt pending now", h.sum()); n("deficiency now", (a.deficiency_open == 1).sum()); n("wave rows and columns", len(W), W.shape[1])


def cash_why(res, box, say, J):
    n = lambda what, *v: say(what, [int(x) for x in v]); ids = sorted({r[2] for r in res}); U = read(box, S1 + "universe_daily.parquet", ["stock_id", "cik"], stock=ids, when="date", start="2023-12-01").dropna().drop_duplicates("stock_id"); cik = dict(zip(U.stock_id, U.cik.astype(int))); Q = read(box, S1 + "fin_quarterly.parquet", cols=["cik", "end", "cash", "ocf", "usable_from", "ocf_how", "burn_q", "runway_q"], stock=sorted(set(cik.values())), key="cik", when="usable_from", start="2021-06-01"); F = read(box, S1 + "fin_facts.parquet", cols=["cik", "concept", "unit", "start", "end", "value", "field", "usable_from", "form"], stock=sorted(set(cik.values())), key="cik", when="usable_from", start="2021-06-01"); Q = dict(tuple(Q.groupby("cik"))); F = dict(tuple(F.groupby("cik"))); C = {}; ex = []
    for row, kind, st, night, o, info, err, lab in res:
        me = o.get("cash_quarters", nan); k = cik.get(st)
        if lab is None or k not in Q or np.isnan(lab) or np.isnan(me) or card1.near(lab, me):
            continue
        q = Q[k]; q = q[q.usable_from <= pd.Timestamp(night)]; r = q[q.runway_q.notna()].sort_values(["end", "usable_from"]).iloc[-1:]; f = F[k]; f = f[f.usable_from <= pd.Timestamp(night)]; cs = f[(f.field == "cash")]; nc = cs.end.max(); oc = f[f.field == "ocf"]; no = oc.end.max()
        if not len(r):
            continue
        r = r.iloc[0]; e = "older quarter than the newest" if r.end < min(nc, no) else "cash from another line" if len(z := cs[(cs.end == r.end)]) and not np.isclose(z.value, r.cash, rtol=1e-6).all() else "how " + str(r.ocf_how).replace("(/4)", "").replace("-", " ").strip()
        C[e] = C.get(e, 0) + 1; w = oc[oc.end == no].drop_duplicates(["start", "end", "value"]); ex.append([st, night, lab, round(me, 3), str(r.end.date()), float(r.cash or 0), float(r.ocf or 0), str(r.ocf_how), str(nc.date()), sorted(set(cs[cs.end == nc].value))[:3], [[str(a.date()), str(b.date()), v] for a, b, v in zip(w.start, w.end, w.value)][:4]])
    for e, k in C.items():
        n("cash differs because " + re.sub(r"[^a-z ]", "", e), k)
    J["cash_examples"] = ex[:25]


def main(box, say):
    J = {}; n = lambda what, *v: say(what, [int(x) for x in v]); guard(say, "combos", lambda: combos(box, say, J), J)
    s = sample.spine(box); rows = sample.draw(box, s, lambda *a: None); ids = sorted(set(rows["stock"])); c, w = card1.stored(box, rows["row"].tolist()); U0 = read(box, S1 + "universe_daily.parquet", ["stock_id", "cik"], stock=ids, when="date", start="2023-12-01"); f = card1.frames(box, ids, None, sorted({int(x) for x in U0["cik"].dropna().unique()})); cal = card1.calendar(box); G = {k: dict(tuple(v.groupby("cik" if k == "facts" else "sid" if k == "P" else "stock_id"))) for k, v in f.items() if isinstance(v, pd.DataFrame)}; G["empty"] = {k: v.iloc[:0] for k, v in f.items() if isinstance(v, pd.DataFrame)}; G["ftd_release"] = f["ftd_release"]
    res = [x for st, g in rows.groupby("stock") for x in card1.one(st, g, G, cal)]; guard(say, "cash", lambda: cash_why([r + (float(c.loc[r[0], "cash_quarters"]) if r[0] in c.index else None,) for r in res], box, say, J), J)
    X = pq.read_table(box.get("feature_wave1_v1/texts.parquet")).to_pandas(); X = X[X["stock"].isin(ids)]; X["t"] = np.where(X["ts_quality"].isin(["date only (conservative)", "dateline (conservative)"]), X["available_at"].dt.normalize() + D(1), X["available_at"]); X = dict(tuple(X.groupby("stock"))); hd = pd.concat([pq.read_table(box.get("feature_wave1_v1/sec/headers_%03d.parquet" % i)).to_pandas() for i in range(4)]); hd = hd[hd["stock"].isin(ids) & (hd["status"] == 200)]; H = dict(tuple(hd.sort_values("available_at").groupby("stock"))); halts = read(box, REC + "halts.parquet", ["stock_id", "event_time", "available_at", "reason_code", "evidence_id"], stock=ids, when="available_at", start="2023-11-01"); up = pd.concat([pq.read_table(box.get("feature_wave1_v1/bars/halts_%s.parquet" % m)).to_pandas() for m in pd.period_range("2023-11", "2025-05", freq="M")]); halts = halts.merge(up[["evidence_id", "up"]], on="evidence_id", how="left"); HL = dict(tuple(halts.groupby("stock_id"))); vp = read(box, S2 + "variable_price.parquet", stock=ids, when="public_time"); VP = dict(tuple(vp.groupby("stock_id"))); RH = read(box, S2 + "raise_history.parquet", stock=ids); RH = dict(tuple(RH.groupby("stock_id"))); tab, ex = {}, {}
    def put(src, k, lab, me, tag):
        t = tab.setdefault(src + " " + k, [0, 0, 0, 0, 0]); t[0] += 1; a, b = np.isnan(lab), np.isnan(me); j = 1 if (a and b) or (not a and not b and card1.near(lab, me, 1e-3)) else 2 if a else 3 if b else 4; t[j] += 1
        if j > 1 and len(ex.setdefault(src + " " + k, [])) < 5:
            ex[src + " " + k].append(tag + [lab, me])
    for r in rows.itertuples():
        st, night = r.stock, r.date; u = G["U"][st]; ul = u[u["date"] == night]
        if not len(ul):
            continue
        ul = ul.iloc[-1]; o = {}; XX = G["X"].get(st); XX = XX if XX is not None else pd.DataFrame({"eff": pd.to_datetime([]), "split_ratio": []}); p = pd.concat([G["P"][x] for x in sorted(set(u["sid"])) if x in G["P"]]); q = B.chain(u, p, XX, night); sess = cal[cal <= np.datetime64(night)]; cut, four = np.datetime64(night) + np.timedelta64(1240, "m"), np.datetime64(night) + np.timedelta64(960, "m"); back = lambda k: sess[-1 - k] + np.timedelta64(1240, "m")
        try:
            tr = q["tr"] & (q["d"] >= np.datetime64("2022-06-01")); E = G["events"].get(st, G["empty"]["events"]); E = E[E["available_at"] <= pd.Timestamp(cut)]; et, ty = NS(E["available_at"]), E["type"].to_numpy(object); rs = NS(XX.loc[XX["split_ratio"] < 1 / 1.2, "eff"])
            if tr.sum() > 5 and q["d"][tr][-1] >= sess[-6]:
                sg = signals.both(*(q[k][tr].astype(float) for k in "ohlcv"), q["d"][tr], cal, et, et[(E["family"] == "Share supply").to_numpy()], rs); o["r82_r8"], o["r82_r9"] = sg
            # episodes of my own reading: a high of twice the lowest close of ten sessions on five times the usual dollars and a million, and 70% of the rise given back within twenty sessions
            h, cl, usd, d = q["h"][q["tr"]], q["c"][q["tr"]], q["usd"][q["tr"]], q["d"][q["tr"]]; ends = set()
            for t in range(25, len(h)):
                lo = cl[t - 10:t].min(); j = t - 10 + int(np.flatnonzero(cl[t - 10:t] == lo)[-1])
                if h[t] >= 2 * lo * (1 - 1e-6) and h[t] >= h[t - 10:t].max() and usd[j + 1:t + 1].max(initial=0) >= max(5 * np.median(usd[max(0, j - 20):j]), 1e6) and cl[j + 1:t + 1].max(initial=0) >= 1.5 * lo * (1 - 1e-6):
                    for z in range(t + 1, min(len(h), t + 21)):
                        if h[z] > h[t]:
                            break
                        if h[t] - cl[z] >= .7 * (h[t] - lo):
                            ends.add(z); break
            o["pt_prior_episode120"] = float(any(d[z] > sess[-121] for z in ends)); o["t10_prior_pump_or_rs"] = float((rs > np.datetime64(night) - np.timedelta64(365, "D")).any() and (rs <= np.datetime64(night)).any() or len(ends) > 0)
            vol = q["v"][q["tr"]]; vr = np.array([vol[i] / np.median(vol[max(0, i - 20):i]) if i >= 10 else nan for i in range(max(0, len(vol) - 21), len(vol))]); o["first_volume3"] = float(vr[-1] >= 3 and not (vr[:-1] >= 3).any()) if len(vr) and vr[-1] == vr[-1] and q["d"][q["tr"]][-1] == np.datetime64(night) else nan
            # releases
            x = X.get(st); wa = sess[-4] + np.timedelta64(960, "m"); x = x[x["t"] <= pd.Timestamp(cut)] if x is not None else None
            has = lambda m, a: float(x is not None and bool((m & (NS(x["t"]) > a)).any())); al = np.ones(len(x), bool) if x is not None else None; cls = ("contract", "fda", "ai_crypto", "partner", "deal", "results", "financing", "listing")
            for k in cls:
                o["nw_%s3" % k] = has(x["c_" + k].to_numpy(bool), wa) if x is not None else 0.
            o["nw_any3"] = has(al, wa) if x is not None else 0.; good = (x[["c_contract", "c_fda", "c_ai_crypto", "c_partner", "c_deal"]].any(axis=1) & ~x[["c_financing", "c_listing", "c_results"]].any(axis=1)).to_numpy() if x is not None else None; o["nw_good3"], o["nw_good_tonight"] = (has(good, wa), has(good, four)) if x is not None else (0., 0.); ex_only = x["is_exhibit"].to_numpy(bool) if x is not None else None; o["_any3_exhibit"] = has(ex_only, wa) if x is not None else 0.
            tt = NS(x["t"]) if x is not None else np.array([], "datetime64[ns]"); o["pr_count20"] = float(len(np.unique(tt[tt > back(20)].astype("datetime64[D]")))); o["nw_silence_broken"] = float((tt > back(1)).any() and not ((tt <= back(1)) & (tt > back(1) - np.timedelta64(60, "D"))).any()); o["strategic_review"] = float(x is not None and bool((x["c_strategic"].to_numpy(bool) & (tt > cut - np.timedelta64(365, "D"))).any())); o["ir_agreement"] = float(x is not None and bool((x["c_awareness"].to_numpy(bool) & (tt > cut - np.timedelta64(120, "D"))).any()))
            fl = G["filings"].get(st, G["empty"]["filings"]); fl = fl[fl["available_at"] <= pd.Timestamp(cut)]; o["t6_releases_3days20"] = float(fl.loc[(fl["available_at"] > pd.Timestamp(back(20))) & fl["form"].isin(["8-K", "6-K"]), "available_at"].dt.normalize().nunique() >= 3)
            o["buyback_open"], o["cluster_buy90"] = (float(((ty == k) & (et > cut - np.timedelta64(m, "D"))).any()) for k, m in (("buyback", 365), ("cluster_buy", 90))); reg = np.isin(ty, ["registration_effective", "shelf_effective"]) & (et > cut - np.timedelta64(365, "D")); sale = et[np.isin(ty, ["offering_priced", "registered_direct", "atm_program", "offering_closed"])]; o["supply_waiting_days"] = float((cut - et[reg].max()) / np.timedelta64(1, "D")) if reg.any() and not (sale > et[reg].max()).any() else nan
            v = VP.get(st); o["t5_supply_or_varprice"] = float(card1_supply(G, st, night, cut) or (v is not None and bool(((v["public_time"] <= pd.Timestamp(cut)) & (v["public_time"] > pd.Timestamp(cut) - D(365))).any())))
            # who and where
            y = H.get(st); y = y[y["available_at"] <= pd.Timestamp(cut)] if y is not None else None
            if y is not None and len(y):
                yb = y[y["biz"].notna()]; o["pt_cn_hk_based"] = float(yb["biz"].iloc[-1] in ("F4", "K3", "F5", "U0", "N8")) if len(yb) else nan; inc = yb["inc"].iloc[-1] if len(yb) else None; o["offshore_inc"] = float(inc not in US) if inc is not None and inc == inc else nan
            sec = G["sec"].get(st); fd = NS(sec["first_date"])[0]; o["pt_ipo_age"] = 500. if fd < np.datetime64("2017-01-01") else float(min((cal[(cal > fd) & (cal <= np.datetime64(night))]).size, 500))
            hh = HL.get(st); t0 = NS(hh["available_at"]) if hh is not None else np.array([], "datetime64[ns]"); m = (hh["reason_code"].isin(["LUDP", "LUDS", "M"]) & (hh["up"] == 1)).to_numpy() if hh is not None else np.array([], bool); o["up_halts5"], o["up_halts20"] = float((m & (t0 > back(5)) & (t0 <= cut)).sum()), float((m & (t0 > back(20)) & (t0 <= cut)).sum())
            rh = RH.get(st)
            if rh is not None:
                fk = E.groupby("event_id")["available_at"].min(); z = rh[(rh["amount"] > 0) & rh["event_id"].isin(set(fk.index)) & (rh["kind"] != "raise reported in a periodic report") & (rh["kind"] != "Form D notice")].copy()
                if len(z):
                    z["k"] = z["event_id"].map(fk); z = z.sort_values("k"); z = z.iloc[-1]; day = np.datetime64(z["k"].normalize(), "ns")
                    if day > cut - np.timedelta64(365, "D"):
                        o["offering_digested"] = min(float(q["usd"][q["d"] > day].sum()) / float(z["amount"]), 10)
            o.setdefault("offering_digested", nan)
            wd = pd.Timestamp(cal[np.searchsorted(cal, np.datetime64(night)) + 1]); o["md_weekday"] = float(wd.weekday())
        except Exception as e:
            k = "error more %s line %d" % (type(e).__name__, [z for z in traceback.extract_tb(e.__traceback__) if "feature_audit2" in z.filename][-1].lineno); tab[k] = [tab.get(k, [0])[0] + 1]
        for k, v in o.items():
            for src, t in (("card", c), ("new", w)):
                if r.row in t.index and k in t.columns:
                    put(src, k, float(t.loc[r.row, k]), float(v), [st, str(night.date()), r.kind])
        if "_any3_exhibit" in o and r.row in w.index:
            put("new", "nw_any3 exhibits only", float(w.loc[r.row, "nw_any3"]), o["_any3_exhibit"], [st, str(night.date()), r.kind])
    for k, t in sorted(tab.items()):
        say(k, [int(z) for z in t])
    def agents():
        S = s[["stock", "date", "row", "sid"]]; C = pd.concat([pq.read_table(box.get("feature_gate_v1/card/%s.parquet" % z), columns=["row", "fa_self", "fa_mates"]).to_pandas() for z in ("2024Q2", "2025Q1")]); S = S.merge(C, on="row"); nights = np.random.default_rng(3).choice(S["date"].unique(), 3, replace=False); F = read(box, REC + "filings.parquet", ["stock_id", "form", "available_at", "accession", "cik"], stock=S["stock"].unique(), when="available_at", start="2023-03-01"); F = F[~F["form"].str.upper().str.match(r"^(3|4|5|144|25|25-NSE|EFFECT|UPLOAD|LETTER|CERT.*|DFAN14A|NO ACT|REVOKED|SC 13.*|SCHEDULE 13.*|SC TO.*|SC 14.*|PX14A.*|15-1.*)(/A)?$")]; F["who"] = F["accession"].str.replace("-", "").str[:10]; t = [0] * 5
        for nt in nights:
            z = F[F["available_at"] <= pd.Timestamp(nt) + pd.Timedelta(minutes=1240)].sort_values("available_at").drop_duplicates("stock_id", keep="last"); q = S[S["date"] == nt].merge(z, left_on="stock", right_on="stock_id"); q["self"] = pd.to_numeric(q["who"], errors="coerce") == q["cik"]; m = q[~q["self"]].groupby("who")["stock"].transform("size") - 1; q["m"] = m.reindex(q.index).fillna(0); q = q[q["fa_mates"].notna()]; t = [t[0] + len(q), t[1] + int((q["self"] == (q["fa_self"] == 1)).sum()), t[2] + int((q["m"] == q["fa_mates"]).sum()), t[3] + int((abs(q["m"] - q["fa_mates"]) <= .05 * q["m"] + 2).sum()), t[4] + int(q["who"].nunique())]
        n("agents rows self same mates same mates near senders", *t)
    guard(say, "agents", agents, J)
    def touch():
        S = s[(s["mcap"] < 6e7) & s["date"].between("2025-03-10", "2025-03-31")].sample(900, random_state=5); S = S.merge(read(box, "feature_gate_v1/spine.parquet", ["stock", "date", "touch_ago", "cooled", "eve_move"]), on=["stock", "date"]); st = sorted(set(S["stock"])); b = pd.concat([read(box, "full_real/intraday5m/2025-%02d.parquet" % z, cols=["stock_id", "ts", "h", "v"], stock=st) for z in (1, 2, 3)]); b = b[b["v"] > 0]; ts = pd.to_datetime(b["ts"]).astype("datetime64[ns]"); b["d"] = ts.dt.normalize(); b = b[(ts.dt.hour * 60 + ts.dt.minute) < 1200]; hi = b.groupby(["stock_id", "d"])["h"].max(); U = read(box, S1 + "universe_daily.parquet", cols=["stock_id", "sid", "date", "close"], stock=st, when="date", start="2025-01-02", end="2025-04-01").drop_duplicates(["stock_id", "date"], keep="last"); cl = U.set_index(["stock_id", "date"])["close"]; X2 = read(box, S1 + "splits.parquet", when="eff", start="2025-01-02").merge(U[["stock_id", "sid"]].drop_duplicates(), on="sid"); bad = set(X2["stock_id"]); sc = pd.DatetimeIndex(cal); t = [0] * 5; e = []
        for z in S.itertuples():
            if z.stock in bad:
                continue
            i = sc.get_loc(z.date); last = None
            for j in range(i - 25, i):
                p = cl.get((z.stock, sc[j]), nan)
                for q in range(j + 1, min(j + 6, i + 1)):
                    if hi.get((z.stock, sc[q]), nan) >= 1.3 * p * (1 - 1e-6):
                        last = max(last or 0, q); break
            me = float(i - last + 1) if last is not None and i - last < 20 else nan; a, m = np.isnan(z.touch_ago), np.isnan(me); t[0] += 1; t[1 if (a and m) or z.touch_ago == me else 2 if a else 3 if m else 4] += 1
            if z.touch_ago != me and not (a and m) and len(e) < 25:
                e.append([z.stock, str(z.date.date()), float(z.touch_ago), me])
        n("touch ago compared same lab missing mine missing differ", *t); J["touch"] = e
    guard(say, "touch", touch, J); J["table"], J["examples"] = tab, ex; box.put("more.json", J)


def card1_supply(G, st, night, cut):
    S = G["supply"].get(st)
    if S is None:
        return False
    E = G["events"].get(st, G["empty"]["events"]); fk = E.groupby("event_id")["available_at"].min(); p = S["event_id"].map(fk); return bool((S["item"].isin(["shelf", "ATM program", "equity line"]) & (S["start"] <= night) & (S["end"] >= night) & ~(p > pd.Timestamp(cut))).any())
