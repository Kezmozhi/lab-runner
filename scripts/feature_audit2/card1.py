"""Step 1: my own values of the stored card and of the new builds on the sample, held against what is stored. Counts to the log, examples to the private folder."""
import sys, time, traceback
import numpy as np, pandas as pd
import bars as B, records as R, sample
from load import read, S1, S2, REC

CARD = ["2024Q1", "2024Q2", "2024Q3", "2024Q4", "2025Q1", "2025Q2"]


def stored(box, rows):
    c = pd.concat([read(box, "feature_gate_v1/card/%s.parquet" % q, stock=rows, key="row") for q in CARD]); w = read(box, "feature_wave1_v1/wave1.parquet", stock=rows, key="row"); return c.set_index("row"), w.set_index("row")


def frames(box, ids, sids, ciks):
    s = lambda p, cols=None, **k: read(box, p, cols=cols, stock=ids, **k); f = {}
    f["U"] = s(S1 + "universe_daily.parquet", ["stock_id", "sid", "date", "is_dup", "close", "dv20", "shares", "shares_src", "shares_age", "mcap", "listed", "cik", "sec_type", "sic", "member"], when="date"); f["U"] = f["U"][~f["U"]["is_dup"].astype(bool)]
    allsid = sorted(set(f["U"]["sid"])); f["P"] = read(box, S1 + "prices_daily.parquet", ["sid", "date", "o", "h", "l", "c", "v", "n", "dv", "raw_c"], stock=allsid, key="sid", when="date", start="2021-01-01"); X = read(box, S1 + "splits.parquet", stock=allsid, key="sid", when="eff"); m = f["U"][["stock_id", "sid"]].drop_duplicates(); f["X"] = X.merge(m, on="sid")
    t = dict(when="available_at", start="2021-01-01")
    f["filings"] = s(REC + "filings.parquet", ["stock_id", "form", "available_at", "items", "accession", "cik", "ts_quality"], **t); f["releases"] = s(REC + "releases.parquet", ["stock_id", "form", "available_at", "accession", "is_exhibit"], when="available_at", start="2023-01-01")
    f["events"] = s(S2 + "events.parquet", ["stock_id", "type", "family", "reliability", "available_at", "ts_quality", "event_id", "amount"], **t); f["supply"] = s(S2 + "supply_calendar.parquet", ["stock_id", "item", "start", "end", "event_id", "amount"], when="start")
    f["si"] = s(REC + "short_interest.parquet", ["stock_id", "available_at", "currentShortPositionQuantity", "previousShortPositionQuantity", "daysToCoverQuantity", "stockSplitFlag", "settlementDate", "symbol", "revisionFlag"], when="available_at", start="2023-06-01")
    f["insider"] = s(REC + "insider.parquet", ["stock_id", "available_at", "event_time", "code", "price", "accession", "owner", "plan_10b5_1", "form"], when="available_at", start="2023-06-01"); f["halts"] = s(REC + "halts.parquet", ["stock_id", "available_at", "halt_date", "reason_code"], when="available_at", start="2023-06-01")
    f["ipo"] = s(REC + "ipo.parquet", ["evidence_id", "stock_id", "public_time", "available_at"], when="available_at").merge(read(box, REC + "ipo_text.parquet", ["evidence_id", "cover", "lockup"]), on="evidence_id"); f["threshold"] = s(REC + "threshold.parquet", ["stock_id", "event_time", "available_at", "symbol"], when="available_at", start="2023-06-01")
    f["ftd"] = s(REC + "ftd.parquet", ["stock_id", "event_time", "available_at", "fails"], when="available_at", start="2023-06-01"); rel = read(box, REC + "ftd.parquet", ["available_at"], when="available_at", start="2023-06-01"); f["ftd_release"] = np.sort(rel["available_at"].unique()).astype("datetime64[ns]")
    f["shortvol"] = s(REC + "short_volume.parquet", ["stock_id", "event_time", "available_at", "short_volume", "finra_total_volume"], when="available_at", start="2023-12-01")
    f["facts"] = read(box, S1 + "fin_facts.parquet", ["cik", "concept", "unit", "start", "end", "value", "form", "field", "pref", "version", "usable_from"], stock=ciks, key="cik", when="usable_from", start="2021-01-01"); f["reports"] = s(S2 + "earnings_calendar.parquet", ["stock_id", "form", "period_end", "filed"], when="filed")
    f["float"] = s("v11c/stage5/scores_daily.parquet", ["stock_id", "date", "float", "float_basis", "ttm_revenue", "fin_runway_q", "release_days20"], when="date"); f["sec"] = read(box, S1 + "securities.parquet", ["stock_id", "first_date", "last_date"], stock=ids)
    return f


def calendar(box):
    """days on which many stocks traded"""
    x = read(box, S1 + "prices_daily.parquet", ["date"], when="date", start="2021-01-01")["date"].value_counts(); return np.sort(x.index[x > .2 * x.median()].to_numpy("datetime64[ns]"))


def near(a, b, tol=2e-4):
    return (np.isnan(a) and np.isnan(b)) or a == b or abs(a - b) <= tol * max(1e-3, abs(a), abs(b)) + 1e-6


def one(stock, rows, G, cal):
    """all sample evenings of one stock"""
    out = []; g = lambda k, by="stock_id": G[k].get(stock); u = G["U"][stock]; X = G["X"].get(stock); X = X if X is not None else pd.DataFrame({"eff": pd.to_datetime([]), "split_ratio": []}); empty = G["empty"]
    p = pd.concat([G["P"][x] for x in sorted(set(u["sid"])) if x in G["P"]]); base = {k: G[k].get(stock, empty[k]) for k in ("filings", "releases", "events", "supply", "si", "insider", "halts", "ipo", "threshold", "ftd", "shortvol", "reports")}
    fl = G["float"].get(stock, empty["float"]); fk = base["events"].groupby("event_id")["available_at"].min()
    for row in rows.itertuples():
        night = row.date; ul = u[u["date"] == night]
        if not len(ul):
            continue
        ul = ul.iloc[-1]; fr = fl[fl["date"] == night]; ok = len(fr) and fr["float_basis"].iloc[-1] in ("estimated", "cover-page estimate"); flo = float(fr["float"].iloc[-1]) if ok else np.nan; sh = float(ul["shares"]) if ul["shares"] == ul["shares"] else np.nan
        o, info, err = {}, {}, None
        try:
            q = B.chain(u, p, X, night); a, b = B.features(q, night, cal, sh, flo); o.update(a); info.update(b); tr = q["tr"] & (q["d"] >= np.datetime64("2022-06-01")); n_all = int(tr.sum())
            if n_all >= 30:
                o.update(B.stages(*(q[k][tr] for k in "hlcv"))); z = np.flatnonzero(tr)[-300:]; info["short_stage"] = {k: v for k, v in B.stages(*(q[k][z] for k in "hlcv")).items() if k in ("s84_s3", "s84_s4", "s84_s5", "s84_s6") or (v == 1 and k.startswith(("s84_s1", "s84_s2")))}
        except Exception as e:
            err = "bars " + type(e).__name__ + " %d" % traceback.extract_tb(e.__traceback__)[-1].lineno
        try:
            sec = G["sec"].get(stock); f = dict(base, splits=X, first_known=fk, facts=G["facts"].get(int(ul["cik"]) if ul["cik"] == ul["cik"] else -1, empty["facts"]), first_day=sec["first_date"].iloc[0] if sec is not None else None, ftd_release=G["ftd_release"], share_hist=u[["date", "shares"]].dropna(), shares_age=float(ul["shares_age"]) if ul["shares_age"] == ul["shares_age"] else None)
            a, b = R.features(f, night, cal, sh, flo, row.close, row.mcap, ul["cik"]); o.update(a); info.update(b)
            f3, f1, a5, c5, e5 = (o.get(k, np.nan) for k in ("f85_f3", "f85_f1", "f85_f5a", "f85_f5c", "f85_f5e"))
            if all(x == x for x in (f3, f1, a5, c5)):
                o["f85_fading"] = float(f1 >= 20 and f3 <= .6 and a5 <= -.15 and c5 <= 1); o["f85_dried_up"] = float(o["f85_fading"] == 1 and e5 >= -.03 and f3 <= .4)
            info.update(ttm=float(fr["ttm_revenue"].iloc[-1]) if len(fr) else np.nan, basis=str(fr["float_basis"].iloc[-1]) if len(fr) else "none", shares_src=str(ul["shares_src"]), rel_days20=int(fr["release_days20"].iloc[-1]) if len(fr) else -1)
        except Exception as e:
            err = (err or "") + " records " + type(e).__name__ + " %d" % traceback.extract_tb(e.__traceback__)[-1].lineno
        out.append((row.row, row.kind, stock, str(night.date()), o, info, err))
    return out


def build(box, say):
    s = sample.spine(box); rows = sample.draw(box, s, say); say("sample evenings", len(rows)); ids = sorted(set(rows["stock"])); say("sample stocks", len(ids)); c, w = stored(box, rows["row"].tolist())
    U0 = read(box, S1 + "universe_daily.parquet", ["stock_id", "cik"], stock=ids, when="date", start="2023-12-01"); ciks = sorted({int(x) for x in U0["cik"].dropna().unique()}); f = frames(box, ids, None, ciks)
    cal = calendar(box); say("sessions", len(cal))
    G = {k: dict(tuple(v.groupby("cik" if k == "facts" else "sid" if k == "P" else "stock_id"))) for k, v in f.items() if isinstance(v, pd.DataFrame)}; G["empty"] = {k: v.iloc[:0] for k, v in f.items() if isinstance(v, pd.DataFrame)}; G["ftd_release"] = f["ftd_release"]
    res = []
    for st, g in rows.groupby("stock"):
        res += one(st, g, G, cal)
    return rows, c, w, res


def main(box, say):
    rows, c, w, res = build(box, say); errs = {}; tab = {}; ex = {}
    for row, kind, st, night, o, info, err in res:
        if err:
            errs[err] = errs.get(err, 0) + 1
        for src, t in (("card", c), ("new", w)):
            if row not in t.index:
                continue
            r = t.loc[row]
            for k, v in o.items():
                if k not in t.columns:
                    continue
                a, b = float(r[k]), float(v); d = tab.setdefault((src, k), {}); q = d.setdefault(kind, [0, 0, 0, 0, 0]); q[0] += 1
                if np.isnan(a) and not np.isnan(b):
                    q[2] += 1
                elif np.isnan(b) and not np.isnan(a):
                    q[3] += 1
                elif near(a, b):
                    q[1] += 1; continue
                else:
                    q[4] += 1
                x = ex.setdefault(src + " " + k, [])
                if len(x) < 40:
                    x.append([st, night, kind, a, b])
    for e, n in errs.items():
        say("error in " + e.strip().replace("  ", " "), n)
    say("columns are compared same lab_only_missing mine_only_missing differ", 0)
    for (src, k), d in sorted(tab.items()):
        z = np.sum(list(d.values()), 0); say(src + " " + k, [int(x) for x in z])
    box.put("card1.json", {"errors": errs, "table": {" ".join(k): d for k, d in tab.items()}, "examples": ex, "info": [[st, night, kind, row, {k: v for k, v in info.items()}] for row, kind, st, night, o, info, err in res]})
