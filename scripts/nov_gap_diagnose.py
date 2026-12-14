#!/usr/bin/env python3
"""November gaps, part 1 follow-up (open item 3, 14 Dec 2026): why 23 universe stocks were missing from the night file on the night
before their spike. Research only, not trading advice. Reads no scores, ranks or list results: only bars, the price rules and size.
For each row (scripts/nov_gap_rows.csv): Alpaca daily bars (adjusted and raw, SIP) around the night, the lab's version 1.1 price rules
(code/live/price_rules.py of branch live) and the night's membership tests: a trading bar on the night (not a zero-trade row or a bad
print), the split exclusion (a split on the bar or the 5 after it), market value under $300M (snapshot shares x the night's close).
usage: nov_gap_diagnose.py LIVE_CODE_DIR ROWS_CSV OUT_DIR"""
import os, sys, json, time
import numpy as np, pandas as pd, requests
LIVE, ROWS, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, os.path.join(LIVE, "code", "live"))
sys.path.insert(0, os.path.join(LIVE, "code", "lab"))
import price_rules as PR, radar_common as RC
H = {"APCA-API-KEY-ID": os.environ["AK"], "APCA-API-SECRET-KEY": os.environ["AS"]}


def bars(sym, adj):
    out, tok = [], None
    while True:
        p = {"symbols": sym, "timeframe": "1Day", "start": "2026-08-01", "end": "2026-12-01", "feed": "sip", "adjustment": adj, "limit": 10000}
        if tok:
            p["page_token"] = tok
        for i in range(5):
            r = requests.get("https://data.alpaca.markets/v2/stocks/bars", params=p, headers=H, timeout=60)
            if r.status_code == 429:
                time.sleep(5 * (i + 1)); continue
            break
        if r.status_code != 200:
            return pd.DataFrame(), "HTTP %d" % r.status_code
        j = r.json()
        for b in (j.get("bars") or {}).get(sym) or []:
            out.append({"symbol": sym, "date": pd.Timestamp(b["t"]).tz_convert("America/New_York").tz_localize(None).normalize(),
                        "o": b["o"], "h": b["h"], "l": b["l"], "c": b["c"], "v": b["v"], "vw": b.get("vw"), "n": b.get("n")})
        tok = j.get("next_page_token")
        if not tok:
            return pd.DataFrame(out), ""


ev, ch11 = PR.load_evidence(os.path.join(LIVE, "data", "live", "slow_store", "split_evidence.parquet"))
G = pd.read_csv(ROWS)
res = []
for sym in sorted(set(G.symbol)):
    A, ea = bars(sym, "split")
    R, er = bars(sym, "raw")
    if not len(A) or not len(R):
        for _, g in G[G.symbol == sym].iterrows():
            res.append({"symbol": sym, "date": g.date, "prev_date": g.prev_date, "cause": "no Alpaca bars at all (%s %s)" % (ea, er)})
        continue
    cal = PR.calendar(A.date.min(), A.date.max(), RC.is_session)
    B, fixes = PR.clean(A, R, cal, ev=ev, ch11=ch11)
    for _, g in G[G.symbol == sym].iterrows():
        d = pd.Timestamp(g.prev_date)
        row = B[B.date == d]
        rec = {"symbol": sym, "date": g.date, "prev_date": g.prev_date}
        if not len(row):
            prev = B[B.date < d].tail(1)
            rec.update(cause="no bar on the night (no trade that session)", last_bar=str(prev.date.iloc[0].date()) if len(prev) else "")
        else:
            x = row.iloc[0]
            back = B[(B.date <= d)].tail(6)
            r_ = back.fac.shift(1) / back.fac
            split_recent = bool(((np.abs(r_ - 1) > 0.02) & r_.notna()).any())
            fx = fixes[(fixes.date >= d - pd.Timedelta(days=10)) & (fixes.date <= d)] if len(fixes) else fixes
            mcap = (g.shares * x.raw_c) if pd.notna(g.shares) else np.nan
            rec.update(close=round(float(x.raw_c), 4), v=float(x.v), n=float(x.n) if pd.notna(x.n) else None, traded=bool(x.traded),
                       cur=bool(x.cur), split_recent=split_recent, mcap_musd=round(mcap / 1e6, 2) if pd.notna(mcap) else None,
                       fixes=";".join("%s %s" % (str(a.date())[:10], k) for a, k in zip(fx.date, fx.kind)) if len(fx) else "")
            if not x.traded:
                rec["cause"] = "bar removed by the price rules (zero-trade row or bad print)"
            elif split_recent:
                rec["cause"] = "split exclusion (a split on the bar or the 5 before the night)"
            elif pd.notna(mcap) and mcap >= 300e6:
                rec["cause"] = "market value $300M or more that night"
            elif not x.cur:
                rec["cause"] = "old price chain (a series break after this bar)"
            else:
                rec["cause"] = "unexplained by bars, split rule and size: check the night run's log"
        res.append(rec)
O = pd.DataFrame(res).sort_values(["cause", "symbol", "date"])
O.to_csv(os.path.join(OUT, "nov_gap_diagnosis.csv"), index=False)
print(O.to_string())
print(json.dumps(O.cause.value_counts().to_dict(), indent=1))
