#!/usr/bin/env python3
"""November 2026 missed-spike COVERAGE audit (plan claude/plan_november_spikes_2026-12-09.md, part 1). Research only, not trading advice.
Spike = a US stock session in 3-28 Nov 2026 whose high >= 1.30 x the previous session's close (split-adjusted daily bars).
For each spike it records COVERAGE STATE AND CAUSE ONLY: was the stock in the lab's night file of the previous session, and if not, why.
It never reads or writes model scores, ranks, list membership results or hit rates (forward window: amendment-registered read-outs only).
usage: nov_spike_coverage.py NIGHT_DIR OUT_DIR"""
import os, sys, json, time, re, gzip, glob
import requests, pandas as pd
NIGHT, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)
H = {"APCA-API-KEY-ID": os.environ["AK"], "APCA-API-SECRET-KEY": os.environ["AS"]}
UA = {"User-Agent": os.environ.get("SEC_UA") or "Microcap Signal Lab research"}
def get(url, params=None, headers=H, tries=5):
    for i in range(tries):
        r = requests.get(url, params=params, headers=headers, timeout=60)
        if r.status_code == 429 or r.status_code >= 500: time.sleep(3 * (i + 1)); continue
        return r
    return r
# 1. assets (active and inactive, so names delisted during November are kept)
assets = []
for base in ("https://api.alpaca.markets", "https://paper-api.alpaca.markets"):
    ok = True
    for st in ("active", "inactive"):
        r = get(base + "/v2/assets", {"asset_class": "us_equity", "status": st})
        if r.status_code != 200: ok = False; break
        assets += r.json()
    if ok: break
    assets = []
A = pd.DataFrame(assets)[["symbol", "name", "exchange", "status", "tradable"]].drop_duplicates("symbol")
print("assets", len(A), A.exchange.value_counts().to_dict(), flush=True)
# 2. daily bars, split-adjusted, 1 Aug to 28 Nov 2026 (Aug-Oct only to know first trade dates and previous closes)
rows = []; syms = [x for x in A[A.exchange != "OTC"].symbol if re.fullmatch(r"[A-Z]{1,5}(\.[A-Z])?", x)]   # OTC is outside the universe by design
print("symbols for bars", len(syms), flush=True)
for i in range(0, len(syms), 200):
    tok = None; batch = syms[i:i + 200]
    while True:
        p = {"symbols": ",".join(batch), "timeframe": "1Day", "start": "2026-08-01", "end": "2026-11-28",
             "feed": "sip", "adjustment": "split", "limit": 10000}
        if tok: p["page_token"] = tok
        r = get("https://data.alpaca.markets/v2/stocks/bars", p); j = r.json() if r.status_code == 200 else {}
        if r.status_code == 400 and "invalid symbol" in r.text:
            bad = r.text.split("invalid symbol:")[-1].strip().strip('"}').strip(); batch = [x for x in batch if x != bad]; tok = None
            print("dropped invalid symbol", bad, flush=True)
            if batch: continue
            break
        if r.status_code != 200: print("bars error", r.status_code, r.text[:200], flush=True); break
        for s, bars in (j.get("bars") or {}).items():
            rows += [(s, b["t"][:10], b["h"], b["c"], b["v"]) for b in bars]
        tok = j.get("next_page_token")
        if not tok: break
B = pd.DataFrame(rows, columns=["symbol", "date", "h", "c", "v"]).sort_values(["symbol", "date"])
B["prev_close"] = B.groupby("symbol").c.shift(1); B["prev_date"] = B.groupby("symbol").date.shift(1)
first = B.groupby("symbol").date.min()
S = B[(B.date >= "2026-11-03") & (B.date <= "2026-11-28") & (B.prev_close > 0) & (B.h >= 1.30 * B.prev_close)].copy()
print("bars", len(B), "spike sessions", len(S), flush=True)
# 3. size: night file market value when present, else SEC cover-page shares x previous close
tick = {v["ticker"].upper(): v["cik_str"] for v in get("https://www.sec.gov/files/company_tickers.json", headers=UA).json().values()}
shares = {}
for per in ("CY2026Q2I", "CY2026Q3I"):   # later period overwrites earlier
    r = get(f"https://data.sec.gov/api/xbrl/frames/dei/EntityCommonStockSharesOutstanding/shares/{per}.json", headers=UA)
    if r.status_code == 200:
        for d in r.json().get("data", []): shares[d["cik"]] = d["val"]
print("sec shares", len(shares), flush=True)
nights = {os.path.basename(f)[:10]: f for f in glob.glob(os.path.join(NIGHT, "2026-1[01]-*.csv.gz"))}
KEEP = ["symbol", "scored", "hard", "under", "mcap_musd", "share_count_suspect", "split_pending", "membership"]   # no scores, no ranks
NF = {d: pd.read_csv(f, usecols=lambda c: c in KEEP).set_index("symbol") for d, f in nights.items()}
seen = {d: set(nf.index) for d, nf in NF.items()}
NONCOMMON = re.compile(r"\b(warrants?|rights?|units?|etf|fund|trust|notes?|preferred|depositary shares? representing|debentures?|acquisition corp)\b", re.I)
A = A.set_index("symbol")
out = []
for _, s in S.iterrows():
    sym, d, p = s.symbol, s.date, s.prev_date
    a = A.loc[sym] if sym in A.index else None
    rec = {"symbol": sym, "date": d, "prev_date": p, "exchange": a.exchange if a is not None else "", "name": a["name"] if a is not None else ""}
    nf = NF.get(p)
    if nf is None:
        rec.update(state="no night file for previous session", cause="night file missing"); out.append(rec); continue
    if sym in nf.index:
        r = nf.loc[sym]
        if isinstance(r, pd.DataFrame): r = r.iloc[0]
        mv = r.get("mcap_musd")
        rec.update(state="in night file", mcap_musd=mv, scored=bool(r.get("scored")), hard=bool(r.get("hard")), under=bool(r.get("under")),
                   cause=("scored" if r.get("scored") else "in file, not scored" + (" (share count suspect)" if r.get("share_count_suspect") else "")
                          + (" (split pending)" if r.get("split_pending") else "") + (" (hard to trade)" if r.get("hard") else "")))
    else:
        cik = tick.get(sym.replace(".", "-")) or tick.get(sym)
        mv = (shares.get(cik, 0) * s.prev_close / 1e6) if cik and shares.get(cik) else None
        rec["mcap_musd"] = mv
        other = sorted(x for x, ss in seen.items() if sym in ss)
        if a is not None and a.exchange in ("OTC",): cause = "OTC (outside the universe by design)"
        elif a is not None and NONCOMMON.search(str(a["name"])): cause = "not a common share (by design)"
        elif first.get(sym, "9999") >= "2026-08-29" and first.get(sym, "9999") > (pd.Timestamp(d) - pd.Timedelta(days=60)).strftime("%Y-%m-%d"): cause = "new listing (under about 40 sessions of history)"
        elif other: cause = f"in the universe on other days ({other[0]} to {other[-1]}), missing that night"
        elif cik is None: cause = "no SEC ticker match (foreign filer or symbol change?)"
        elif mv is None: cause = "not in the universe; size unknown"
        elif mv >= 300: cause = "over $300M (outside scope)"
        else: cause = "not in the universe (cause unclear: check the intake price-symbol list)"
        rec.update(state="not in night file", cause=cause)
    out.append(rec)
R = pd.DataFrame(out)
def size(v):
    try: v = float(v)
    except (TypeError, ValueError): return "unknown"
    if v != v: return "unknown"   # NaN: no size found
    return "under 60M" if v < 60 else ("60-300M" if v < 300 else "over 300M")
R["size"] = R.mcap_musd.map(size)
R = R[R["size"] != "over 300M"]
R.to_csv(os.path.join(OUT, "nov_spike_coverage.csv"), index=False)
summ = {"spike_sessions_in_scope": int(len(R)), "symbols": int(R.symbol.nunique()),
        "by_state": R.state.value_counts().to_dict(),
        "by_cause": R.groupby(["cause", "size"]).size().unstack(fill_value=0).to_dict("index")}
json.dump(summ, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
print("AUDIT_RESULT " + json.dumps(summ), flush=True)
