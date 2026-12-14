"""Tick, order-flow and intraday scan for a candidate list (research only, not trading advice).
Inputs only, from Alpaca SIP with the back-fill key: daily bars to the last session, 1-minute bars (raw)
for the last 10 sessions, trades for the last 3 sessions, and a latest-quote snapshot.
Aggregates only are written; no tick file is kept. Prints counts only."""
import os, sys, json, time, urllib.request, urllib.parse
from datetime import datetime, timedelta, timezone
from concurrent.futures import ThreadPoolExecutor
from zoneinfo import ZoneInfo
import pandas as pd, numpy as np

cands, outdir = sys.argv[1], sys.argv[2]
syms = [s.strip() for s in open(cands) if s.strip()]
H = {"APCA-API-KEY-ID": os.environ["ALPACA_KEY_ID"], "APCA-API-SECRET-KEY": os.environ["ALPACA_SECRET"]}
NY = ZoneInfo("America/New_York")
BAD = set("WZ4CNRUVP7")          # out-of-sequence, average-price, derivative and similar prints: kept out of price signals
os.makedirs(outdir, exist_ok=True)
NOWCAP = datetime.now(timezone.utc) - timedelta(minutes=20)   # SIP data inside the last 15 minutes is refused
def cap(ts):
    t = datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    return min(t, NOWCAP).strftime("%Y-%m-%dT%H:%M:%SZ")

def get(url):
    for k in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=H), timeout=60) as r: return json.load(r)
        except Exception as e:
            if getattr(e, "code", None) in (400, 403, 404, 422): return None
            time.sleep(3 * (k + 1))
    return None

def paged(path, q, key, maxpages=10**6):
    out, tok, pages = {}, None, 0
    while pages < maxpages:
        qq = dict(q);
        if tok: qq["page_token"] = tok
        d = get("https://data.alpaca.markets/v2/stocks/" + path + "?" + urllib.parse.urlencode(qq))
        if not d: break
        v = d.get(key) or {}
        if isinstance(v, list): out.setdefault("_", []).extend(v)
        else:
            for s, arr in v.items(): out.setdefault(s, []).extend(arr)
        tok = d.get("next_page_token"); pages += 1
        if not tok: break
    return out, bool(tok)

# ---- daily bars (to find the sessions and refresh the price picture)
day_rows = []
for i in range(0, len(syms), 100):
    d, _ = paged("bars", {"symbols": ",".join(syms[i:i+100]), "timeframe": "1Day", "start": "2026-11-01",
                          "end": NOWCAP.strftime("%Y-%m-%dT%H:%M:%SZ"), "adjustment": "split", "feed": "sip", "limit": 10000}, "bars")
    for s, bars in d.items():
        for b in bars: day_rows.append((s, b["t"][:10], b["o"], b["h"], b["l"], b["c"], b["v"], b.get("n"), b.get("vw")))
D = pd.DataFrame(day_rows, columns=["symbol", "date", "o", "h", "l", "c", "v", "n", "vw"]).drop_duplicates(["symbol", "date"])
D.to_csv(f"{outdir}/daily.csv", index=False)
sessions = sorted(D.date.unique())
last10, last3 = sessions[-10:], sessions[-3:]
print("daily rows", len(D), "symbols", D.symbol.nunique(), "of", len(syms), "last session", sessions[-1])

def utc(day, hh, mm):
    t = datetime.fromisoformat(day).replace(hour=hh, minute=mm, tzinfo=NY)
    return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

# ---- 1-minute bars, raw, extended hours, last 10 sessions
mrows = []
for i in range(0, len(syms), 50):
    d, _ = paged("bars", {"symbols": ",".join(syms[i:i+50]), "timeframe": "1Min", "start": utc(last10[0], 4, 0),
                          "end": cap(utc(last10[-1], 20, 0)), "adjustment": "raw", "feed": "sip", "limit": 10000}, "bars")
    for s, bars in d.items():
        for b in bars: mrows.append((s, b["t"], b["o"], b["h"], b["l"], b["c"], b["v"], b.get("n"), b.get("vw")))
M = pd.DataFrame(mrows, columns=["symbol", "t", "o", "h", "l", "c", "v", "n", "vw"])
M["t"] = pd.to_datetime(M.t, utc=True).dt.tz_convert(NY)
M["date"] = M.t.dt.strftime("%Y-%m-%d"); M["hm"] = M.t.dt.hour * 60 + M.t.dt.minute
print("minute bars", len(M))
irows = []
for (s, day), g in M.groupby(["symbol", "date"]):
    pre, reg, post = g[g.hm < 570], g[(g.hm >= 570) & (g.hm < 960)], g[g.hm >= 960]
    if reg.empty: continue
    vwap = (reg.vw.fillna(reg.c) * reg.v).sum() / max(reg.v.sum(), 1)
    hi_i = reg.h.idxmax(); lo_i = reg.l.idxmin()
    last60 = reg[reg.hm >= 900]; first30 = reg[reg.hm < 600]
    rng = reg.h.max() - reg.l.min()
    irows.append(dict(symbol=s, date=day, pre_vol=pre.v.sum(), pre_hi=pre.h.max() if len(pre) else np.nan,
        reg_vol=reg.v.sum(), post_vol=post.v.sum(), post_last=post.c.iloc[-1] if len(post) else np.nan,
        open=reg.o.iloc[0], close=reg.c.iloc[-1], hi=reg.h.max(), lo=reg.l.min(), vwap=vwap,
        close_vs_vwap=reg.c.iloc[-1] / vwap - 1 if vwap else np.nan,
        close_loc=(reg.c.iloc[-1] - reg.l.min()) / rng if rng > 0 else 0.5,
        hi_min=int(reg.hm[hi_i]), lo_min=int(reg.hm[lo_i]),
        last60_ret=last60.c.iloc[-1] / last60.o.iloc[0] - 1 if len(last60) else np.nan,
        last60_vol_share=last60.v.sum() / max(reg.v.sum(), 1),
        first30_vol_share=first30.v.sum() / max(reg.v.sum(), 1),
        max_1m_jump=(reg.h / reg.o.shift(1) - 1).max(), active_minutes=int((reg.v > 0).sum())))
pd.DataFrame(irows).to_csv(f"{outdir}/intraday.csv", index=False)

# ---- trades, last 3 sessions, tick-rule order flow (aggregates only)
def flow(s, day):
    d, trunc = paged("trades", {"symbols": s, "start": utc(day, 4, 0), "end": cap(utc(day, 20, 0)), "feed": "sip", "limit": 10000},
                     "trades", maxpages=40)
    t = d.get(s, [])
    if not t: return None
    T = pd.DataFrame([(x["t"], x["p"], x["s"], "".join(x.get("c") or [])) for x in t], columns=["t", "p", "s", "c"])
    T["t"] = pd.to_datetime(T.t, utc=True, format="ISO8601").dt.tz_convert(NY); T = T.sort_values("t")
    T["hm"] = T.t.dt.hour * 60 + T.t.dt.minute
    clean = T[~T.c.apply(lambda c: any(ch in BAD for ch in c))].copy()
    dp = np.sign(clean.p.diff()).replace(0, np.nan).ffill().fillna(0)
    clean["side"] = dp; clean["usd"] = clean.p * clean.s
    reg = clean[(clean.hm >= 570) & (clean.hm < 960)]
    buy = clean.s[clean.side > 0].sum(); sell = clean.s[clean.side < 0].sum()
    blk = clean[(clean.s >= 10000) | (clean.usd >= 50000)]
    iso = clean[clean.c.str.contains("F")]
    lh = reg[reg.hm >= 900]
    big = clean[clean.usd >= 10000]
    return dict(symbol=s, date=day, trades=len(T), shares=int(T.s.sum()), truncated=trunc,
        buy_sh=int(buy), sell_sh=int(sell), imb=(buy - sell) / max(buy + sell, 1),
        reg_imb=(reg.s[reg.side > 0].sum() - reg.s[reg.side < 0].sum()) / max(reg.s.sum(), 1),
        lasthour_imb=(lh.s[lh.side > 0].sum() - lh.s[lh.side < 0].sum()) / max(lh.s.sum(), 1),
        blocks=len(blk), block_buy_sh=int(blk.s[blk.side > 0].sum()), block_sell_sh=int(blk.s[blk.side < 0].sum()),
        iso_buy_sh=int(iso.s[iso.side > 0].sum()), iso_sell_sh=int(iso.s[iso.side < 0].sum()),
        big_buy_usd=float(big.usd[big.side > 0].sum()), big_sell_usd=float(big.usd[big.side < 0].sum()),
        oddlot_share=float((T.s < 100).mean()), avg_trade_usd=float((T.p * T.s).mean()),
        pre_sh=int(T.s[T.hm < 570].sum()), post_sh=int(T.s[T.hm >= 960].sum()),
        bad_prints=int(len(T) - len(clean)))
jobs = [(s, d) for s in syms for d in last3]
with ThreadPoolExecutor(4) as ex: res = [r for r in ex.map(lambda a: flow(*a), jobs) if r]
F = pd.DataFrame(res); F.to_csv(f"{outdir}/flow.csv", index=False)
print("flow rows", len(F), "truncated", int(F.truncated.sum()) if len(F) else 0)

# ---- latest quote snapshot (spread)
snap = []
for i in range(0, len(syms), 100):
    d = get("https://data.alpaca.markets/v2/stocks/snapshots?" + urllib.parse.urlencode({"symbols": ",".join(syms[i:i+100]), "feed": "sip"})) or {}
    for s, v in d.items():
        q = (v or {}).get("latestQuote") or {}
        bp, ap = q.get("bp") or 0, q.get("ap") or 0
        snap.append(dict(symbol=s, bid=bp, ask=ap, spread=(ap - bp) / ((ap + bp) / 2) if bp and ap else np.nan, quote_t=q.get("t")))
pd.DataFrame(snap).to_csv(f"{outdir}/snap.csv", index=False)
print("snapshots", len(snap))
