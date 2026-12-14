"""3-month price/volume profile per stock (research only, not trading advice).
Inputs only: daily bars 15 Sep - 11 Dec 2026 from Alpaca (split-adjusted). Writes one CSV row per stock. Prints counts only."""
import os, sys, gzip, csv, json, time, math, urllib.request, urllib.parse
import pandas as pd, numpy as np
night, out = sys.argv[1], sys.argv[2]
syms = pd.read_csv(night)["symbol"].dropna().astype(str).unique().tolist()
H = {"APCA-API-KEY-ID": os.environ["ALPACA_KEY_ID"], "APCA-API-SECRET-KEY": os.environ["ALPACA_SECRET"]}
def get(url):
    for k in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=H), timeout=60) as r: return json.load(r)
        except Exception as e:
            code = getattr(e, "code", None)
            if code in (400, 404, 422): return None
            time.sleep(3 * (k + 1))
    return None
rows = []
for i in range(0, len(syms), 100):
    chunk = syms[i:i+100]; tok = None
    while True:
        q = {"symbols": ",".join(chunk), "timeframe": "1Day", "start": "2026-09-01", "end": "2026-12-12", "adjustment": "split", "feed": "sip", "limit": 10000}
        if tok: q["page_token"] = tok
        d = get("https://data.alpaca.markets/v2/stocks/bars?" + urllib.parse.urlencode(q))
        if not d: break
        for s, bars in (d.get("bars") or {}).items():
            for b in bars: rows.append((s, b["t"][:10], b["o"], b["h"], b["l"], b["c"], b["v"]))
        tok = d.get("next_page_token")
        if not tok: break
    time.sleep(0.4)
B = pd.DataFrame(rows, columns=["symbol", "date", "o", "h", "l", "c", "v"]).drop_duplicates(["symbol", "date"]).sort_values(["symbol", "date"])
print("bars", len(B), "symbols", B.symbol.nunique(), "of", len(syms))
def prof(g):
    g = g.reset_index(drop=True); pc = g.c.shift(1)
    w = g[g.date >= "2026-09-15"].reset_index(drop=True); pw = pc[g.date >= "2026-09-15"].reset_index(drop=True)
    if len(w) < 20: return None
    c, h, l, v, o = w.c, w.h, w.l, w.v, w.o
    tr = pd.concat([h - l, (h - pw).abs(), (l - pw).abs()], axis=1).max(axis=1)
    up = c > pw; dn = c < pw
    spike = (h >= 1.5 * pw)
    sd = w.date[spike]
    run5 = max([(h.iloc[j:j+5].max() / pw.iloc[j]) for j in range(1, len(w) - 1) if pw.iloc[j] > 0] or [np.nan])
    last20 = w.tail(20); pl20 = pw.tail(20)
    upv = last20.v[last20.c > pl20].sum(); dnv = last20.v[last20.c < pl20].sum()
    lows = l.tail(20).values; x = np.arange(len(lows))
    slope = np.polyfit(x, np.log(np.maximum(lows, 1e-6)), 1)[0] if len(lows) >= 10 else np.nan
    v10 = v.tail(10).mean(); v60 = v.mean()
    pp = 0
    for j in range(len(w) - 10, len(w)):
        if j < 11: continue
        prior = w.iloc[j-10:j]; ppc = pw.iloc[j-10:j]
        maxdn = prior.v[prior.c < ppc].max() if (prior.c < ppc).any() else 0
        if c.iloc[j] > pw.iloc[j] and v.iloc[j] > maxdn: pp += 1
    sma20 = c.tail(20).mean(); sma50 = c.tail(50).mean()
    return dict(n_days=len(w), last_date=w.date.iloc[-1], close=c.iloc[-1],
        ret_3m=c.iloc[-1] / c.iloc[0] - 1, ret_1m=c.iloc[-1] / c.iloc[max(0, len(c)-21)] - 1, ret_10d=c.iloc[-1] / c.iloc[max(0, len(c)-10)] - 1,
        hi_3m=h.max(), lo_3m=l.min(), pos_range=(c.iloc[-1] - l.min()) / max(h.max() - l.min(), 1e-9), dd_from_hi=c.iloc[-1] / h.max() - 1,
        spikes_3m=int(spike.sum()), last_spike=(sd.iloc[-1] if len(sd) else ""), best_run5=run5,
        gapups_3m=int((o >= 1.10 * pw).sum()), dollar_vol_3m=float((c * v).mean()),
        vol_trend=v10 / v60 if v60 else np.nan, dryup=(v.rolling(5).mean().tail(20).min() / v60) if v60 else np.nan,
        updown_vol20=(upv / dnv) if dnv else np.nan, atr_contraction=tr.tail(10).mean() / tr.mean() if tr.mean() else np.nan,
        low_slope20=slope, above_sma20=c.iloc[-1] / sma20 - 1, above_sma50=c.iloc[-1] / sma50 - 1,
        pocket_pivots10=pp, relvol_last=v.iloc[-1] / v.tail(21).head(20).mean() if v.tail(21).head(20).mean() else np.nan,
        ret_last=c.iloc[-1] / pw.iloc[-1] - 1)
R = []
for s, g in B.groupby("symbol"):
    p = prof(g)
    if p: p["symbol"] = s; R.append(p)
pd.DataFrame(R).to_csv(out, index=False)
print("profiles", len(R))
