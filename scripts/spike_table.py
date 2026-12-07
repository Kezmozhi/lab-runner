#!/usr/bin/env python3
"""Daily spike table from the intake's price chunks (research only, not trading advice).
Reads <chunks dir>/chunk_*.parquet (column rows = JSON list of [symbol, date, o, h, l, c, v, n, vw]),
builds per-symbol sessions, and for the newest session writes
<out>/<date>.csv: symbol, date, prev_close, open, high, low, close, volume, high_over_prev, close_over_prev
for every symbol whose high >= 1.5 x previous close (previous close = the symbol's previous session in the chunks).
Symbols restricted to targets.csv (the radar's micro/nano snapshot) when it exists. Never fails the intake.
usage: spike_table.py CHUNK_DIR OUT_DIR [TARGETS_CSV]"""
import glob, json, os, sys
import pandas as pd

def load(chunk_dir):
    recs = []
    for f in sorted(glob.glob(os.path.join(chunk_dir, "chunk_*.parquet"))):
        df = pd.read_parquet(f, columns=["rows"])
        for r in df["rows"]:
            try:
                recs.extend(json.loads(r) if isinstance(r, str) else list(r))
            except (ValueError, TypeError):
                continue
    if not recs:
        return pd.DataFrame(columns=["symbol", "date", "o", "h", "l", "c", "v"])
    D = pd.DataFrame([x[:7] for x in recs if len(x) >= 7], columns=["symbol", "date", "o", "h", "l", "c", "v"])
    D["date"] = D["date"].astype(str).str[:10]
    return D.drop_duplicates(["symbol", "date"], keep="last").sort_values(["symbol", "date"])

def table(D, targets=None, last=None):
    """last = DataFrame symbol,date,c of earlier sessions kept from previous days (used when a chunk holds one session only)"""
    if D.empty:
        return None, pd.DataFrame()
    if targets is not None:
        D = D[D.symbol.isin(targets)]
    D = D.copy()
    if last is not None and len(last):
        L = last[["symbol", "date", "c"]].copy()
        L["o"] = L["h"] = L["l"] = L["c"]; L["v"] = 0
        D = pd.concat([L[["symbol", "date", "o", "h", "l", "c", "v"]], D]).drop_duplicates(["symbol", "date"], keep="last").sort_values(["symbol", "date"])
    D["prev_close"] = D.groupby("symbol")["c"].shift(1)
    day = D["date"].max()
    T = D[(D.date == day) & D.prev_close.notna() & (D.prev_close > 0)].copy()
    T["high_over_prev"] = T.h / T.prev_close - 1
    T["close_over_prev"] = T.c / T.prev_close - 1
    T = T[T.high_over_prev >= 0.5].sort_values("high_over_prev", ascending=False)
    T = T.rename(columns={"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"})
    return day, T[["symbol", "date", "prev_close", "open", "high", "low", "close", "volume", "high_over_prev", "close_over_prev"]]

def main(argv):
    try:
        chunk_dir, out = argv[1], argv[2]
        tg = None
        if len(argv) > 3 and os.path.exists(argv[3]):
            tg = set(pd.read_csv(argv[3])["symbol"].astype(str))
        os.makedirs(out, exist_ok=True)
        sp = os.path.join(out, "last_close.csv")
        last = pd.read_csv(sp) if os.path.exists(sp) else None
        D = load(chunk_dir)
        day, T = table(D, tg, last)
        if day is None:
            print("spike_table: no price rows"); return 0
        K = D[D.symbol.isin(tg)] if tg is not None else D
        K = K.sort_values("date").groupby("symbol").tail(1)[["symbol", "date", "c"]]
        K.to_csv(sp, index=False)
        T.to_csv(os.path.join(out, day + ".csv"), index=False)
        print("spike_table: %s %d spike rows (targets %s)" % (day, len(T), "all" if tg is None else len(tg)))
    except Exception as e:  # never fail the intake
        print("spike_table: skipped: %s" % str(e)[:200])
    return 0

if __name__ == "__main__":
    sys.exit(main(sys.argv))
