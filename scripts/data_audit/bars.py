"""Five-minute bars against the daily file, month by month to December 2025: clock, grid, doubles, coverage by size, volume and close against the daily bar, adjusted or not. For 2026 only rows, stocks and sessions are counted."""
import numpy as np, pandas as pd
from lib import Rep, read, cnt, q

L = "v11r/stage1/"


def main(box, part=""):
    names = set(box.api.list_repo_files("Kemo2026/microcap-research-archive", repo_type="dataset"))
    P = read(box.get(L + "prices_daily.parquet"), ["symbol", "date", "sid", "c", "raw_c", "v", "fac", "traded"], cat=("sid",)); P["date"] = P.date.astype("datetime64[ns]"); P = P[P.date < "2026-01-01"]
    U = read(box.get(L + "universe_daily.parquet"), ["sid", "date", "stock_id", "mcap", "value_known"], cat=("sid",)); U["date"] = U.date.astype("datetime64[ns]"); U = U[U.date < "2026-01-01"]
    P = P.merge(U, on=["sid", "date"], how="left"); del U
    P["grp"] = np.select([P.mcap.isna() | (P.value_known != True), P.mcap < 60e6, P.mcap < 300e6], ["value not known", "under 60M", "60M to 300M"], "over 300M"); P["ym"] = P.date.dt.strftime("%Y-%m"); P["symbol"] = P.symbol.astype(str)
    fs = (P.sid.astype(str) != P.sid.astype(str).shift()) | (P.fac != P.fac.shift()); P["facmove"] = fs & (P.sid.astype(str) == P.sid.astype(str).shift())
    out = {}; months = [f"{y}-{m:02d}" for y in range(2018, 2027) for m in range(1, 13)]
    if part:
        a, b = part.split("_"); months = [x for x in months if a <= x <= b]
    for mo in months:
        p = f"full_real/intraday5m/{mo}.parquet"
        if p not in names:
            out[mo] = "no file"; continue
        try:
            is26 = mo >= "2026"
            B = read(box.get(p), ["symbol", "ts"] if is26 else ["stock_id", "symbol", "ts", "c", "v", "n"]); box.drop(p)
            fp = f"full_real/intraday5m_fill/{mo}.parquet"; nfill = 0; over = 0
            if fp in names and not is26:
                Fb = read(box.get(fp), ["stock_id", "symbol", "ts", "c", "v", "n"]); nfill = len(Fb); over = int(Fb.merge(B[["symbol", "ts"]], on=["symbol", "ts"]).shape[0]); B = pd.concat([B, Fb], ignore_index=True).drop_duplicates(["symbol", "ts"]); box.drop(fp)
            ts = pd.to_datetime(B.ts).astype("datetime64[ns]"); hr = ts.dt.hour; utc = bool((hr >= 20).mean() > 0.02)
            et = ts.dt.tz_localize("UTC").dt.tz_convert("America/New_York").dt.tz_localize(None) if utc else ts
            B["d"] = et.dt.normalize(); mins = et.dt.hour * 60 + et.dt.minute
            o = {"rows": len(B), "symbols": int(B.symbol.nunique()), "sessions": int(B.d.nunique()), "stored_in_utc": utc, "weekend_bars": int((B.d.dt.dayofweek > 4).sum()), "fill_rows": nfill, "fill_rows_also_in_main": over}
            if is26:
                out[mo] = o; continue
            o.update({"stock_id_null": int(B.stock_id.isna().sum()), "symbol_ts_doubles": int(B.duplicated(["symbol", "ts"]).sum()), "volume_not_positive": int((B.v <= 0).sum()), "close_not_positive": int((B.c <= 0).sum()), "trades_not_positive": int((B.n <= 0).sum()), "off_the_5_minute_grid": int(((ts.dt.minute % 5 != 0) | (ts.dt.second != 0)).sum()),
                      "hour_et": cnt(et.dt.hour), "before_0400_or_after_2000_et": int(((mins < 240) | (mins >= 1200)).sum())})
            B["reg"] = (mins >= 570) & (mins < 960); B["pre"] = mins < 570; B["post"] = mins >= 960; B["vr"] = B.v.where(B.reg, 0)
            B = B.sort_values(["symbol", "ts"]); g = B.groupby(["symbol", "d"], sort=False)
            A = g.agg(vall=("v", "sum"), vreg=("vr", "sum"), nb=("v", "size"), pre=("pre", "any"), post=("post", "any"), reg=("reg", "any"), last=("c", "last")).reset_index()
            lr = B[B.reg].groupby(["symbol", "d"], sort=False).c.last().rename("lastreg").reset_index(); A = A.merge(lr, on=["symbol", "d"], how="left")
            D = P[P.ym == mo]; m = D.merge(A, left_on=["symbol", "date"], right_on=["symbol", "d"], how="outer", indicator=True)
            both = m[(m._merge == "both") & (m.traded == True) & (m.v > 0)]
            o["sessions_in_daily"] = int(D.date.nunique()); o["sessions_missing_in_bars"] = int(len(set(D.date.unique()) - set(A.d.unique()))); o["stock_days_bars_only"] = int((m._merge == "right_only").sum()); o["stock_days_both"] = int(len(both))
            tr = m[(m._merge != "right_only") & (m.traded == True) & (m.v > 0)]
            o["traded_stock_days_with_bars_share_by_group"] = {k: [int(len(x)), round(float((x._merge == "both").mean()), 4)] for k, x in tr.groupby("grp")}
            big = tr[(tr.raw_c * tr.v > 1e5)]; o["traded_over_100k_dollars_with_bars_share_by_group"] = {k: [int(len(x)), round(float((x._merge == "both").mean()), 4)] for k, x in big.groupby("grp")}
            sm = both[both.grp.isin(["under 60M", "60M to 300M"])]
            o["small_with_premarket_bars"] = round(float(sm.pre.mean()), 4) if len(sm) else None; o["small_with_evening_bars"] = round(float(sm.post.mean()), 4) if len(sm) else None; o["small_with_regular_bars"] = round(float(sm.reg.mean()), 4) if len(sm) else None; o["bars_per_small_stock_day"] = q(sm.nb, (0.1, 0.5, 0.9))
            x = both[both.lastreg.notna()]
            o["close_last_regular_bar_equals_unadjusted_daily_half_pct"] = round(float(((x.lastreg / x.raw_c - 1).abs() < 0.005).mean()), 4); o["close_equals_adjusted_daily_half_pct"] = round(float(((x.lastreg / x.c - 1).abs() < 0.005).mean()), 4)
            xs = x[(x.fac / 1.0 - 1).abs() > 0.01]; o["where_factor_not_1"] = {"n": int(len(xs)), "equals_unadjusted": round(float(((xs.lastreg / xs.raw_c - 1).abs() < 0.005).mean()), 4) if len(xs) else None, "equals_adjusted": round(float(((xs.lastreg / xs.c - 1).abs() < 0.005).mean()), 4) if len(xs) else None}
            o["close_off_over_5pct_from_both"] = int((((x.lastreg / x.raw_c - 1).abs() > 0.05) & ((x.lastreg / x.c - 1).abs() > 0.05)).sum())
            o["regular_volume_over_daily"] = q(both.vreg / both.v, (0.1, 0.5, 0.9)); o["all_volume_over_daily"] = q(both.vall / both.v, (0.1, 0.5, 0.9)); o["all_volume_over_daily_where_factor_not_1"] = q((both.vall / both.v)[(both.fac - 1).abs() > 0.01], (0.1, 0.5, 0.9))
            o["bars_volume_above_daily_by_10pct_share"] = round(float((both.vall > 1.1 * both.v).mean()), 4); o["bars_volume_under_half_daily_share"] = round(float((both.vall < 0.5 * both.v).mean()), 4)
            out[mo] = o
        except Exception as e:
            import traceback
            out[mo] = "FAULT " + type(e).__name__ + " " + str(e)[:200] + " line " + str(traceback.extract_tb(e.__traceback__)[-1].lineno); print("FAULT month", type(e).__name__, traceback.extract_tb(e.__traceback__)[-1].lineno)
        print("COUNT month done", 1)
    box.keep("bars" + ("_" + part if part else "") + ".json", out); box.store()
