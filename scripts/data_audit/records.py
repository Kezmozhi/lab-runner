"""The dated records of the research layer (filings, releases, news, insiders, holders, Form 144, short interest, short volume, fails, halts, threshold list, 8-K, IPO): spans, holes by month and weekday, clocks, doubles, coverage of the lab's stocks by size and by later fate."""
import numpy as np, pandas as pd
from lib import Rep, read, ymi, period, cnt, tab, q

L = "v11r/stage1/"
EXTRA = {"filings": ["cik", "form", "filing_date", "accession", "size"], "releases": ["cik", "accession", "form", "is_exhibit", "sec_time", "file"], "news": ["id", "source", "n_symbols", "symbol", "copy_of_first", "author"], "insider": ["accession", "code", "shares", "price", "form", "cik", "issuer_symbol", "acq_disp"],
         "form144": ["cik", "accession"], "short_interest": ["symbol", "stockSplitFlag", "revisionFlag", "currentShortPositionQuantity", "averageDailyVolumeQuantity", "marketClassCode"], "short_volume": ["date", "symbol", "short_volume", "finra_total_volume", "markets", "short_pct"], "ftd": ["date", "symbol", "fails", "price"],
         "halts": ["symbol", "Mkt", "reason_code", "halt_date", "halt_time", "resume_date", "resume_time"], "threshold": ["symbol", "list", "date"], "holders": ["accession", "cik", "form", "is_xml"], "eightk": ["accession", "cik", "items"], "ipo": ["accession", "cik"]}


def members(box):
    U = read(box.get(L + "universe_daily.parquet"), ["stock_id", "date", "mcap", "value_known", "member", "cik", "symbol"], cat=("stock_id", "member", "symbol"))
    U["date"] = U.date.astype("datetime64[ns]"); U["qtr"] = U.date.dt.year * 10 + U.date.dt.quarter
    last = U.groupby("stock_id", observed=True).date.max(); dead = last < U.date.max() - pd.Timedelta(days=30)
    g = U.groupby(["stock_id", "qtr"], observed=True).agg(mcap=("mcap", "median"), known=("value_known", "mean"), n=("date", "size"), cik=("cik", "max")).reset_index()
    g["grp"] = np.select([g.mcap.isna() | (g.known < 0.5), g.mcap < 60e6, g.mcap < 300e6], ["value not known", "under 60M", "60M to 300M"], "over 300M")
    g["dead"] = g.stock_id.map(dead).astype(bool); g["stock_id"] = g.stock_id.astype(str)
    days = pd.DatetimeIndex(sorted(U.date.unique()))
    box.U = U[["stock_id", "date", "symbol", "cik"]]
    return g, days


def main(box, only=""):
    M, days = members(box); R = Rep(); print("COUNT member quarters", len(M))
    M["per"] = period(pd.to_datetime((M.qtr // 10).astype(str) + "-" + ((M.qtr % 10) * 3 - 1).astype(str) + "-15"))
    known = set(M.stock_id)

    def cover(D, key="public_time"):
        d = D[D.stock_id.notna()][["stock_id", key]].copy(); t = pd.to_datetime(d[key]); d["qtr"] = t.dt.year * 10 + t.dt.quarter; d["stock_id"] = d.stock_id.astype(str)
        has = d.drop_duplicates(["stock_id", "qtr"]).assign(has=1); m = M.merge(has[["stock_id", "qtr", "has"]], on=["stock_id", "qtr"], how="left"); m["has"] = m.has.fillna(0)
        m = m[m.grp.isin(["under 60M", "60M to 300M", "value not known"])]
        a = m.groupby(["per", "grp"]).has.mean(); b = m.groupby(["per", "grp", "dead"]).has.mean(); yq = m[m.grp == "under 60M"].groupby("qtr").has.mean()
        return {"share_of_stocks_with_a_record_in_the_quarter": {f"{x} | {y}": round(float(v), 4) for (x, y), v in a.items()}, "by_later_fate": {f"{x} | {y} | {'gone later' if z else 'alive at the end'}": round(float(v), 4) for (x, y, z), v in b.items()},
                "under_60M_by_quarter": {str(k): round(float(v), 4) for k, v in yq.items()}}

    def generic(D):
        out = {"rows": len(D), "stock_id_null": int(D.stock_id.isna().sum()), "stock_ids": int(D.stock_id.nunique()), "stock_ids_not_in_universe": int(len(set(D.stock_id.dropna().astype(str)) - known))}
        for c in ("event_time", "public_time", "available_at", "ingested_at"):
            if c in D:
                out["span_" + c] = [str(D[c].min()), str(D[c].max())]
        pt = pd.to_datetime(D.public_time); ev = pd.to_datetime(D.event_time).astype("datetime64[ns]"); av = pd.to_datetime(D.available_at).astype("datetime64[ns]"); pt = pt.astype("datetime64[ns]")
        D["ym"] = ymi(pt); D["per"] = period(pt); D["yr"] = pt.dt.year
        out["by_month"] = {str(k): int(v) for k, v in D.groupby("ym").size().items()}; out["ts_quality_by_year"] = tab(D, "yr", "ts_quality")
        out["weekday_of_public_time"] = cnt(pt.dt.dayofweek); out["hour_of_public_time_as_stored"] = cnt(pt.dt.hour); out["public_time_at_midnight_by_period"] = cnt(D.per[(pt.dt.hour == 0) & (pt.dt.minute == 0)])
        out["rows_by_period"] = cnt(D.per)
        lag = (pt - ev).dt.total_seconds() / 3600; out["hours_public_after_event"] = {str(k): q(lag[D.per == k]) for k in sorted(D.per.unique())}; out["event_after_public"] = int((lag < 0).sum())
        la = (av - pt).dt.total_seconds() / 60; out["minutes_available_after_public"] = q(la); out["available_before_public"] = int((la < 0).sum())
        md = pd.Series(pt.dt.normalize().unique()); md = md[md.notna()]; dset = set(md)
        rng = days[(days >= md.min()) & (days <= md.max())]; miss = [d for d in rng if d not in dset]
        out["sessions_without_any_record"] = {"n": len(miss), "by_year": cnt(pd.Series([d.year for d in miss])), "by_weekday": cnt(pd.Series([d.dayofweek for d in miss])), "by_period": cnt(period(pd.Series(miss))) if miss else {}, "first_20": [str(d.date()) for d in miss[:20]]}
        pd_ = D.groupby(pt.dt.normalize()).size(); pd_ = pd_[pd_.index.isin(days)]; med = pd_.rolling(41, center=True, min_periods=10).median(); low = pd_[pd_ < 0.4 * med]
        out["sessions_under_40pct_of_normal"] = {"n": int(len(low)), "by_year": cnt(pd.Series(low.index.year))}
        out["coverage"] = cover(D)
        return out

    names = [n for n in EXTRA if not only or n in only.split(",")]
    for name in names:
        def one():
            f = box.get(L + "records/" + name + ".parquet")
            D = read(f, ["stock_id", "event_time", "public_time", "available_at", "ingested_at", "ts_quality"] + EXTRA[name], cat=("stock_id", "ts_quality", "form", "source", "markets", "Mkt", "reason_code", "list", "symbol", "code"))
            out = generic(D); pt = pd.to_datetime(D.public_time).astype("datetime64[ns]")
            if name == "filings":
                out["accession_doubles"] = int(D.duplicated(["accession", "stock_id"]).sum()); out["accessions_on_two_stocks"] = int((D.groupby("accession").stock_id.nunique() > 1).sum()); out["ciks_on_two_stocks"] = int((D.groupby("cik").stock_id.nunique() > 1).sum()); out["stocks_with_two_ciks"] = int((D.groupby("stock_id", observed=True).cik.nunique() > 1).sum())
                out["forms_by_period"] = {str(k): cnt(g.form.astype(str), 30) for k, g in D.groupby("per")}; fd = pd.to_datetime(D.filing_date, errors="coerce"); dd = (pt.dt.normalize() - fd).dt.days
                out["days_public_after_filing_date"] = cnt(dd.clip(-3, 5)); out["foreign_forms_share_by_period"] = {str(k): float(g.form.astype(str).isin(["6-K", "20-F", "40-F", "F-1", "F-3", "6-K/A", "20-F/A"]).mean()) for k, g in D.groupby("per")}
                out["filings_per_stock_year"] = {str(k): q(g.groupby("stock_id", observed=True).size(), (0.1, 0.5, 0.9)) for k, g in D.groupby("yr")}
                out["minute_of_hour_zero_share_by_quality"] = {str(k): float(((pd.to_datetime(g.public_time).dt.minute == 0) & (pd.to_datetime(g.public_time).dt.second == 0)).mean()) for k, g in D.groupby("ts_quality", observed=True)}
                out["hour_by_quality"] = {str(k): cnt(pd.to_datetime(g.public_time).dt.hour) for k, g in D.groupby("ts_quality", observed=True)}
            if name == "news":
                out["source_by_month"] = tab(D, "ym", "source"); out["copy_of_first"] = tab(D, "yr", "copy_of_first"); out["id_stock_doubles"] = int(D.duplicated(["id", "stock_id"]).sum()); out["n_symbols"] = q(D.n_symbols, (0.5, 0.9, 0.99, 1.0)); out["n_symbols_over_10_by_year"] = cnt(D.yr[D.n_symbols > 10])
                out["stocks_per_month_by_source"] = {str(k): int(v) for k, v in D.groupby("ym").stock_id.nunique().items()}; out["author_top"] = cnt(D.author.astype(str), 8)
            if name == "releases":
                out["form_by_period"] = tab(D, "per", "form"); out["is_exhibit"] = tab(D, "yr", "is_exhibit"); st = pd.to_datetime(D.sec_time).astype("datetime64[ns]"); out["minutes_public_after_sec_time"] = q((pt - st).dt.total_seconds() / 60); out["sec_time_null_by_year"] = cnt(D.yr[st.isna()])
                out["accession_file_doubles"] = int(D.duplicated(["accession", "file", "stock_id"]).sum()); out["file_kinds"] = cnt(D.file.astype(str).str.extract(r"\.([A-Za-z0-9]+)$")[0].str.lower(), 8)
            if name == "short_interest":
                ev = pd.to_datetime(D.event_time); out["settlement_days_by_year"] = {str(k): int(v) for k, v in D.groupby(ev.dt.year).event_time.nunique().items()}; out["days_public_after_settlement"] = {str(k): q(((pt - ev.astype("datetime64[ns]")).dt.total_seconds() / 86400)[D.per == k], (0.0, 0.5, 1.0)) for k in sorted(D.per.unique())}
                n = D.groupby(ev).size(); out["rows_per_settlement_by_year"] = {str(y): q(n[n.index.year == y], (0.0, 0.5, 1.0)) for y in sorted(set(n.index.year))}; out["split_flag"] = tab(D, "yr", "stockSplitFlag"); out["revision_flag"] = tab(D, "yr", "revisionFlag"); out["market_class"] = tab(D, "yr", "marketClassCode")
                out["stock_settlement_doubles"] = int(D.duplicated(["stock_id", "event_time"]).sum()); out["short_over_volume_x100"] = int((D.currentShortPositionQuantity > 100 * D.averageDailyVolumeQuantity.clip(lower=1)).sum()); out["short_zero"] = int((D.currentShortPositionQuantity == 0).sum())
            if name == "short_volume":
                d = pd.to_datetime(D.date); n = D.groupby(d).size(); out["days_by_year"] = cnt(pd.Series(n.index.year)); out["symbols_per_day_by_year"] = {str(y): q(n[n.index.year == y], (0.0, 0.5, 1.0)) for y in sorted(set(n.index.year))}; out["weekend_days"] = int((n.index.dayofweek > 4).sum())
                miss = [x for x in days[(days >= n.index.min()) & (days <= n.index.max())] if x not in set(n.index)]; out["sessions_missing"] = {"n": len(miss), "by_year": cnt(pd.Series([x.year for x in miss])), "by_weekday": cnt(pd.Series([x.dayofweek for x in miss]))}
                out["short_over_total"] = int((D.short_volume > D.finra_total_volume).sum()); out["total_zero"] = int((D.finra_total_volume <= 0).sum()); out["markets"] = tab(D, "yr", "markets"); out["stock_day_doubles"] = int(D.duplicated(["stock_id", "date"]).sum())
                out["steps_symbols_per_day_month"] = {str(k): int(v) for k, v in n.groupby(n.index.year * 100 + n.index.month).median().items()}; out["hours_public_after_day_close"] = q((pt - (d.astype("datetime64[ns]") + pd.Timedelta(hours=16))).dt.total_seconds() / 3600)
            if name == "ftd":
                d = pd.to_datetime(D.date, errors="coerce"); n = D.groupby(d).size(); out["days_by_year"] = cnt(pd.Series(n.index.year)); out["days_public_after_fail_day"] = {str(k): q(((pt - d.astype("datetime64[ns]")).dt.total_seconds() / 86400)[D.per == k], (0.0, 0.5, 1.0)) for k in sorted(D.per.unique())}
                out["fails_not_positive"] = int((~(D.fails > 0)).sum()); out["stock_day_doubles"] = int(D.duplicated(["stock_id", "date"]).sum()); out["half_months_present_by_year"] = {str(y): int(len(set((x.month, x.day > 15) for x in n.index[n.index.year == y]))) for y in sorted(set(n.index.year))}
                miss = [x for x in days[(days >= n.index.min()) & (days <= n.index.max())] if x not in set(n.index)]; out["sessions_missing"] = {"n": len(miss), "by_year": cnt(pd.Series([x.year for x in miss]))}
            if name == "halts":
                out["by_year_market"] = tab(D, "yr", "Mkt"); out["reason_by_period"] = {str(k): cnt(g.reason_code.astype(str), 12) for k, g in D.groupby("per")}; out["no_resume"] = cnt(D.yr[D.resume_time.isna()]); ev = pd.to_datetime(D.event_time).astype("datetime64[ns]")
                out["resume_before_halt"] = int((pd.to_datetime(D.resume_time).astype("datetime64[ns]") < ev).sum()); out["doubles"] = int(D.duplicated(["stock_id", "event_time", "reason_code"]).sum()); out["by_month_luld"] = {str(k): int(v) for k, v in D[D.reason_code.astype(str).isin(["LUDP", "LUDS", "M"])].groupby("ym").size().items()}
                out["hour_of_halt_as_stored"] = cnt(ev.dt.hour); out["halt_days_by_year"] = {str(k): int(v) for k, v in D.groupby("yr").halt_date.nunique().items()}
            if name == "threshold":
                out["by_year_list"] = tab(D, "yr", "list"); d = pd.to_datetime(D.date, errors="coerce"); D["d"] = d; n = D.groupby(["list", "d"], observed=True).size().reset_index(); n["yr"] = n.d.dt.year; out["days_by_year_list"] = tab(n, "yr", "list")
                for lst, g in n.groupby("list", observed=True):
                    s = set(g.d); miss = [x for x in days[(days >= g.d.min()) & (days <= g.d.max())] if x not in s]; out["sessions_missing_" + str(lst)] = {"n": len(miss), "by_year": cnt(pd.Series([x.year for x in miss])), "span": [str(g.d.min()), str(g.d.max())]}
                out["hours_public_after_list_day"] = q((pt - d.astype("datetime64[ns]")).dt.total_seconds() / 3600); out["doubles"] = int(D.duplicated(["stock_id", "date", "list"]).sum())
            if name == "insider":
                out["form"] = tab(D, "yr", "form"); out["code"] = cnt(D.code.astype(str), 12); out["event_after_public_by_year"] = cnt(D.yr[pd.to_datetime(D.event_time).astype("datetime64[ns]") > pt]); out["issuer_symbol_null"] = int(D.issuer_symbol.isna().sum()); out["accessions"] = int(D.accession.nunique())
                out["event_over_1_year_before_public"] = int(((pt - pd.to_datetime(D.event_time).astype("datetime64[ns]")).dt.days > 365).sum()); out["price_over_100000"] = int((D.price > 1e5).sum()); out["shares_not_positive"] = int((~(D.shares > 0)).sum())
            if name == "holders":
                out["form"] = tab(D, "yr", "form"); out["is_xml"] = tab(D, "yr", "is_xml"); out["accessions_on_two_stocks"] = int((D.groupby("accession").stock_id.nunique() > 1).sum())
            if name == "eightk":
                out["items_top"] = cnt(D["items"].astype(str), 15); out["accession_doubles"] = int(D.duplicated(["accession", "stock_id"]).sum())
            return out
        R.sec(name, one); print("COUNT record file done", 1)
    box.keep("records.json" if not only else "records_" + only.replace(",", "_") + ".json", R.d); box.store()
