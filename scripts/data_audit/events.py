"""Stage 2 tables (events as read, listing fields and deadlines, split table, supply calendar, report calendar, wire times, financing parties, short-sale restriction), contract clocks, stated share counts, exact filing times and the whole-market raw files: spans, holes, clocks, doubles."""
import numpy as np, pandas as pd, pyarrow.parquet as pq
from lib import Rep, read, ymi, period, cnt, tab, q

S2 = "v11r/stage2/"


def main(box):
    R = Rep()
    names = box.api.list_repo_files("Kemo2026/microcap-research-archive", repo_type="dataset")

    def events():
        E = read(box.get(S2 + "events.parquet"), ["row_id", "stock_id", "type", "family", "reliability", "public_time", "available_at", "ts_quality", "amount", "sources", "route", "known_date", "event_id", "n_signals"], cat=("type", "family", "reliability", "ts_quality", "route", "sources"))
        pt = pd.to_datetime(E.public_time).astype("datetime64[ns]"); E["yr"] = pt.dt.year; E["per"] = period(pt); E["ym"] = ymi(pt)
        out = {"rows": len(E), "events": int(E.event_id.nunique()), "span": [str(pt.min()), str(pt.max())], "family_by_year": tab(E, "yr", "family"), "type_by_period": tab(E, "type", "per"), "ts_quality_by_year": tab(E, "yr", "ts_quality"), "route_by_year": tab(E, "yr", "route"), "reliability": tab(E, "yr", "reliability"),
               "by_month": {str(k): int(v) for k, v in E.groupby("ym").size().items()}, "stock_null": int(E.stock_id.isna().sum()), "hour_as_stored": cnt(pt.dt.hour), "available_before_public": int((pd.to_datetime(E.available_at).astype("datetime64[ns]") < pt).sum()),
               "minutes_available_after_public": q((pd.to_datetime(E.available_at).astype("datetime64[ns]") - pt).dt.total_seconds() / 60), "known_date_before_public_days": q((pt - pd.to_datetime(E.known_date).astype("datetime64[ns]")).dt.days), "amount_known_by_family": cnt(E.family[E.amount.notna()].astype(str)),
               "amount_quantiles": q(E.amount), "amount_negative": int((E.amount < 0).sum()), "row_doubles": int(E.duplicated(["stock_id", "type", "public_time"]).sum())}
        m = E.groupby(["family", "ym"], observed=True).size().unstack(0).fillna(0); med = m.rolling(13, center=True, min_periods=6).median()
        out["months_under_40pct_of_normal_by_family"] = {str(c): [str(i) for i in m.index[(m[c] < 0.4 * med[c]) & (med[c] >= 20)]] for c in m.columns}
        st = E.groupby("stock_id").agg(first=("public_time", "min")); out["stocks"] = int(len(st))
        return out
    R.sec("events", events)

    def listing():
        Lf = read(box.get(S2 + "listing_fields.parquet")); pt = pd.to_datetime(Lf.public_time).astype("datetime64[ns]"); dl = pd.to_datetime(Lf.deadline).astype("datetime64[ns]"); Lf["yr"] = pt.dt.year; Lf["per"] = period(pt)
        d = (dl - pt).dt.days
        return {"rows": len(Lf), "span": [str(pt.min()), str(pt.max())], "rule_by_year": tab(Lf, "yr", "rule"), "deadline_kind": tab(Lf, "yr", "deadline_kind"), "reliability": cnt(Lf.reliability), "deadline_known": tab(Lf.assign(k=dl.notna()), "per", "k"), "days_to_deadline": q(d), "deadline_before_notice": int((d < 0).sum()), "deadline_over_400_days": int((d > 400).sum()),
                "deadline_on_weekend": int((dl.dt.dayofweek > 4).sum()), "stocks": int(Lf.stock_id.nunique()), "event_doubles": int(Lf.duplicated(["stock_id", "public_time", "rule"]).sum()), "days_to_deadline_by_kind": {str(k): q(d[Lf.deadline_kind == k], (0.1, 0.5, 0.9)) for k in Lf.deadline_kind.dropna().unique()}}
    R.sec("listing_fields", listing)

    def supply():
        C = read(box.get(S2 + "supply_calendar.parquet")); st = pd.to_datetime(C.start).astype("datetime64[ns]"); en = pd.to_datetime(C.end).astype("datetime64[ns]"); C["yr"] = st.dt.year
        return {"rows": len(C), "span": [str(st.min()), str(st.max())], "item_by_year": tab(C, "yr", "item"), "estimated": tab(C, "item", "estimated"), "end_before_start": int((en < st).sum()), "end_null_by_item": cnt(C.item[en.isna()]), "amount_known_by_item": cnt(C.item[C.amount.notna()]), "basis": cnt(C.basis, 10), "length_days_by_item": {str(k): q((en - st).dt.days[C.item == k], (0.1, 0.5, 0.9)) for k in C.item.unique()}}
    R.sec("supply_calendar", supply)

    def reports():
        C = read(box.get(S2 + "earnings_calendar.parquet")); pe = pd.to_datetime(C.period_end); C["yr"] = pe.dt.year; fi = pd.to_datetime(C.filed).astype("datetime64[ns]"); dl = pd.to_datetime(C.deadline).astype("datetime64[ns]")
        return {"rows": len(C), "span_period_end": [str(pe.min()), str(pe.max())], "form_by_year": tab(C, "yr", "form"), "filer_status": tab(C, "yr", "filer_status"), "source": tab(C, "yr", "source"), "estimated": tab(C, "yr", "estimated"), "announced_known_by_year": cnt(C.yr[C.announced_date.notna()]), "filed_known_by_year": cnt(C.yr[fi.notna()]),
                "days_filed_after_deadline": q((fi - dl).dt.days), "filed_after_deadline_share": float(((fi - dl).dt.days > 0).mean()), "days_period_end_to_filed": q((fi - pe.astype("datetime64[ns]")).dt.days), "doubles": int(C.duplicated(["stock_id", "period_end", "form"]).sum())}
    R.sec("report_calendar", reports)

    def wires():
        W = read(box.get(S2 + "wire_times.parquet")); pt = pd.to_datetime(W.public_time).astype("datetime64[ns]"); W["yr"] = pt.dt.year; wt = pd.to_datetime(W.wire_time).astype("datetime64[ns]"); st = pd.to_datetime(W.sec_time).astype("datetime64[ns]")
        return {"rows": len(W), "span": [str(pt.min()), str(pt.max())], "by_year": cnt(W.yr), "route": tab(W, "yr", "wire_route"), "ts_quality": tab(W, "yr", "ts_quality"), "minutes_sec_after_wire": q((st - wt).dt.total_seconds() / 60), "wire_after_sec": int((wt > st).sum()), "public_is_wire": int((pt == wt).sum()), "public_is_sec": int((pt == st).sum()), "score": q(W.wire_score)}
    R.sec("wire_times", wires)

    def parties():
        F = read(box.get(S2 + "financing_parties.parquet")); pt = pd.to_datetime(F.public_time); F["yr"] = pt.dt.year
        return {"rows": len(F), "span": [str(pt.min()), str(pt.max())], "by_year": cnt(F.yr), "role": cnt(F.role), "pattern": cnt(F.pattern, 10), "parties": int(F.party_key.nunique()), "events": int(F.event_id.nunique()), "top_party_share": float(F.party_key.value_counts(normalize=True).head(10).sum())}
    R.sec("financing_parties", parties)

    def ssr():
        X = read(box.get(S2 + "ssr.parquet")); d = pd.to_datetime(X.date); X["yr"] = d.dt.year
        return {"rows": len(X), "span": [str(d.min()), str(d.max())], "by_year": cnt(X.yr), "source": tab(X, "yr", "trigger_source"), "drop": q(X.drop_pct), "drop_under_10": int((X.drop_pct.abs() < 9.99).sum()) if X.drop_pct.abs().median() > 1 else int((X.drop_pct.abs() < 0.0999).sum()), "trigger_null": int(X.trigger_time.isna().sum()), "hour_as_stored": cnt(pd.to_datetime(X.trigger_time).dt.hour), "doubles": int(X.duplicated(["stock_id", "date"]).sum())}
    R.sec("short_sale_restriction", ssr)

    def splits2():
        F = read(box.get(S2 + "reverse_splits.parquet")); fs = pd.to_datetime(F.first_seen).astype("datetime64[ns]"); ef = pd.to_datetime(F.effective_date).astype("datetime64[ns]"); es = pd.to_datetime(F.effective_seen).astype("datetime64[ns]"); F["yr"] = fs.dt.year
        return {"rows": len(F), "by_year_first_seen": cnt(F.yr), "effective_known": tab(F.assign(k=ef.notna()), "yr", "k"), "ratio_known": tab(F.assign(k=F.ratio.notna() | F.split_ratio.notna()), "yr", "k"), "vote_known": int(F.vote_date.notna().sum()), "days_first_seen_to_effective": q((ef - fs).dt.days), "effective_before_first_seen": int((ef < fs.dt.normalize()).sum()),
                "days_effective_seen_after_effective": q((es - ef).dt.days), "effective_seen_after_effective": int((es.dt.normalize() > ef).sum()), "announced_ratio_against_done_ratio_differs": int(((F.ratio / F.split_ratio - 1).abs() > 0.02).sum()), "both_ratios": int((F.ratio.notna() & F.split_ratio.notna()).sum()), "doubles": int(F.duplicated(["stock_id", "effective_date"]).sum() - F.effective_date.isna().sum() + 1)}
    R.sec("split_table_from_filings", splits2)

    def clocks():
        out = {}
        for v in ("extract_clean_v1_rules_v1", "extract_clean_v1_rules_v2"):
            p = f"contract_clocks/pilot_v1/{v}/ledger.parquet"
            if p in names:
                D = read(box.get(p)); t = pd.to_datetime(D.accepted_et, errors="coerce"); D["yr"] = t.dt.year
                out[v] = {"rows": len(D), "span": [str(t.min()), str(t.max())], "by_year": cnt(D.yr), "kind": cnt(D.kind, 15), "time_quality": cnt(D.time_quality), "form": cnt(D.form, 10), "ciks": int(D.cik.nunique()), "accessions": int(D.accession.nunique())}
        fl = sorted(x for x in names if x.startswith("contract_clocks/")); out["files"] = len(fl); out["folders"] = cnt(pd.Series(["/".join(x.split("/")[:3]) for x in fl]))
        return out
    R.sec("contract_clocks", clocks)

    def counts():
        out = {}
        for folder in ("full_real/stated_counts/", "full_real/prospectus_counts/"):
            fl = sorted(x for x in names if x.startswith(folder) and x.endswith(".parquet")); D = pd.concat([read(box.get(x)) for x in fl], ignore_index=True)
            t = pd.to_datetime(D["accepted"] if "accepted" in D else D["available_at"], errors="coerce", utc=True).dt.tz_localize(None); D["yr"] = t.dt.year
            out[folder] = {"files": len(fl), "rows": len(D), "span": [str(t.min()), str(t.max())], "by_year": cnt(D.yr), "status": tab(D, "yr", "status"), "form": cnt(D.form, 12), "ciks": int(D.cik.nunique()), "accession_doubles": int(D.duplicated(["accession"]).sum())}
            if "count" in D:
                out[folder]["count"] = q(D["count"]); out[folder]["count_under_100k"] = int((D["count"] < 1e5).sum()); out[folder]["count_over_10bn"] = int((D["count"] > 1e10).sum())
        fq = read(box.get("v11r/stage1/fin_quarterly.parquet"), ["cik", "end", "shares", "public_float", "cash", "revenue", "usable_from"]); e = pd.to_datetime(fq.end); fq["yr"] = e.dt.year; uf = pd.to_datetime(fq.usable_from)
        out["fin_quarterly"] = {"rows": len(fq), "by_year": cnt(fq.yr[(fq.yr > 2015) & (fq.yr < 2028)]), "end_outside_2009_2027": int(((fq.yr < 2009) | (fq.yr > 2027)).sum()), "shares_known_by_year": cnt(fq.yr[fq.shares.notna() & (fq.yr > 2015) & (fq.yr < 2028)]), "cash_known_by_year": cnt(fq.yr[fq.cash.notna() & (fq.yr > 2015) & (fq.yr < 2028)]),
                                "days_usable_after_end": q((uf - e).dt.days), "usable_before_end": int((uf < e).sum()), "ciks": int(fq.cik.nunique()), "cik_end_doubles": int(fq.duplicated(["cik", "end"]).sum())}
        ff = read(box.get("v11r/stage1/fin_facts.parquet"), ["cik", "unit", "end", "filed", "field", "form", "usable_from"], cat=("unit", "field", "form")); ff["yr"] = pd.to_datetime(ff.filed).dt.year
        out["fin_facts"] = {"rows": len(ff), "unit": cnt(ff.unit.astype(str), 12), "field": cnt(ff.field.astype(str), 25), "form": cnt(ff.form.astype(str), 12), "filed_by_year": cnt(ff.yr), "non_usd_money_rows": int((~ff.unit.astype(str).isin(["USD", "shares", "USD/shares", "pure"])).sum()), "ciks_with_non_usd": int(ff.cik[~ff.unit.astype(str).isin(["USD", "shares", "USD/shares", "pure"])].nunique()), "ciks": int(ff.cik.nunique()),
                            "end_after_filed": int((pd.to_datetime(ff.end) > pd.to_datetime(ff.filed)).sum()), "usable_before_filed": int((pd.to_datetime(ff.usable_from) < pd.to_datetime(ff.filed)).sum())}
        return out
    R.sec("share_counts_and_accounts", counts)

    def times():
        out = {}
        m = "full_real/sec_time/true_times_all.parquet"
        if m in names:
            T = read(box.get(m)); t = pd.to_datetime(T.true_et); out["true_times_all"] = {"rows": len(T), "span": [str(t.min()), str(t.max())], "by_year": cnt(t.dt.year), "hour": cnt(t.dt.hour), "accession_doubles": int(T.duplicated("accession").sum()), "raw_sample_format_lengths": cnt(T.accept_raw.astype(str).str.len())}
        fl = sorted(x for x in names if x.startswith("full_real/sec_time28/times_")); D = pd.concat([read(box.get(x)) for x in fl], ignore_index=True)
        raw = D.accept_raw.astype(str); t = pd.to_datetime(raw, errors="coerce", utc=True); out["sec_time28"] = {"files": len(fl), "rows": len(D), "note": cnt(D.note, 8), "raw_lengths": cnt(raw.str.len()), "parsed": int(t.notna().sum()), "by_year": cnt(t.dt.year), "hour_utc_or_as_written": cnt(t.dt.hour), "accession_doubles": int(D.duplicated("accessionNumber").sum()), "raw_ends_with_Z_or_offset": int(raw.str.contains(r"(Z|[+-]\d\d:?\d\d)$").sum())}
        F = read(box.get("v11r/stage1/records/filings.parquet"), ["accession", "public_time", "ts_quality", "filing_date"]); F["acc"] = F.accession.astype(str).str.replace("-", "")
        if "true_times_all" in out:
            T["acc"] = T.accession.astype(str).str.replace("-", ""); m_ = F.merge(T[["acc", "true_et"]], on="acc"); dd = (pd.to_datetime(m_.public_time).astype("datetime64[ns]") - pd.to_datetime(m_.true_et).astype("datetime64[ns]")).dt.total_seconds() / 60
            out["filings_public_time_against_true_time"] = {"matched": len(m_), "minutes": q(dd), "equal": int((dd.abs() < 1).sum()), "plus_4_or_5_hours": int(((dd.abs() > 235) & (dd.abs() < 305)).sum()), "public_earlier_than_true_by_over_1_min": int((dd < -1).sum()), "by_quality": {str(k): q(dd[m_.ts_quality == k], (0.01, 0.5, 0.99)) for k in m_.ts_quality.unique()}}
        D["acc"] = D.accessionNumber.astype(str).str.replace("-", ""); D["t"] = t.dt.tz_localize(None); m_ = F.merge(D[["acc", "t"]].dropna(), on="acc"); dd = (pd.to_datetime(m_.public_time).astype("datetime64[ns]") - m_.t.astype("datetime64[ns]")).dt.total_seconds() / 60
        out["filings_public_time_against_sec_time28"] = {"matched": len(m_), "minutes": q(dd), "equal": int((dd.abs() < 1).sum()), "minus_4_or_5_hours": int(((dd < -235) & (dd > -305)).sum()), "plus_4_or_5_hours": int(((dd > 235) & (dd < 305)).sum()), "by_quality": {str(k): q(dd[m_.ts_quality == k], (0.01, 0.5, 0.99)) for k in m_.ts_quality.unique()}, "quality_of_matched": cnt(m_.ts_quality)}
        F["yr"] = pd.to_datetime(F.public_time).dt.year; out["filings_quality_by_year"] = tab(F, "yr", "ts_quality")
        return out
    R.sec("exact_filing_times", times)

    def whole_market():
        out = {}
        for folder, pat in (("full_real/finra_si_all/", "si_"), ("full_real/finra_all/", "shvol_"), ("full_real/ftd/", "cnsfails_"), ("full_real/finra_daily_list/", "list_"), ("full_real/intraday5m/", ""), ("full_real/intraday5m_fill/", ""), ("full_real/intraday5m_topup/", ""), ("full_real/micro_hist/", "micro_"), ("full_real/prices_topup/", ""), ("press_stream/stocktitan/", "")):
            fl = sorted(x.split("/")[-1].replace(".parquet", "") for x in names if x.startswith(folder) and x.endswith(".parquet") and x.count("/") == folder.count("/"))
            out[folder] = {"files": len(fl), "first": fl[0] if fl else None, "last": fl[-1] if fl else None, "by_year": cnt(pd.Series([("".join(ch for ch in f if ch.isdigit()))[:4] for f in fl]))}
            if folder == "full_real/finra_si_all/":
                have = set(fl); exp = [f"si_{y}{m:02d}{h}" for y in range(2018, 2027) for m in range(1, 13) for h in "ab" if f"{y}{m:02d}" <= fl[-1][3:9]]; out[folder]["missing_half_months"] = [x for x in exp if x not in have]
            if folder in ("full_real/finra_all/", "full_real/intraday5m/", "full_real/finra_daily_list/"):
                ms = sorted({("".join(ch for ch in f if ch.isdigit()))[:6] for f in fl}); allm = [f"{y}{m:02d}" for y in range(2018, 2027) for m in range(1, 13)]; out[folder]["missing_months"] = [x for x in allm if ms and ms[0] <= x <= ms[-1] and x not in ms]
        return out
    R.sec("whole_market_files", whole_market)
    box.keep("events.json", R.d); box.store()
