"""An independent route for 'the right company, the right filings, the right share count': random stock-dates of the lab's small stocks against SEC EDGAR (company record and reported share counts), at most two requests a second with the runner's stored contact."""
import json, os, re, time, numpy as np, pandas as pd, requests
from lib import Rep, read, period, cnt, tab, q

L = "v11r/stage1/"
H = {"User-Agent": os.environ.get("SEC_USER_AGENT", ""), "Accept-Encoding": "gzip, deflate"}
LAST = [0.0]


def get(url):
    for k in range(3):
        w = 0.55 - (time.time() - LAST[0])
        if w > 0:
            time.sleep(w)
        LAST[0] = time.time()
        try:
            r = requests.get(url, headers=H, timeout=40)
            if r.status_code == 200:
                return r.json()
            if r.status_code == 404:
                return None
            time.sleep(5 + 10 * k)
        except Exception:
            time.sleep(5)
    return "error"


def words(s):
    return [w for w in re.sub(r"[^a-z0-9 ]", " ", str(s).lower()).split() if w not in ("inc", "corp", "ltd", "the", "co", "holdings", "group", "plc", "limited", "corporation", "company", "sa", "nv", "ag", "llc", "lp", "trust", "international", "technologies", "common", "stock", "class", "a", "ordinary", "shares", "american", "depositary", "new", "of")]


def main(box, n="170"):
    n = int(n); R = Rep()
    U = read(box.get(L + "universe_daily.parquet"), ["stock_id", "symbol", "date", "cik", "close", "shares", "shares_src", "shares_age", "mcap", "value_known", "sec_type", "split_ratio"], cat=("stock_id", "symbol", "shares_src", "sec_type"))
    U["date"] = U.date.astype("datetime64[ns]"); U["per"] = period(U.date)
    pool = U[(U.date >= "2018-06-01") & (U.date < "2026-01-01") & (U.cik > 0) & (U.value_known == True) & (U.mcap < 300e6)]
    rng = np.random.default_rng(20261229); pick = []
    for per, k in (("1 older to May 2022", 0.2), ("2 exam Jun 2022 to Sep 2023", 0.35), ("3 Oct 2023 to Jun 2025", 0.3), ("4 Jul to Dec 2025", 0.15)):
        g = pool[pool.per == per]; pick.append(g.iloc[rng.choice(len(g), int(round(n * k)), replace=False)])
    S = pd.concat(pick).reset_index(drop=True); S["stock_id"] = S.stock_id.astype(str); S["symbol"] = S.symbol.astype(str); S["cik"] = S.cik.astype("int64")
    print("COUNT sampled stock dates", len(S))
    names = read(box.get(L + "issue_names.parquet")); nm = dict(zip(names.symbol.astype(str), names.name.astype(str)))
    F = read(box.get(L + "records/filings.parquet"), ["stock_id", "cik", "accession", "form", "public_time", "filing_date", "ts_quality"]); F = F[F.cik.isin(set(S.cik))]; F["acc"] = F.accession.astype(str).str.replace("-", "")
    spl = U[(U.split_ratio.notna()) & (U.split_ratio != 1) & U.stock_id.astype(str).isin(set(S.stock_id))][["stock_id", "date", "split_ratio"]]; spl["stock_id"] = spl.stock_id.astype(str)
    rows, tz, miss_rows = [], [], []
    for i, s in S.iterrows():
        o = {"stock_id": s.stock_id, "symbol": s.symbol, "cik": int(s.cik), "date": str(s.date.date()), "per": s.per, "grp": "under 60M" if s.mcap < 60e6 else "60M to 300M", "lab_shares": float(s.shares), "lab_src": str(s.shares_src), "lab_age": float(s.shares_age) if pd.notna(s.shares_age) else None, "sec_type": str(s.sec_type)}
        sub = get(f"https://data.sec.gov/submissions/CIK{int(s.cik):010d}.json")
        if sub is None or sub == "error":
            o["company"] = "not found at the SEC" if sub is None else "request failed"; rows.append(o); continue
        tick = [str(t).upper() for t in sub.get("tickers", [])]; former = [f.get("name", "") for f in sub.get("formerNames", [])]
        o["ticker_is_a_current_ticker"] = s.symbol.upper().replace(".", "-") in [t.replace(".", "-") for t in tick]; lab_name = nm.get(s.symbol, "")
        w0 = set(words(lab_name)); alln = [sub.get("name", "")] + former; o["name_agrees"] = bool(w0) and any(len(w0 & set(words(x))) >= 1 and (words(lab_name)[:1] == words(x)[:1] or len(w0 & set(words(x))) >= 2) for x in alln)
        o["lab_name_known"] = bool(w0); o["former_names"] = len(former); o["sic"] = sub.get("sic"); o["state_inc"] = sub.get("stateOfIncorporation"); o["entity"] = sub.get("entityType"); o["n_tickers_now"] = len(tick)
        rec = sub.get("filings", {}).get("recent", {}); E = pd.DataFrame({k: rec.get(k, []) for k in ("accessionNumber", "filingDate", "acceptanceDateTime", "form")})
        o["more_pages"] = len(sub.get("filings", {}).get("files", []))
        if len(E):
            E["fd"] = pd.to_datetime(E.filingDate); E["acc"] = E.accessionNumber.str.replace("-", ""); E["t"] = pd.to_datetime(E.acceptanceDateTime, utc=True, errors="coerce").dt.tz_localize(None)
            o["filed_within_200_days_of_date"] = bool(((E.fd - s.date).dt.days.abs() <= 200).any()) if E.fd.min() <= s.date else None
            o["foreign_forms_share"] = float(E.form.isin(["6-K", "20-F", "40-F", "6-K/A", "20-F/A", "F-1", "F-3"]).mean())
            mine = F[F.cik == s.cik]; lo = max(E.fd.min(), pd.Timestamp("2018-01-01")); hi = pd.Timestamp("2025-12-31")
            if len(mine):
                mt = pd.to_datetime(mine.public_time); lo = max(lo, mt.min().normalize()); hi = min(hi, mt.max().normalize())
            Ew = E[(E.fd >= lo) & (E.fd <= hi)]; mw = mine[(pd.to_datetime(mine.public_time) >= lo) & (pd.to_datetime(mine.public_time) <= hi + pd.Timedelta(days=1))]
            o["sec_filings_in_window"] = len(Ew); o["missing_in_lab"] = int((~Ew.acc.isin(set(mine.acc))).sum()); o["lab_filings_in_window"] = int(mw.acc.nunique()); o["lab_not_at_sec_recent"] = int((~pd.Series(mw.acc.unique()).isin(set(E.acc))).sum()) if o["more_pages"] == 0 else None
            for f_, y_ in zip(Ew.form[~Ew.acc.isin(set(mine.acc))], Ew.fd[~Ew.acc.isin(set(mine.acc))].dt.year):
                miss_rows.append((f_, y_, s.per))
            j = mine.drop_duplicates("acc").merge(E[["acc", "t", "fd", "form"]], on="acc", suffixes=("", "_sec"))
            if len(j):
                d = (pd.to_datetime(j.public_time).astype("datetime64[ns]") - j.t.astype("datetime64[ns]")).dt.total_seconds() / 60
                for a_, b_, c_, e_, f2, g2 in zip(d, j.ts_quality.astype(str), pd.to_datetime(j.public_time).dt.year, j.t.dt.hour + j.t.dt.minute / 60, (j.fd - j.t.dt.normalize()).dt.days, (pd.to_datetime(j.public_time).dt.normalize() - j.fd).dt.days):
                    tz.append((a_, b_, c_, e_, f2, g2))
                o["forms_differ"] = int((j.form.astype(str) != j.form_sec.astype(str)).sum())
        cf = get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{int(s.cik):010d}.json")
        if isinstance(cf, dict):
            best = None
            for tax, con in (("dei", "EntityCommonStockSharesOutstanding"), ("us-gaap", "CommonStockSharesOutstanding")):
                for u_, arr in cf.get("facts", {}).get(tax, {}).get(con, {}).get("units", {}).items():
                    for a in arr:
                        try:
                            fd, en = pd.Timestamp(a["filed"]), pd.Timestamp(a["end"])
                        except Exception:
                            continue
                        if fd <= s.date and a.get("val") and (best is None or (en, fd) > (best[0], best[1])):
                            best = (en, fd, float(a["val"]), tax)
            if best:
                sp = spl[(spl.stock_id == s.stock_id) & (spl.date > best[0]) & (spl.date <= s.date)]; o["sec_shares"] = best[2]; o["sec_count_date"] = str(best[0].date()); o["sec_filed_days_before"] = int((s.date - best[1]).days); o["splits_between"] = len(sp); o["split_product"] = float(np.prod(sp.split_ratio)) if len(sp) else 1.0
                o["ratio_lab_over_sec"] = float(s.shares / best[2]) if best[2] else None
            else:
                o["sec_shares"] = None
        else:
            o["sec_shares"] = "no facts file"
        rows.append(o)
    T = pd.DataFrame(rows); box.keep("edgar_rows.json", rows)

    def company():
        ok = T[T.get("company").isna()] if "company" in T else T
        out = {"sampled": len(T), "by_period": cnt(T.per), "by_group": cnt(T.grp), "not_found_or_failed": cnt(T["company"]) if "company" in T else {}, "ticker_is_a_current_ticker": cnt(ok.ticker_is_a_current_ticker), "name_agrees": cnt(ok.name_agrees), "lab_name_known": cnt(ok.lab_name_known),
               "neither_ticker_nor_name": int((~ok.ticker_is_a_current_ticker.astype(bool) & ~ok.name_agrees.astype(bool)).sum()), "neither_but_name_known": int((~ok.ticker_is_a_current_ticker.astype(bool) & ~ok.name_agrees.astype(bool) & ok.lab_name_known.astype(bool)).sum()),
               "neither_by_period": cnt(ok.per[~ok.ticker_is_a_current_ticker.astype(bool) & ~ok.name_agrees.astype(bool)]), "filed_within_200_days_of_date": cnt(ok.filed_within_200_days_of_date), "foreign_filers_over_half": int((ok.foreign_forms_share > 0.5).sum()), "state_inc_top": cnt(ok.state_inc, 8), "sec_type": cnt(ok.sec_type)}
        return out
    R.sec("company", company)

    def filings():
        ok = T[T.sec_filings_in_window.notna()]; M = pd.DataFrame(miss_rows, columns=["form", "yr", "per"])
        return {"companies": len(ok), "sec_filings_in_window": int(ok.sec_filings_in_window.sum()), "missing_in_lab": int(ok.missing_in_lab.sum()), "companies_with_missing": int((ok.missing_in_lab > 0).sum()), "missing_by_form": cnt(M.form, 25), "missing_by_year": cnt(M.yr), "lab_filings_in_window": int(ok.lab_filings_in_window.sum()),
                "lab_not_at_sec_recent": int(ok.lab_not_at_sec_recent.dropna().sum()), "forms_differ": int(ok.forms_differ.dropna().sum()) if "forms_differ" in ok else None, "share_missing_by_company": q(ok.missing_in_lab / ok.sec_filings_in_window.clip(lower=1), (0.5, 0.9, 0.99, 1.0))}
    R.sec("filings", filings)

    def clock():
        Z = pd.DataFrame(tz, columns=["d", "quality", "yr", "sec_hour", "filing_date_minus_sec_day", "lab_day_minus_filing_date"])
        b = pd.cut(Z.d, [-1e9, -301, -299, -241, -239, -1, 1, 239, 241, 299, 301, 1e9], labels=["under -301", "-300", "-299 to -241", "-240", "-239 to -1", "equal within 1 min", "1 to 239", "+240", "241 to 299", "+300", "over 301"])
        Z["b"] = b.astype(str); Z["sh"] = Z.sec_hour.round().astype(int)
        return {"matched_filings": len(Z), "lab_minus_sec_minutes": cnt(Z.b), "by_quality": tab(Z, "quality", "b"), "by_year": tab(Z, "yr", "b"), "sec_hour_as_written": cnt(Z.sh), "filing_date_minus_sec_day_by_sec_hour": tab(Z, "sh", "filing_date_minus_sec_day"), "lab_day_minus_filing_date": cnt(Z.lab_day_minus_filing_date.clip(-3, 4)),
                "lab_day_minus_filing_date_by_quality": tab(Z.assign(k=Z.lab_day_minus_filing_date.clip(-3, 4)), "quality", "k")}
    R.sec("clock", clock)

    def shares():
        ok = T[pd.to_numeric(T.sec_shares, errors="coerce").notna()].copy(); ok["r"] = pd.to_numeric(ok.ratio_lab_over_sec); ok["ra"] = ok.r * ok.split_product; ok["rb"] = ok.r / ok.split_product
        ok["best"] = np.where((np.log(ok.ra).abs() < np.log(ok.r).abs()) & (ok.splits_between > 0), ok.ra, np.where((np.log(ok.rb).abs() < np.log(ok.r).abs()) & (ok.splits_between > 0), ok.rb, ok.r))
        ok["k"] = pd.cut(np.log(ok.best).abs(), [-1, np.log(1.02), np.log(1.1), np.log(1.25), np.log(2), 99], labels=["within 2%", "2 to 10%", "10 to 25%", "25% to 2x", "over 2x"]).astype(str)
        ok["kraw"] = pd.cut(np.log(ok.r).abs(), [-1, np.log(1.02), np.log(1.1), np.log(1.25), np.log(2), 99], labels=["within 2%", "2 to 10%", "10 to 25%", "25% to 2x", "over 2x"]).astype(str)
        return {"with_sec_count": len(ok), "no_sec_count": int(len(T) - len(ok)), "no_sec_count_by_period": cnt(T.per[~T.index.isin(ok.index)]), "agreement_after_splits": cnt(ok.k), "agreement_raw": cnt(ok.kraw), "by_period": tab(ok, "per", "k"), "by_group": tab(ok, "grp", "k"), "by_lab_source": tab(ok, "lab_src", "k"), "splits_between": cnt(ok.splits_between),
                "over_2x_with_split_between": int(((ok.k == "over 2x") & (ok.splits_between > 0)).sum()), "raw_over_2x_with_split_between": int(((ok.kraw == "over 2x") & (ok.splits_between > 0)).sum()), "lab_higher_over_25pct": int((ok.best > 1.25).sum()), "lab_lower_over_25pct": int((ok.best < 0.8).sum()), "sec_filed_days_before": q(ok.sec_filed_days_before, (0.5, 0.9)), "lab_age": q(ok.lab_age, (0.5, 0.9))}
    R.sec("share_counts", shares)
    box.keep("edgar.json", R.d); box.store()
