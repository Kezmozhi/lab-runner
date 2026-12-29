"""Daily prices, the universe, share counts and splits of the research layer: spans, holes, doubles, impossible values, joins of providers, splits against the unadjusted price. Values of 2026 are not studied, only counted."""
import numpy as np, pandas as pd
from lib import Rep, read, ymi, period, cnt, tab, q

L = "v11r/stage1/"


def main(box):
    R = Rep()
    P = read(box.get(L + "prices_daily.parquet"), ["symbol", "date", "sid", "source", "o", "h", "l", "c", "v", "n", "fac", "raw_c", "dv", "traded"], cat=("symbol", "sid", "source"))
    P["date"] = P["date"].astype("datetime64[ns]")
    P = P.sort_values(["sid", "date"], kind="stable").reset_index(drop=True)
    P["ym"] = ymi(P.date).astype("int32"); P["per"] = period(P.date).astype("category"); P["yr"] = (P.ym // 100).astype("int16")
    old = (P.yr < 2026).to_numpy()
    same = (P.sid.to_numpy()[1:] == P.sid.to_numpy()[:-1]); same = np.r_[False, same]
    print("COUNT price rows", len(P))

    def span():
        return {"first": str(P.date.min()), "last": str(P.date.max()), "rows": len(P), "sids": int(P.sid.nunique()), "symbols": int(P.symbol.nunique()), "null": {c: int(P[c].isna().sum()) for c in P.columns}}
    R.sec("span", span)

    def by_month():
        g = P.groupby("ym"); t = P[P.traded == True].groupby("ym")
        return {"rows": {str(k): int(v) for k, v in g.size().items()}, "sessions": {str(k): int(v) for k, v in g.date.nunique().items()}, "sids": {str(k): int(v) for k, v in g.sid.nunique().items()}, "traded_rows": {str(k): int(v) for k, v in t.size().items()}}
    R.sec("by_month", by_month)

    def calendar():
        d = P.groupby("date").size(); days = d.index
        allw = pd.bdate_range(days.min(), days.max()); miss = allw.difference(days)
        med = d.rolling(21, center=True, min_periods=5).median(); low = d[d < 0.8 * med]
        wk = pd.Series(days.dayofweek).value_counts().sort_index()
        return {"sessions": len(days), "weekday_sessions": {str(k): int(v) for k, v in wk.items()}, "weekend_rows": int((P.date.dt.dayofweek > 4).sum()), "weekdays_without_rows_by_year": cnt(pd.Series(miss.year)), "weekdays_without_rows_by_weekday": cnt(pd.Series(miss.dayofweek)),
                "weekdays_without_rows": [str(x.date()) for x in miss], "low_days": {str(k.date()): int(v) for k, v in low.items()}, "stocks_per_session_by_year": {str(y): q(d[d.index.year == y], (0.0, 0.5, 1.0)) for y in sorted(set(days.year))}}
    R.sec("calendar", calendar)
    R.sec("source_by_year", lambda: tab(P, "yr", "source"))
    R.sec("doubles", lambda: {"sid_date": int(P.duplicated(["sid", "date"]).sum()), "symbol_date": int(P.duplicated(["symbol", "date"]).sum()), "symbol_date_both_traded": int(P[P.traded == True].duplicated(["symbol", "date"]).sum())})

    def impossible():
        X = P[old]; t = X.traded == True
        c = {"high_below_low": X.h < X.l * 0.9999, "close_above_high": X.c > X.h * 1.0001, "close_below_low": X.c < X.l * 0.9999, "open_outside": (X.o > X.h * 1.0001) | (X.o < X.l * 0.9999), "price_not_positive": (X.c <= 0) | (X.raw_c <= 0), "volume_negative": X.v < 0,
             "traded_without_volume": t & ~(X.v > 0), "not_traded_with_volume": ~t & (X.v > 0), "volume_without_trades": (X.v > 0) & (X.n == 0), "factor_not_positive": ~(X.fac > 0), "price_above_100000": X.raw_c > 1e5, "price_below_tenth_cent": (X.raw_c < 0.001) & t,
             "volume_not_whole": t & ((X.v % 1) != 0), "dollar_volume_not_price_times_volume": t & (X.v > 0) & (((X.dv / (X.raw_c * X.v)) > 1.5) | ((X.dv / (X.raw_c * X.v)) < 0.67))}
        out = {k: {**cnt(X.per[m].astype(str)), "all": int(m.sum())} for k, m in c.items()}
        out["rows_by_period"] = cnt(X.per.astype(str)); out["not_traded_by_period"] = cnt(X.per[~t].astype(str))
        out["c_over_rawc_times_fac"] = q(X.c / (X.raw_c * X.fac)); out["c_over_rawc_div_fac"] = q(X.c / (X.raw_c / X.fac)); out["dv_over_rawc_v"] = q((X.dv / (X.raw_c * X.v))[t & (X.v > 0)]); out["dv_over_c_v"] = q((X.dv / (X.c * X.v))[t & (X.v > 0)])
        out["factor"] = q(X.fac, (0.0, 0.01, 0.5, 0.99, 1.0)); out["factor_is_one_share"] = float((X.fac == 1).mean())
        out["trades_n_missing_by_year"] = cnt(X.yr[X.n.isna() & t]); out["vw_like"] = None
        return out
    R.sec("impossible", impossible)

    def frozen():
        X = P[old & (P.traded == True).to_numpy() & (P.v > 0).to_numpy()]
        new = (X.sid.to_numpy()[1:] != X.sid.to_numpy()[:-1]) | (X.raw_c.to_numpy()[1:] != X.raw_c.to_numpy()[:-1]); run = np.r_[0, np.cumsum(new)]
        g = pd.DataFrame({"run": run, "per": X.per.astype(str).to_numpy(), "sid": X.sid.astype(str).to_numpy(), "px": X.raw_c.to_numpy()}).groupby("run").agg(n=("run", "size"), per=("per", "first"), sid=("sid", "first"), px=("px", "first"))
        return {str(k): {"runs": int((g.n >= k).sum()), "stocks": int(g.sid[g.n >= k].nunique()), "by_period": cnt(g.per[g.n >= k]), "median_price": float(g.px[g.n >= k].median()) if (g.n >= k).any() else None} for k in (5, 10, 20)}
    R.sec("same_close_on_traded_days", frozen)

    c, rc, fac, v, o = (P[k].to_numpy() for k in ("c", "raw_c", "fac", "v", "o"))
    prev = lambda a: np.r_[np.nan, a[:-1]]
    r = np.where(same, c / prev(c), np.nan); rr = np.where(same, rc / prev(rc), np.nan); fr = np.where(same, fac / prev(fac), np.nan); og = np.where(same, o / prev(c), np.nan)
    gap = np.where(same, (P.date.to_numpy() - np.r_[P.date.to_numpy()[:1], P.date.to_numpy()[:-1]]).astype("timedelta64[D]").astype(float), np.nan)
    src = P.source.astype(str).to_numpy(); sw = same & (src != np.r_[src[:1], src[:-1]])

    def jumps():
        out = {}
        for name, m in (("up_4x", r >= 4), ("down_4x", r <= 0.25), ("up_2x", r >= 2), ("down_2x", r <= 0.5)):
            m = m & old
            out[name] = {"all": int(m.sum()), "by_period": cnt(P.per[m].astype(str)), "at_change_of_source": int((m & sw).sum()), "after_gap_over_10_days": int((m & (gap > 10)).sum())}
        out["changes_of_source"] = {"all": int((sw & old).sum()), "by_year": cnt(P.yr[sw & old]), "pairs": cnt(pd.Series(np.r_[src[:1], src[:-1]][sw & old]) + " > " + pd.Series(src[sw & old]), 12),
                                    "abs_log_move_at_change": q(np.abs(np.log(r[sw & old]))), "abs_log_move_else": q(np.abs(np.log(r[same & ~sw & old & (r > 0)])))}
        out["gaps_over_10_days"] = {"all": int(((gap > 10) & old).sum()), "by_period": cnt(P.per[(gap > 10) & old].astype(str)), "over_60": int(((gap > 60) & old).sum())}
        return out
    R.sec("jumps", jumps)

    S = read(box.get(L + "splits.parquet")); S["eff"] = pd.to_datetime(S.eff).astype("datetime64[ns]"); S["sid"] = S.sid.astype(str)
    sidv = P.sid.astype(str).to_numpy(); dv_ = P.date.to_numpy()
    _st = np.flatnonzero(~same); _en = np.r_[_st[1:], len(P)]; slc = {sidv[a_]: (a_, b_) for a_, b_ in zip(_st, _en)}

    def row_at(sid, eff):
        """the first price row of the stock on or after the day, at most 5 days later"""
        if sid not in slc:
            return None
        a_, b_ = slc[sid]; i = a_ + int(np.searchsorted(dv_[a_:b_], np.datetime64(eff, "ns")))
        return i if i < b_ and (dv_[i] - np.datetime64(eff, "ns")) <= np.timedelta64(5, "D") else None

    def splits():
        out = {"rows": len(S), "first": str(S.eff.min()), "last": str(S.eff.max()), "by_year": cnt(S.eff.dt.year), "ratio": q(S.split_ratio, (0.0, 0.1, 0.5, 0.9, 1.0)), "ratio_under_1": int((S.split_ratio < 1).sum()), "ratio_over_1": int((S.split_ratio > 1).sum()), "ratio_is_1": int((S.split_ratio == 1).sum()),
               "announced_known": int(S.announced.notna().sum()), "announced_after_effective": int((pd.to_datetime(S.announced) > S.eff).sum()), "double_rows": int(S.duplicated(["sid", "eff"]).sum()), "weekend_effective": int((S.eff.dt.dayofweek > 4).sum())}
        s2 = S.sort_values(["sid", "eff"]); near = (s2.sid == s2.sid.shift()) & ((s2.eff - s2.eff.shift()).dt.days <= 10)
        out["two_splits_within_10_days"] = int(near.sum()); out["lead_days_announced"] = q((S.eff - pd.to_datetime(S.announced).astype("datetime64[ns]")).dt.days)
        rows = []
        for sid, eff, ratio in zip(S.sid, S.eff, S.split_ratio):
            i = row_at(sid, eff)
            if i is None:
                rows.append((sid, eff, ratio, np.nan, np.nan, "no price row on the day", np.nan)); continue
            J = {k: (rr[i + k] if 0 <= i + k < len(P) and sidv[i + k] == sid else np.nan) for k in range(-3, 4)}
            rows.append((sid, eff, ratio, J[0], fr[i], J, r[i]))
        T = pd.DataFrame(rows, columns=["sid", "eff", "ratio", "j0", "facchg", "J", "adj"])
        ok = T.j0.notna() & (T.ratio != 1) & (T.ratio > 0)
        slope = np.log(T.j0[ok]) / np.log(T.ratio[ok]); orient = 1.0 if (slope > 0.5).sum() >= (slope < -0.5).sum() else -1.0
        out["orientation_raw_jump_equals_ratio"] = orient; out["slope"] = q(slope)
        T["E"] = T.ratio ** orient; T["rev"] = T.E > 1.2; tol = np.log(1.6)

        def kind(x):
            if isinstance(x.J, str):
                return x.J
            if not np.isfinite(x.j0):
                return "first row of the stock or no earlier price"
            if abs(np.log(x.j0 / x.E)) < tol:
                return "ok"
            for k, j in x.J.items():
                if k != 0 and np.isfinite(j) and abs(np.log(j / x.E)) < tol:
                    return "jump on another day (within 3 sessions)"
            if abs(np.log(x.j0)) < tol:
                return "no jump in the unadjusted price"
            return "jump of another size"
        T["kind"] = T.apply(kind, axis=1); T["per"] = period(T.eff)
        T8 = T[T.eff < "2026-01-01"]
        out["reverse_by_kind_period"] = tab(T8[T8.rev], "per", "kind"); out["forward_by_kind_period"] = tab(T8[~T8.rev], "per", "kind"); out["reverse_rows_before_2026"] = int(T8.rev.sum())
        okk = T8[T8.kind == "ok"]; out["factor_change_equals_ratio_when_ok"] = {"within_2pct_of_E": int((np.abs(np.log(okk.facchg * okk.E)) < 0.02).sum()), "within_2pct_of_1_over_E": int((np.abs(np.log(okk.facchg / okk.E)) < 0.02).sum()), "n": len(okk), "factor_did_not_move": int((np.abs(np.log(okk.facchg)) < 0.001).sum())}
        out["adjusted_move_on_split_day_when_ok"] = q(okk.adj); out["adjusted_move_when_no_jump"] = q(T8.adj[T8.kind == "no jump in the unadjusted price"])
        out["jump_of_another_size_ratio_of_ratios"] = q((T8.j0 / T8.E)[T8.kind == "jump of another size"])
        # factor moves with no split row
        key = set(zip(S.sid, S.eff.values.astype("datetime64[D]")))
        big = same & old & (np.abs(np.log(np.where(fr > 0, fr, 1))) > np.log(1.5)); idx = np.flatnonzero(big)
        nos = [i for i in idx if (sidv[i], dv_[i].astype("datetime64[D]")) not in key]
        out["factor_moves_over_1p5x"] = {"all": int(len(idx)), "without_split_row_that_day": len(nos), "without_by_period": cnt(P.per.iloc[nos].astype(str)) if nos else {}}
        small = same & old & (np.abs(np.log(np.where(fr > 0, fr, 1))) > 1e-6) & ~big; out["factor_small_moves"] = {"all": int(small.sum()), "by_year": cnt(P.yr[small])}
        # raw jumps that look like a reverse split, no split row near
        sp = pd.DataFrame({"sid": S.sid, "eff": S.eff})
        cand = np.flatnonzero(same & old & (rr >= 2.5) & (og >= 2.5) & (r >= 2.5) & (gap <= 6))
        C = pd.DataFrame({"sid": sidv[cand], "date": dv_[cand], "rr": rr[cand], "og": og[cand], "vr": v[cand] / np.where(prev(v)[cand] > 0, prev(v)[cand], np.nan)})
        m = C.merge(sp, on="sid", how="left"); m["near"] = (m.date - m.eff).abs().dt.days <= 7
        C["split_near"] = m.groupby([m.sid, m.date]).near.any().reindex(pd.MultiIndex.from_arrays([C.sid, C.date])).to_numpy()
        C["round"] = np.abs(C.og / np.round(C.og) - 1) < 0.08; C["per"] = period(C.date)
        out["overnight_x2p5_jumps"] = {"all": len(C), "with_split_row_within_7_days": int(C.split_near.sum()), "no_split_row": int((~C.split_near).sum()), "no_split_row_round_ratio": int((~C.split_near & C["round"]).sum()), "no_split_row_round_ratio_by_period": cnt(C.per[~C.split_near & C["round"]]),
                                       "no_split_row_round_and_volume_fell_by_half": int((~C.split_near & C["round"] & (C.vr < 0.5)).sum())}
        box.cand = C[~C.split_near]; box.T = T
        return out
    R.sec("splits", splits)

    def other_split_sources():
        out = {}
        tm = read(box.get(L + "ticker_map.parquet")); U0 = read(box.get(L + "universe_daily.parquet"), ["stock_id", "sid"], cat=("stock_id", "sid")).drop_duplicates(); s2sid = U0.groupby("stock_id", observed=True).sid.agg(lambda x: set(map(str, x)))
        F = read(box.get("v11r/stage2/reverse_splits.parquet")); out["filing_table"] = {"rows": len(F), "with_effective_date": int(F.effective_date.notna().sum()), "with_ratio": int(F.split_ratio.notna().sum()), "ratio_source": cnt(F.ratio_source), "by_year_effective": cnt(pd.to_datetime(F.effective_date).dt.year)}
        T = box.T; T8 = T[(T.eff < "2026-01-01") & T.rev]
        Fe = F[F.effective_date.notna() & (pd.to_datetime(F.effective_date) < "2026-01-01")].copy(); Fe["eff"] = pd.to_datetime(Fe.effective_date).astype("datetime64[ns]")
        bysid = {k: g for k, g in T8.groupby("sid")}
        res = []
        for st, eff, ra in zip(Fe.stock_id, Fe.eff, Fe.split_ratio):
            hit = None
            for sid in s2sid.get(st, ()):
                g = bysid.get(sid)
                if g is not None:
                    dd = (g.eff - eff).dt.days.abs()
                    if (dd <= 5).any():
                        hit = g.loc[dd.idxmin()]
            res.append(("not in the split file" if hit is None else "same day" if hit.eff == eff else "other day within 5", np.nan if hit is None or not ra else float(hit.E) / float(ra) if ra else np.nan, eff))
        Q = pd.DataFrame(res, columns=["k", "rat", "eff"]); Q["per"] = period(Q.eff)
        out["filing_table_against_split_file"] = tab(Q, "per", "k"); out["ratio_file_over_filing"] = {"agree_2pct": int(((Q.rat - 1).abs() < 0.02).sum()), "inverse": int(((Q.rat * 0 + 1) == 0).sum()), "differ": int(((Q.rat - 1).abs() >= 0.02).sum()), "q": q(Q.rat)}
        fset = {}
        for st, eff in zip(Fe.stock_id, Fe.eff):
            for sid in s2sid.get(st, ()):
                fset.setdefault(sid, []).append(eff)
        T8 = T8.copy(); T8["in_filings"] = [any(abs((e - eff).days) <= 5 for e in fset.get(sid, ())) for sid, eff in zip(T8.sid, T8.eff)]
        T8["per"] = period(T8.eff); out["split_file_reverse_rows_found_in_filing_table"] = tab(T8, "per", "in_filings"); out["kind_by_found_in_filings"] = tab(T8, "kind", "in_filings")
        A = read(box.get("full_real/news/corporate_actions.parquet")); out["provider_actions"] = {"rows": len(A), "types": cnt(A.type), "process_first": str(A.process_date.min()), "process_last": str(A.process_date.max()), "ex_first": str(A.ex_date.dropna().min()), "ex_last": str(A.ex_date.dropna().max())}
        Ar = A[A.type.astype(str).str.contains("reverse", case=False, na=False)].copy(); Ar["d"] = pd.to_datetime(Ar.ex_date.fillna(Ar.process_date), errors="coerce"); Ar = Ar[Ar.d < "2026-01-01"]
        tm["valid_from"] = pd.to_datetime(tm.valid_from); tm["valid_to"] = pd.to_datetime(tm.valid_to)
        bysym = {k: g for k, g in tm.groupby("symbol")}
        res = []
        for sym, nsym, d, orr, nr in zip(Ar.symbol.fillna(Ar.get("old_symbol")), Ar.get("new_symbol"), Ar.d, Ar.old_rate, Ar.new_rate):
            sids = set()
            for s_ in (sym, nsym):
                g = bysym.get(s_)
                if g is not None:
                    sids |= set(g.sid[(g.valid_from <= d + pd.Timedelta(days=10)) & (g.valid_to >= d - pd.Timedelta(days=10))].astype(str))
            if not sids:
                res.append(("stock not in the lab", np.nan, d)); continue
            hit = None
            for sid in sids:
                g = bysid.get(sid) if d >= pd.Timestamp("2000-01-01") else None
                g = T[(T.sid == sid)]
                dd = (g.eff - d).dt.days.abs()
                if len(g) and (dd <= 5).any():
                    hit = g.loc[dd.idxmin()]
            try:
                e = float(orr) / float(nr)
            except Exception:
                e = np.nan
            res.append(("not in the split file" if hit is None else "same day" if hit.eff == d else "other day within 5", np.nan if hit is None else float(hit.E) / e if e else np.nan, d))
        Q = pd.DataFrame(res, columns=["k", "rat", "d"]); Q["yr"] = Q.d.dt.year
        out["provider_reverse_against_split_file"] = tab(Q, "yr", "k"); out["provider_ratio"] = {"agree_2pct": int(((Q.rat - 1).abs() < 0.02).sum()), "differ": int(((Q.rat - 1).abs() >= 0.02).sum())}
        C = box.cand
        if len(C):
            ar_sids = []
            hits_f = [any(abs((e - d).days) <= 7 for e in fset.get(sid, ())) for sid, d in zip(C.sid, C.date)]
            out["jumps_without_split_row_found_in_filing_table"] = {"n": len(C), "found": int(sum(hits_f)), "found_and_round": int((np.array(hits_f) & C["round"].to_numpy()).sum())}
        PF = read(box.get(L + "price_fixes.parquet")); out["price_fixes"] = {"rows": len(PF), "kinds": cnt(PF.kind), "by_year": cnt(pd.to_datetime(PF.date).dt.year)}
        return out
    R.sec("other_split_sources", other_split_sources)
    box.keep("prices.json", R.d)
    del P

    # ---- universe and share counts
    U = read(box.get(L + "universe_daily.parquet"), cat=("stock_id", "sid", "symbol", "sec_type", "shares_src", "member", "spac_src", "year"))
    U["date"] = U["date"].astype("datetime64[ns]"); U = U.sort_values(["stock_id", "date"], kind="stable").reset_index(drop=True)
    U["per"] = period(U.date).astype("category"); U["yr"] = U.date.dt.year.astype("int16"); U["ym"] = ymi(U.date).astype("int32")
    R2 = Rep(); uo = U.yr < 2026
    mem = U.member.astype(str).isin([x for x in U.member.astype(str).unique() if x not in ("", "nan", "None", "none", "no", "False", "out")])
    R2.sec("values", lambda: {"member": tab(U, "yr", "member"), "sec_type": tab(U, "yr", "sec_type"), "shares_src": tab(U, "yr", "shares_src"), "is_dup": tab(U, "yr", "is_dup"), "tradable": tab(U, "yr", "tradable"), "radar": tab(U, "yr", "radar"), "spac_shell": tab(U, "yr", "spac_shell"), "value_known": tab(U, "yr", "value_known"), "split_excl": tab(U, "yr", "split_excl"),
                              "listed_null_by_year": cnt(U.yr[U.listed.isna()]), "cik_zero_or_null_by_year": cnt(U.yr[~(U.cik > 0)]), "sic_null_by_year": cnt(U.yr[U.sic.isna()])})
    U["grp"] = np.select([U.mcap.isna() | (U.value_known != True), U.mcap < 60e6, U.mcap < 300e6], ["value not known", "under 60M", "60M to 300M"], "over 300M")

    def size():
        out = {"rows_by_period_group": tab(U, "per", "grp"), "member_rows_by_period_group": tab(U[mem], "per", "grp"), "member_values": cnt(U.member)}
        Uo = U[uo]; out["mcap_is_close_times_shares_off_1pct"] = float(((Uo.mcap / (Uo.close * Uo.shares) - 1).abs() > 0.01).mean()); out["shares_age_days"] = {str(k): q(g.shares_age, (0.5, 0.9, 0.99)) for k, g in Uo.groupby("per", observed=True)}
        out["shares_age_over_200_by_period_group"] = tab(Uo[Uo.shares_age > 200], "per", "grp"); out["shares_null_by_period"] = cnt(Uo.per[Uo.shares.isna()].astype(str)); out["shares_under_100k"] = int((Uo.shares < 1e5).sum()); out["mcap_under_1M_rows"] = cnt(Uo.per[Uo.mcap < 1e6].astype(str))
        last = U.groupby("stock_id", observed=True).date.max(); end = U.date.max(); dead = last < end - pd.Timedelta(days=30)
        U["dead"] = U.stock_id.map(dead).astype(bool)
        g = U[mem | True].groupby(["yr", "grp"], observed=True).agg(stocks=("stock_id", "nunique"))
        d = U[U.dead].groupby(["yr", "grp"], observed=True).agg(stocks=("stock_id", "nunique"))
        out["stocks_by_year_group"] = {f"{a} {b}": int(n) for (a, b), n in g.stocks.items()}; out["of_them_gone_before_the_end"] = {f"{a} {b}": int(n) for (a, b), n in d.stocks.items()}
        out["stocks_all"] = int(len(last)); out["stocks_gone"] = int(dead.sum()); out["last_date_by_year"] = cnt(last.dt.year)
        fi = U.groupby("stock_id", observed=True).date.min(); out["first_date_by_year"] = cnt(fi.dt.year)
        return out
    R2.sec("size_and_survivors", size)

    def shares():
        sa = (U.stock_id.to_numpy()[1:] == U.stock_id.to_numpy()[:-1]); sa = np.r_[False, sa]; sh = U.shares.to_numpy(); ch = np.where(sa, sh / np.r_[np.nan, sh[:-1]], np.nan)
        sr = U.split_ratio.to_numpy(); issp = np.isfinite(sr) & (sr != 1) & (sr != 0); o_ = uo.to_numpy()
        out = {"split_days_in_universe": int((issp & o_).sum()), "split_ratio_values": q(sr[issp & o_])}
        big = sa & o_ & ((ch >= 2) | (ch <= 0.5)); idx = np.flatnonzero(big); spi = np.flatnonzero(issp)
        near = np.zeros(len(idx), bool); st = U.stock_id.astype(str).to_numpy()
        pos = np.searchsorted(spi, idx)
        for k, i in enumerate(idx):
            for j in (pos[k] - 1, pos[k]):
                if 0 <= j < len(spi) and abs(spi[j] - i) <= 5 and st[spi[j]] == st[i]:
                    near[k] = True
        out["share_count_moves_2x"] = {"all": int(len(idx)), "within_5_sessions_of_a_split": int(near.sum()), "no_split_near": int((~near).sum()), "no_split_near_by_period": cnt(U.per.iloc[idx[~near]].astype(str)), "no_split_near_up": int((ch[idx[~near]] >= 2).sum()), "no_split_near_down": int((ch[idx[~near]] <= 0.5).sum()),
                                       "no_split_near_by_src": cnt(U.shares_src.iloc[idx[~near]].astype(str))}
        # after a reverse split: sessions until the count moves
        res = []
        for i in spi:
            if not o_[i]:
                continue
            j = i; s0 = sh[i - 1] if i > 0 and st[i - 1] == st[i] else np.nan; k = 0; found = None
            while j < len(U) and st[j] == st[i] and k <= 120:
                if np.isfinite(s0) and np.isfinite(sh[j]) and abs(np.log(sh[j] / s0)) > np.log(1.5):
                    found = k; break
                j += 1; k += 1
            res.append((sr[i], found, U.per.iloc[i], U.grp.iloc[i], sh[i] / s0 if np.isfinite(s0) else np.nan))
        Q = pd.DataFrame(res, columns=["ratio", "wait", "per", "grp", "day0"])
        Q["k"] = np.select([Q.wait == 0, Q.wait <= 5, Q.wait <= 60, Q.wait.notna()], ["same day", "1 to 5 sessions", "6 to 60 sessions", "61 to 120 sessions"], "count did not move in 120 sessions")
        out["sessions_until_count_moves_after_split"] = tab(Q, "per", "k"); out["count_change_on_split_day_times_ratio"] = q(Q.day0 * Q.ratio); out["count_change_on_split_day_over_ratio"] = q(Q.day0 / Q.ratio)
        new = (~sa) | (sh != np.r_[np.nan, sh[:-1]]); run = np.cumsum(new); g = pd.DataFrame({"run": run[o_], "st": st[o_]}).groupby("run").agg(n=("run", "size"), st=("st", "first"))
        out["same_count_over_250_sessions"] = {"runs": int((g.n > 250).sum()), "stocks": int(g.st[g.n > 250].nunique()), "over_500": int((g.n > 500).sum())}
        ids = U[["stock_id", "cik", "symbol", "sid", "date", "is_dup"]]
        out["stock_ids_with_two_ciks"] = int((ids[ids.cik > 0].groupby("stock_id", observed=True).cik.nunique() > 1).sum()); out["ciks_with_two_stock_ids_same_day"] = int((ids[ids.cik > 0].groupby(["cik", "date"]).stock_id.nunique() > 1).sum())
        out["ciks_with_two_stock_ids_ever"] = int((ids[ids.cik > 0].groupby("cik").stock_id.nunique() > 1).sum()); out["symbols_with_two_stock_ids_ever"] = int((ids.groupby("symbol", observed=True).stock_id.nunique() > 1).sum()); out["stock_ids_with_two_symbols"] = int((ids.groupby("stock_id", observed=True).symbol.nunique() > 1).sum())
        out["symbol_day_with_two_stock_ids"] = int((ids.groupby(["symbol", "date"], observed=True).stock_id.nunique() > 1).sum()); out["stock_ids_with_two_sids"] = int((ids.groupby("stock_id", observed=True).sid.nunique() > 1).sum())
        return out
    R2.sec("share_counts", shares)

    def maps():
        out = {}
        tm = read(box.get(L + "ticker_map.parquet")); tm["valid_from"] = pd.to_datetime(tm.valid_from); tm["valid_to"] = pd.to_datetime(tm.valid_to); t2 = tm.sort_values(["symbol", "valid_from"])
        ov = (t2.symbol == t2.symbol.shift()) & (t2.valid_from <= t2.valid_to.shift())
        out["ticker_map"] = {"rows": len(tm), "symbols": int(tm.symbol.nunique()), "sids": int(tm.sid.nunique()), "symbols_used_by_two_sids": int((tm.groupby("symbol").sid.nunique() > 1).sum()), "overlapping_periods_same_symbol": int(ov.sum()), "sids_with_two_symbols": int((tm.groupby("sid").symbol.nunique() > 1).sum())}
        se = read(box.get(L + "securities.parquet")); out["securities"] = {"rows": len(se), "ever_otc": cnt(se.ever_otc), "cik_zero": int((~(se.cik > 0)).sum()), "last_by_year": cnt(pd.to_datetime(se.last_date).dt.year), "first_by_year": cnt(pd.to_datetime(se.first_date).dt.year), "with_two_tickers": int(se.tickers.astype(str).str.contains(r"[,;| ]").sum()), "ciks_with_two_stocks": int((se[se.cik > 0].groupby("cik").size() > 1).sum())}
        I = read(box.get(L + "ids_daily.parquet"), ["date", "cik_src", "sec_type", "mkt", "listed_src", "is_dup"], cat=("cik_src", "sec_type", "mkt", "listed_src")); I["yr"] = pd.to_datetime(I.date).dt.year
        out["ids"] = {"cik_src": tab(I, "yr", "cik_src"), "mkt": tab(I, "yr", "mkt"), "listed_src": tab(I, "yr", "listed_src")}
        cm = read(box.get(L + "coverage_monthly.parquet")); out["coverage_monthly"] = {str(k): {c: (None if pd.isna(v) else float(v)) for c, v in row.items()} for k, row in cm.reset_index().astype(object).iterrows()}
        return out
    R2.sec("maps", maps)

    def older_layer():
        A = read(box.get("v11/stage1/prices_daily.parquet"), ["sid", "date", "c", "v", "fac", "raw_c"], cat=("sid",)); B = read(box.get(L + "prices_daily.parquet"), ["sid", "date", "c", "v", "fac", "raw_c"], cat=("sid",))
        A["sid"] = A.sid.astype(str); B["sid"] = B.sid.astype(str); A["date"] = A.date.astype("datetime64[ns]"); B["date"] = B.date.astype("datetime64[ns]")
        m = A.merge(B, on=["sid", "date"], how="outer", suffixes=("_a", "_b"), indicator=True); m["yr"] = m.date.dt.year
        both = m[m._merge == "both"]; both = both[both.yr < 2026]
        return {"rows_v11": len(A), "rows_v11r": len(B), "only_v11_by_year": cnt(m.yr[m._merge == "left_only"]), "only_v11r_by_year": cnt(m.yr[m._merge == "right_only"]), "close_differs_half_pct_by_year": cnt(both.yr[(both.c_a / both.c_b - 1).abs() > 0.005]), "raw_close_differs_by_year": cnt(both.yr[(both.raw_c_a / both.raw_c_b - 1).abs() > 0.005]),
                "volume_differs_by_year": cnt(both.yr[(both.v_a - both.v_b).abs() > 0.005 * both.v_b.abs() + 1]), "factor_differs_by_year": cnt(both.yr[(both.fac_a / both.fac_b - 1).abs() > 0.005])}
    R2.sec("v11_against_v11r", older_layer)
    box.keep("universe.json", R2.d); box.store()
