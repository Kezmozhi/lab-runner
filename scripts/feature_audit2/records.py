"""My own record features of one stock at one evening (20:40 New York), from the filing index and the raw source files. Research only."""
import re
import numpy as np, pandas as pd
nan = np.nan; D = lambda k: np.timedelta64(int(k), "D")
MATERIAL = {"8-K", "8-K/A", "6-K", "6-K/A", "10-Q", "10-K", "20-F", "40-F", "S-1", "S-3", "F-1", "F-3"} | {"424B%d" % k for k in range(1, 9)}
SALE = ["offering_priced", "offering_closed", "registered_direct", "private_placement", "convertible", "warrant_inducement"]
DATEONLY = ("date only (conservative)", "dateline (conservative)")
T = lambda s: s.to_numpy("datetime64[ns]")


def ratio_between(X, a, b):
    """new shares for one old share over the splits that took effect after a and up to b; the same split under two series counts once"""
    r, seen = 1.0, []
    for e, k in zip(T(X["eff"]), X["split_ratio"].to_numpy(float)):
        if e > a and e <= b and not any(abs((e - x) / D(1)) <= 4 and abs(np.log(k / y)) < .05 for x, y in seen):
            r *= k; seen.append((e, k))
    return r


def lock_days(text):
    """days of the lock-up as the prospectus writes it: the first length beside the word lock-up, or 'for a period of ... days'"""
    t = re.sub(r"\s+", " ", str(text)).lower(); W = {"ninety": 90, "one hundred eighty": 180, "one hundred and eighty": 180, "one hundred twenty": 120, "sixty": 60, "six": 6, "three": 3, "twelve": 12, "nine": 9, "four": 4, "one": 1, "two": 2}
    got = [int(x) for x in re.findall(r"\(?\b(\d{2,3})\)? ?-?(?:calendar )?days?\b", t)]
    m = [int(a) * 30 if a.isdigit() else W.get(a, 0) * 30 for a in re.findall(r"\b(\d{1,2}|three|six|nine|twelve|four)(?: \(\d+\))?[ -]months?\b", t)]
    return got, m


def features(f, night, cal, shares, flo, close, mcap, cik):
    """f: the stock's own frames, each already cut to the last day; everything after 20:40 of the night is refused here"""
    o, i = {}, {}; night = np.datetime64(night, "ns"); cut = night + np.timedelta64(20 * 60 + 40, "m"); four = night + np.timedelta64(16 * 60, "m"); sess = cal[cal <= night]; since = lambda t, k: (t <= cut) & (t > cut - D(k))
    F = f["filings"]; F = F[F["available_at"] <= cut]; ft, form = T(F["available_at"]), F["form"].astype(str).str.strip().str.upper().to_numpy(object); has = len(F) > 0; i["indexed"] = has
    n = lambda forms, k: int((since(ft, k) & np.isin(form, list(forms))).sum())
    o["pp_s8_90"], o["pp_effect_90"], o["pp_144_90"] = (float(n([x], 90) > 0) for x in ("S-8", "EFFECT", "144")); o["pp_kinds"] = o["pp_s8_90"] + o["pp_effect_90"] + o["pp_144_90"]; o["new_5pct_holder90"] = float(n(["SC 13D", "SC 13G", "SCHEDULE 13D", "SCHEDULE 13G"], 90) > 0); o["late365"] = float(n(["NT 10-K", "NT 10-Q", "NT 20-F", "NT-NSAR", "NT 10-K/A", "NT 10-Q/A"], 365) > 0)
    b120 = sess[-120] if len(sess) >= 120 else sess[0]; o["pt_registration120"] = float(((ft >= b120) & np.isin(form, ["S-1", "F-1", "S-3", "F-3", "EFFECT", "S-3ASR", "F-3ASR"])).any())
    items = F["items"].astype(str).to_numpy(object); tonight = ft > four; k8 = np.isin(form, ["8-K"]); o["ev_report_tonight"] = float((tonight & k8 & np.array(["2.02" in x for x in items], bool)).any()) if has else 0.0
    # quiet since the newest paper or release known at 16:00
    R = f["releases"]; R = R[(R["available_at"] <= cut) & R["form"].isin(["8-K", "8-K/A", "6-K", "6-K/A"])]; rt = T(R["available_at"]); m = np.concatenate([ft[np.isin(form, list(MATERIAL))], rt]); m = m[m <= four]
    o["f85_f1"] = 250. if not len(m) else float(min(((sess + np.timedelta64(16 * 60, "m")) > m.max()).sum(), 250))
    e = R[since(rt, 20)]; o["rel20"] = np.log1p(e["accession"].nunique()); i["rel_rows"], i["rel_acc"], i["rel_ex"] = len(e), int(e["accession"].nunique()), int(e.loc[e["is_exhibit"].astype(bool), "accession"].nunique())
    # share sales and other supply papers
    E = f["events"]; E = E[(E["available_at"] <= cut) & E["reliability"].isin(["High", "Medium"])]; et, ty, fam = T(E["available_at"]), E["type"].to_numpy(object), E["family"].to_numpy(object); c = lambda types, k: int((since(et, k) & np.isin(ty, types)).sum())
    o["off90"], o["off365"] = float(c(SALE, 90)), float(c(SALE, 365)); u = np.sort(et[since(et, 365) & np.isin(ty, SALE)]); deals = 1 + int((np.diff(u) > D(5)).sum()) if len(u) else 0; i["deals365"] = deals; u9 = u[u > cut - D(90)]; i["deals90"] = 1 + int((np.diff(u9) > D(5)).sum()) if len(u9) else 0
    i["b5_90"], i["b5_365"] = n(["424B5", "424B4", "424B1"], 90), n(["424B5", "424B4", "424B1"], 365); i["pp_items365"] = int((since(ft, 365) & k8 & np.array(["3.02" in x for x in items], bool)).sum())
    o["reg90"] = float(c(["registration_filed", "registration_effective", "resale_registration", "resale_prospectus"], 90)); i["regforms90"] = n(["S-1", "F-1", "S-3", "F-3", "S-1/A", "EFFECT", "424B3"], 90)
    o["cat_dilution_20"] = float(c(SALE[:4] + ["offering_announced", "shelf_filed", "registration_filed", "registration_effective", "resale_registration", "resale_prospectus"], 28))
    o["distress365"] = float(c(["going_concern", "default", "forbearance", "bankruptcy"], 365) > 0); i["item_103_204"] = int((since(ft, 365) & np.array([("1.03" in x or "2.04" in x) for x in items], bool)).any()) if has else 0
    dn, rg = et[ty == "deficiency_notice"], et[ty == "regained_compliance"]; o["deficiency_open"] = float(len(dn) > 0 and dn.max() > cut - D(365) and not (len(rg) and rg.max() > dn.max())); i["item301_365"] = int((since(ft, 365) & np.array(["3.01" in x for x in items], bool)).any()) if has else 0
    o["s84_e2"] = float((since(et, 90) & (fam == "Share supply")).any() or n(["S-1", "F-1", "S-3", "F-3", "S-1/A", "F-1/A", "S-3/A", "F-3/A"] + ["424B%d" % k for k in range(1, 9)], 90) > 0)
    S = f["supply"]; pub = S["event_id"].map(f["first_known"]); S = S[(S["start"] <= pd.Timestamp(night)) & (S["end"] >= pd.Timestamp(night)) & ~(pub > pd.Timestamp(cut))]; o["supply_open"] = float(S["item"].isin(["shelf", "ATM program", "equity line"]).any())
    # my own shelf: an S-3 or F-3 (not for a resale we cannot tell) of three years that was declared effective, or an automatic one
    sf = np.sort(ft[np.isin(form, ["S-3", "F-3", "S-3/A", "F-3/A"]) & (ft > cut - D(1095))]); ef = ft[form == "EFFECT"]; i["shelf_forms"] = float(n(["S-3ASR", "F-3ASR"], 1095) > 0 or (len(sf) and any(((ef > x) & (ef < x + D(200))).any() for x in sf)))
    # the class of what came after the close
    ev = et > four; dated = ~np.isin(E["ts_quality"].to_numpy(object), DATEONLY); g = ev & dated; cls = None
    for name, ok in (("g80_g3", fam == "Share supply"), ("g80_g4", np.isin(fam, ["Listing", "Reverse split"])), ("g80_g5", fam == "Regulatory"), ("g80_g6", np.isin(ty, ["earnings_released", "earnings_date_announced"]))):
        o[name] = float(cls is None and bool((g & ok).any())); cls = name if o[name] else cls
    o["g80_g7"] = float(cls is None and bool(g.any())); o["g80_g8"] = float(not g.any()); i["paper_tonight"] = int((tonight & np.isin(form, list(MATERIAL))).any()) if has else 0
    # splits
    X = f["splits"]; rv = X[(X["split_ratio"] < 1 / 1.2) & (X["eff"] <= pd.Timestamp(night))]; d = np.unique(T(rv["eff"])); d = d[np.append(True, np.diff(d) > D(4))] if len(d) else d; back = float((night - d.max()) / D(1)) if len(d) else 9999.; i["split_back"] = back
    o["days_since_rs"], o["g80_g9"], o["rs3y"] = (back if back <= 365 else 400.), min(back, 365.), float((d > night - D(1095)).sum()); o["s84_e1"] = float(len(d) > 0 and d.max() >= sess[-60]); o["pt_rs120"], o["rs20"] = float(len(d) > 0 and d.max() >= b120), float(len(d) > 0 and d.max() >= sess[-20])
    # short interest: the newest report known, not older than 45 days, on the evening's share scale
    Z = f["si"]; Z = Z[(Z["available_at"] <= cut) & (Z["available_at"] > cut - D(45))]; o["si_missing"] = float(not len(Z))
    if len(Z):
        q = Z.sort_values(["available_at", "currentShortPositionQuantity"]).iloc[-1]; st = np.datetime64(pd.Timestamp(q["settlementDate"]), "ns"); k = ratio_between(X, st, night); x = float(q["currentShortPositionQuantity"]); i["si_scale"], i["si_age"], i["si_lines"] = k, float((night - st) / D(1)), int((Z["available_at"] == q["available_at"]).sum())
        o["si_sh"] = min(x * k / shares, 1) if shares > 0 else nan; o["si_float"] = x * k / flo if flo > 0 else nan; o["dtc"] = min(float(q["daysToCoverQuantity"]), 30.); pr = float(q["previousShortPositionQuantity"]); i["si_flag"] = str(q["stockSplitFlag"])
        P = f["si"]; P = P[P["settlementDate"].astype(str) < str(q["settlementDate"])].sort_values("settlementDate"); kp = 1.0
        if len(P):
            sp = np.datetime64(pd.Timestamp(P["settlementDate"].iloc[-1]), "ns"); kp = ratio_between(X, sp, st)
            i["si_prev_same"] = int(abs(float(P["currentShortPositionQuantity"].iloc[-1]) - pr) < .5); i["si_prev_scaled"] = int(abs(float(P["currentShortPositionQuantity"].iloc[-1]) * kp - pr) <= max(2, .001 * pr))
        i["si_kp"] = kp; mine = float(P["currentShortPositionQuantity"].iloc[-1]) * kp if len(P) else nan; o["si_change"] = x / mine - 1 if mine and mine > 0 else nan
    # accounts: the newest period of a 10-Q, 10-K, 20-F or 40-F that was filed by the evening before (by the lab's calendar of reports), against the facts
    A = f["reports"]; A = A[A["filed"] <= pd.Timestamp(night) - pd.Timedelta(hours=1)]; i["report_age"] = float((night - T(A["period_end"]).max()) / D(1)) if len(A) else nan; i["foreign"] = int(np.isin(form[-400:], ["20-F", "40-F"]).any())
    B = f["facts"]; B = B[B["usable_from"] <= pd.Timestamp(night)]; bal = B[B["field"].isin(["cash", "assets", "assets_cur", "liab", "liab_cur", "equity"]) & B["form"].isin(["10-Q", "10-K", "10-Q/A", "10-K/A", "10-KT", "10-QT", "20-F", "40-F", "6-K", "S-1", "F-1", "S-4", "8-K", "S-1/A", "20-F/A"])]
    a = bal[bal["field"].isin(["assets", "equity"])]; o["acc_age"] = float((night - T(a["end"]).max()) / D(1)) if len(a) else nan
    if len(a):
        o["acc_stale"], o["acc_days_left"] = float(o["acc_age"] >= 135), 135 - o["acc_age"]
    # cash against its use
    usd = B[~B["unit"].isin(["shares"])]; cs = usd[usd["field"] == "cash"]; oc = usd[(usd["field"] == "ocf") & usd["start"].notna()].copy(); o["cash_quarters"] = nan
    if len(cs) and len(oc):
        z = cs[cs["end"] == cs["end"].max()].sort_values(["pref", "usable_from"]); cash = float(z["value"].iloc[0]); i["unit"] = str(z["unit"].iloc[0]); oc["days"] = (oc["end"] - oc["start"]).dt.days; oc = oc.sort_values("usable_from").drop_duplicates(["start", "end"], keep="last"); last = oc[oc["end"] == oc["end"].max()]; qv = nan; y = last[last["days"].between(75, 105)]
        if len(y):
            qv = float(y["value"].iloc[-1])
        else:
            w = last.sort_values("days").iloc[-1]; p = oc[(oc["start"] == w["start"]) & (oc["end"] < w["end"]) & ((w["end"] - oc["end"]).dt.days.between(75, 105))]; qv = float(w["value"]) - float(p["value"].iloc[-1]) if len(p) else float(w["value"]) / max(round(w["days"] / 91), 1)
        i["ocf_end_gap"] = float((cs["end"].max() - oc["end"].max()).days); o["cash_quarters"] = nan if qv != qv else 12. if qv >= 0 else float(np.clip(cash / -qv, 0, 12)); i["fin_age"] = float((night - np.datetime64(cs["end"].max(), "ns")) / D(1))
    rv_ = usd[(usd["field"] == "revenue") & usd["start"].notna()]; i["rev_units"] = "|".join(sorted(rv_["unit"].astype(str).unique())) if len(rv_) else ""
    if len(rv_):
        rv_ = rv_.assign(days=(rv_["end"] - rv_["start"]).dt.days).sort_values("usable_from").drop_duplicates(["start", "end"], keep="last"); y = rv_[rv_["days"].between(350, 380)]; i["rev_year"] = float(y.sort_values("end")["value"].iloc[-1]) if len(y) else nan
    # insiders who bought on the market
    I = f["insider"]; I = I[since(T(I["available_at"]), 90) & (I["code"].astype(str).str.strip() == "P") & (I["plan_10b5_1"].astype(object) != True)]; o["insider90"] = float(I.drop_duplicates(["accession", "owner"]).shape[0]); i["ins_acc"], i["ins_own"], i["ins_amend"], i["ins_old"] = int(I["accession"].nunique()), int(I["owner"].nunique()), int((I["form"] == "4/A").sum()), int(((I["available_at"] - I["event_time"]).dt.days > 90).sum())
    # lock-up of the first prospectus
    L = f["ipo"]; L = L[(L["available_at"] <= cut) & L["cover"].astype(str).str.contains("initial public offering", case=False)]; first = f["first_day"]; i["ipo_n"] = len(L)
    if len(L):
        q = L.sort_values("available_at").iloc[-1]; day = np.datetime64(pd.Timestamp(q["public_time"]).normalize(), "ns"); i["ipo_first_gap"] = float((day - np.datetime64(first, "ns")) / D(1)) if first is not None else nan; days, months = lock_days(q["lockup"]); i["lock_read"] = str((days[:6], months[:4])); i["ipo_day_back"] = float((night - day) / D(1)); i["cover_this_is"] = int(bool(re.search(r"this is (?:an|our|the) initial public offering|(?:our|the company'?s?) initial public offering of", re.sub(r"\s+", " ", str(q["cover"])), re.I)))
    # halts
    H = f["halts"]; H = H[H["available_at"] <= cut]; hd = pd.to_datetime(H["halt_date"], errors="coerce").to_numpy("datetime64[ns]"); o["s84_e3"] = float((hd >= sess[-20]).any()); i["halts20"] = int((hd >= sess[-20]).sum())
    o["news_halts20"] = float(((hd >= sess[-20]) & np.isin(H["reason_code"].astype(str).to_numpy(object), ["T1", "T2", "T3", "T12", "H4", "H9", "H10", "H11", "T1/T12"])).sum())
    # thresholds and fails
    W = f["threshold"]; W = W[W["available_at"] <= cut]; i["thr_new"] = float((night - T(W["event_time"]).max()) / D(1)) if len(W) else nan; i["thr20"] = int((T(W["event_time"]) >= sess[-20]).sum())
    V = f["shortvol"]; V = V[(V["available_at"] <= cut) & (V["available_at"] > cut - D(6))]; o["short_volume_share"] = 100 * float(V.sort_values("event_time").iloc[-1]["short_volume"]) / float(V.sort_values("event_time").iloc[-1]["finra_total_volume"]) if len(V) and float(V.sort_values("event_time").iloc[-1]["finra_total_volume"]) > 0 else nan
    Y = f["ftd"]; Y = Y[Y["available_at"] <= cut]; i["ftd_n"] = len(Y); o["ftd_shares"] = 0.0
    if len(Y) and shares > 0:
        rel = f["ftd_release"]; rel = rel[rel <= cut]; new = Y[T(Y["available_at"]) == rel.max()] if len(rel) else Y.iloc[:0]; dt = T(new["event_time"]); o["ftd_shares"] = max([float(a) * ratio_between(X, b, night) for a, b in zip(new["fails"], dt)], default=0.0) / shares
    o["t1_mcap_under_50m"], o["t2_price_under_5"], o["pt_tiny_value"] = float(mcap < 50e6), float(close < 5), float(mcap < 10e6); o["t3_float_under_20m"] = float(flo < 20e6) if flo > 0 else nan; o["t6_releases_3days20"] = nan
    past = f["share_hist"]; a = past[past["date"] <= pd.Timestamp(sess[-121])] if len(sess) > 121 else past.iloc[:0]
    if len(a) and shares > 0:
        q = a.iloc[-1]; k = ratio_between(X, np.datetime64(q["date"], "ns"), night); o["sh_chg120"] = float(np.log(shares / (float(q["shares"]) * k))) if q["shares"] > 0 else nan; i["sh_scale"] = k; i["sh_raw_chg"] = float(np.log(shares / float(q["shares"]))) if q["shares"] > 0 else nan
    i["shares_age"] = f["shares_age"]
    return o, i
