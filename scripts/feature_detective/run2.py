"""Feature detective, second round: the columns left unchecked, the five-minute-bar inputs, the live twins and the exam window. INPUTS ONLY.
Research only, not trading advice. Same rules as run.py: nothing after 30 June 2025, no outcome, words and counts in the public log."""
import json
import numpy as np, pandas as pd
import run as R

RES, ERR, read, day, share = R.RES, R.ERR, R.read, R.day, R.share
UNTIL, FIRST, LAST, SEED = R.UNTIL, R.FIRST, R.LAST, R.SEED


def guard(name, f):
    try:
        return f()
    except Exception as e:
        import traceback
        ERR[name] = traceback.format_exc()[-900:]
        return None


# ------------------------------------------------------------------ rules that must hold on every row
def part_rules():
    X = {}
    sp, sf = R.spine()
    u = R.u60_of(sp)
    c, cf = R.card()
    c = c.merge(u, on=["stock", "date"], how="left")
    c = c[c["u60"].eq(True)].sort_values(["stock", "date"]).reset_index(drop=True)
    g = lambda k: c[k].to_numpy("float64") if k in c else np.full(len(c), np.nan)
    n = lambda m: int(np.nansum(m))
    ph = [k for k in cf if k.startswith("s84_s1_")]
    stg = [k for k in cf if k.startswith("s84_s2_")]
    P, S = np.column_stack([g(k) for k in ph]), np.column_stack([g(k) for k in stg])
    okp = np.isfinite(P).all(1)
    X["stages"] = {"rows": len(c), "known": n(okp), "phases_not_exactly_one": n(okp & (P.sum(1) != 1)), "stages_not_exactly_one": n(okp & (S.sum(1) != 1)), "phase_known_stage_not": n(okp & ~np.isfinite(S).all(1))}
    pi, si = np.where(okp, np.nan_to_num(P).argmax(1), -1), np.where(okp, np.nan_to_num(S).argmax(1), -1)
    tab = pd.crosstab(pd.Series(si[okp], name="stage"), pd.Series(pi[okp], name="phase"))
    X["stages"]["stage_by_phase"] = {stg[int(a)]: {ph[int(b)]: int(v) for b, v in row.items() if v} for a, row in tab.iterrows()}
    X["stages"]["stages_in_two_phases"] = int(((tab > 0).sum(1) > 1).sum())
    s3, s4, s5, s6 = g("s84_s3"), g("s84_s4"), g("s84_s5"), g("s84_s6")
    X["stages"].update(bars_in_stage_over_bars_in_phase=n(s3 > s4), s6_values={str(k): int(v) for k, v in zip(*np.unique(s6[np.isfinite(s6)], return_counts=True))})
    same = (c["stock"].to_numpy()[1:] == c["stock"].to_numpy()[:-1])
    cal = np.sort(sp["date"].unique())
    pos = pd.Series(np.arange(len(cal)), index=cal)
    t = c["date"].map(pos).to_numpy()
    nxt = np.r_[False, same & (t[1:] - t[:-1] == 1)]
    prev = lambda x: np.r_[np.nan, x[:-1]]
    for name, cnt, lab in (("stage", s3, si), ("phase", s4, pi)):
        m = nxt & np.isfinite(cnt) & np.isfinite(prev(cnt)) & (lab >= 0) & (np.r_[-1, lab[:-1]] >= 0)
        st = m & (lab == np.r_[-1, lab[:-1]])
        d = cnt - prev(cnt)
        X["stages"]["next_evening_same_" + name] = {"pairs": n(st), "count_up_by_one": n(st & (d == 1)), "count_same": n(st & (d == 0)), "at_the_cap": n(st & (cnt >= 250) & (d == 0)), "count_falls": n(st & (d < 0)), "count_jumps": n(st & (d > 1))}
        ch = m & (lab != np.r_[-1, lab[:-1]])
        X["stages"]["next_evening_new_" + name] = {"pairs": n(ch), "count_is_one": n(ch & (cnt == 1)), "count_is_more": n(ch & (cnt > 1))}
    r1, r2, r3 = g("r82_r1"), g("r82_r2"), g("r82_r3")
    lab = np.where(np.isfinite(r1), r1 - r2, np.nan)
    m = nxt & np.isfinite(lab) & np.isfinite(prev(lab)) & np.isfinite(r3) & np.isfinite(prev(r3))
    d = r3 - prev(r3)
    X["trend"] = {"up_and_down_together": n((r1 == 1) & (r2 == 1)), "same_state_pairs": n(m & (lab == prev(lab))), "age_up_by_one": n(m & (lab == prev(lab)) & (d == 1)), "age_same": n(m & (lab == prev(lab)) & (d == 0)),
                  "age_other": n(m & (lab == prev(lab)) & ~np.isin(d, (0, 1))), "new_state_pairs": n(m & (lab != prev(lab))), "new_state_age_one": n(m & (lab != prev(lab)) & (r3 == 1)),
                  "r8_r9_values": [float(np.nanmin(g("r82_r8"))), float(np.nanmax(g("r82_r8"))), float(np.nanmin(g("r82_r9"))), float(np.nanmax(g("r82_r9")))],
                  "r8_missing_where_r10_known": n(~np.isfinite(g("r82_r8")) & np.isfinite(g("r82_r10")))}
    X["highs"] = {"h2_over_h1": n(g("h83_h2") > g("h83_h1")), "h3_over_h2": n(g("h83_h3") > g("h83_h2")), "h5_over_h4": n(g("h83_h5") > g("h83_h4")), "h6_over_h5": n(g("h83_h6") > g("h83_h5")),
                  "h7_and_h14_not_zero": n((g("h83_h7") == 1) & (g("h83_h14") != 0)), "h8_and_h15_not_zero": n((g("h83_h8") == 1) & (g("h83_h15") != 0)), "h7_rows": n(g("h83_h7") == 1),
                  "h3_positive_h7_history": n(g("h83_h3") > 0), "h11_zero_not_h7": n((g("h83_h11") == 0) & (g("h83_h7") == 0))}
    q = g("q106_quiet")
    X["quiet"] = {k: n((g(k) == 1) & (q != 1)) for k in cf if k.startswith("q106_p")}
    X["quiet"]["quiet_rows"] = n(q == 1)
    X["quiet"]["p1_and_p2_together"] = n((g("q106_p1_volume_up") == 1) & (g("q106_p2_volume_dry") == 1))
    X["fading"] = {"dried_up_not_fading": n((g("f85_dried_up") == 1) & (g("f85_fading") != 1)), "f4a_250_with_f4b": n((g("f85_f4a") == 250) & np.isfinite(g("f85_f4b"))), "f4a_under_250_without_f4b": n((g("f85_f4a") < 250) & ~np.isfinite(g("f85_f4b"))),
                   "f1_values_at_250": n(g("f85_f1") == 250), "fading_with_f5a_over_minus_15": n((g("f85_fading") == 1) & (g("f85_f5a") > -0.15 + 1e-6)), "fading_with_f3_over_0_6": n((g("f85_fading") == 1) & (g("f85_f3") > 0.6 + 1e-6)),
                   "fading_with_f1_under_20": n((g("f85_fading") == 1) & (g("f85_f1") < 20)), "dried_with_f3_over_0_4": n((g("f85_dried_up") == 1) & (g("f85_f3") > 0.4 + 1e-6)), "dried_with_f5e_under_minus_3": n((g("f85_dried_up") == 1) & (g("f85_f5e") < -0.03 - 1e-6)),
                   "fading_rows": n(g("f85_fading") == 1), "meets_all_four_but_not_fading": n((g("f85_fading") == 0) & (g("f85_f1") >= 20) & (g("f85_f3") <= 0.6) & (g("f85_f5a") <= -0.15) & (g("f85_f5c") <= 1))}
    X["traits"] = {"split_in_365_days_but_t10_zero": n((g("days_since_rs") < 365) & (g("t10_prior_pump_or_rs") == 0)), "t10_ones": n(g("t10_prior_pump_or_rs") == 1), "t10_ones_without_a_split": n((g("t10_prior_pump_or_rs") == 1) & (g("days_since_rs") == 400)),
                   "supply_open_but_t5_zero": n((g("supply_open") == 1) & (g("t5_supply_or_varprice") == 0)), "t5_ones": n(g("t5_supply_or_varprice") == 1), "t6_ones": n(g("t6_releases_3days20") == 1),
                   "t6_one_but_under_3_reports_in_20_days": n((g("t6_releases_3days20") == 1) & (g("fo_reports20") < 3)), "t6_zero_with_5_reports": n((g("t6_releases_3days20") == 0) & (g("fo_reports20") >= 5)),
                   "t9_known": n(np.isfinite(g("t9_revenue_under_1m"))), "t9_ones": n(g("t9_revenue_under_1m") == 1), "t3_one_but_shares_turn_says_more": 0,
                   "e1_ones": n(g("s84_e1") == 1), "e1_one_without_a_split_in_365": n((g("s84_e1") == 1) & (g("days_since_rs") == 400)), "split_in_10_days_e1_zero": n((g("days_since_rs") <= 10) & (g("s84_e1") == 0)),
                   "split_in_30_days_e1_zero": n((g("days_since_rs") <= 30) & (g("s84_e1") == 0)), "e1_one_days_since_max": float(np.nanmax(np.where(g("s84_e1") == 1, np.where(g("days_since_rs") < 400, g("days_since_rs"), np.nan), np.nan))),
                   "e2_one_no_form_or_event": n((g("s84_e2") == 1) & (g("fo_prospectus90") == 0) & (g("fo_registered90") == 0) & (g("fo_shelf90") == 0) & (g("off90") == 0) & (g("reg90") == 0)), "e2_ones": n(g("s84_e2") == 1),
                   "prospectus_90_but_e2_zero": n((g("fo_prospectus90") > 0) & (g("s84_e2") == 0)), "g_classes_not_exactly_one": n(np.column_stack([g("g80_g%d" % i) for i in range(3, 9)]).sum(1) != 1)}
    del c
    w, wf = R.wave()
    w = w.merge(u, on=["stock", "date"], how="left")
    w = w[w["u60"].eq(True)]
    h = lambda k: w[k].to_numpy("float64") if k in w else np.full(len(w), np.nan)
    o = {"columns": len(wf), "thr_on_list_against_run": n((h("thr_on_list") == 1) != (h("thr_run") > 0)), "rs20_without_rs120": n((h("rs20") == 1) & (h("pt_rs120") == 0)), "up_halts5_over_20": n(h("up_halts5") > h("up_halts20")),
         "good_tonight_without_good3": n((h("nw_good_tonight") == 1) & (h("nw_good3") == 0)), "class_zero_against_any3": n((h("nw_headline_class") == 0) != (h("nw_any3") == 0)), "wave_50k_under_wave": n(h("wave_days_50k") < h("wave_days")),
         "prior_episode_against_count": n((h("pt_prior_episode120") == 1) & (h("pt_episodes250") == 0)), "hot_theme_without_theme": n((h("news_hot_theme") == 1) & (h("news_theme") == 0)),
         "rs_days_to_against_announced": n(np.nan_to_num(h("rs_days_to"), nan=-9) != np.nan_to_num(h("announced_split_days"), nan=-9)), "buyin_clock_without_list": n(np.isfinite(h("buyin_clock")) & (h("thr_on_list") == 0)),
         "halt_age_without_up_halt": n(np.isfinite(h("halt_up_first_age")) & (h("up_halts20") == 0)), "up_halt_without_age": n(~np.isfinite(h("halt_up_first_age")) & (h("up_halts20") > 0)),
         "room_shelf_positive": n(h("room_shelf") > 0), "room_resale_positive": n(h("room_resale") > 0), "room_atm_positive": n(h("room_atm") > 0), "filer_ring_between": n((h("filer_agent_ring") > 0) & (h("filer_agent_ring") < 1)),
         "short_volume_share_over_1": n(h("short_volume_share") > 1), "deadline_over_60_days_ago": n(h("deadline_days") < -60), "deadline_known": n(np.isfinite(h("deadline_days")))}
    for k in [x for x in wf if x.startswith("nw_") and x.endswith("3") and x != "nw_any3"]:
        o[k + "_without_any3"] = n((h(k) == 1) & (h("nw_any3") == 0))
    for k in [x for x in wf if x.startswith(("md_", "w_")) or x in ("junk_appetite", "mood")]:
        o[k + "_evenings_with_two_values"] = int((w.groupby("date")[k].nunique() > 1).sum())
    parts = {"c_tiny_sparks_nosale": None, "c_split_tomorrow": None}
    X["new_table"] = o
    RES["rules"] = X
    RES["wave_fingerprint_now"] = R.fingerprint(w, wf, np.ones(len(w), bool))


# ------------------------------------------------------------------ own formulas
def wilder(x, n):
    """Wilder's running mean, started with the plain mean of the first n values"""
    out = np.full(len(x), np.nan)
    if len(x) >= n:
        out[n - 1] = x[:n].mean()
        for i in range(n, len(x)):
            out[i] = (out[i - 1] * (n - 1) + x[i]) / n
    return out


def trend_again(h, l, c, i):
    """amendment 82's R1 to R7 at the traded bar i, by its words: state from the 20- and 50-bar means and the 50-bar mean of 10 bars ago, bars in the state (to 250), ADX 14, slope, stretch in average ranges, RSI 14"""
    n, out = len(c), {}
    sma = lambda k: pd.Series(c).rolling(k, min_periods=k).mean().to_numpy()
    s20, s50 = sma(20), sma(50)
    lag = np.r_[np.full(10, np.nan), s50[:-10]] if n > 10 else np.full(n, np.nan)
    ok = (np.arange(n) >= 59) & np.isfinite(s20) & np.isfinite(s50) & np.isfinite(lag)
    up = ok & (c > s20) & (c > s50) & (s20 > s50) & (s50 > lag)
    dn = ok & (c < s20) & (c < s50) & (s20 < s50) & (s50 < lag)
    st = np.where(up, 1, np.where(dn, -1, 0))
    if n >= 2:
        d = np.diff(c)
        ag, al = wilder(np.r_[np.clip(d, 0, None)], 14), wilder(np.r_[np.clip(-d, 0, None)], 14)
        if np.isfinite(ag[i - 1]) and i >= 1:
            out["r82_r7"] = 100.0 if al[i - 1] == 0 else 100 - 100 / (1 + ag[i - 1] / al[i - 1])
    if not ok[i]:
        return out
    k = 1
    while i - k >= 0 and ok[i - k] and st[i - k] == st[i] and k < 250:
        k += 1
    out["r82_r1"], out["r82_r2"], out["r82_r3"] = float(st[i] == 1), float(st[i] == -1), float(k)
    out["r82_r5"] = 100.0 * (s50[i] / lag[i] - 1) / 10
    tr = np.maximum(h[1:] - l[1:], np.maximum(np.abs(h[1:] - c[:-1]), np.abs(l[1:] - c[:-1])))
    atr = wilder(tr, 14)
    out["r82_r6"] = (c[i] - s20[i]) / atr[i - 1]
    upm, dnm = h[1:] - h[:-1], l[:-1] - l[1:]
    pdm, mdm = np.where((upm > dnm) & (upm > 0), upm, 0.0), np.where((dnm > upm) & (dnm > 0), dnm, 0.0)
    # TA-Lib sums the first 14 and then smooths the sums
    def ws(x):
        o = np.full(len(x), np.nan)
        if len(x) >= 14:
            o[13] = x[:13].sum() * (1 - 1 / 14) + x[13]                        # TA-Lib: 13 values summed, then smoothed from the 14th on
            for j in range(14, len(x)):
                o[j] = o[j - 1] - o[j - 1] / 14 + x[j]
        return o
    T_, P_, M_ = ws(tr), ws(pdm), ws(mdm)
    with np.errstate(all="ignore"):
        pdi, mdi = 100 * P_ / T_, 100 * M_ / T_
        dx = 100 * np.abs(pdi - mdi) / (pdi + mdi)
    dx = np.where(np.isfinite(dx), dx, 0.0)[13:]
    if len(dx) >= 14:
        adx = wilder(dx, 14)
        out["r82_r4"] = float(adx[-1 - (n - 1 - i)]) if n - 1 == i else float(adx[i - 1 - 13])
    return out


def quiet_again(H, L, C, V, N, t):
    """amendment 106's net at session t of one stock on the session grid (NaN: no trade), by its words"""
    out = {}
    if t < 10:
        return out
    hh, ll = H[t - 9:t + 1], L[t - 9:t + 1]
    q = bool(np.isfinite(hh).all() and np.isfinite(ll).all() and hh.max() / ll.min() - 1 <= 0.30 + 1e-9 and abs(C[t] / C[t - 3] - 1) <= 0.05 + 1e-9 and abs(C[t] / C[t - 10] - 1) <= 0.10 + 1e-9)
    if t < 52:
        return out

    def ratio(x):
        last, before = x[t - 2:t + 1], x[t - 52:t - 2]
        k = before[np.isfinite(before)]
        return np.median(last) / np.median(k) if len(k) >= 40 and np.isfinite(last).all() else np.nan
    rv, rn = ratio(V), ratio(N)
    if not np.isfinite(rv):
        return out
    d = np.diff(C[t - 10:t + 1])
    up, dn, v = d > 0, d < 0, V[t - 9:t + 1]
    p3 = bool(np.isfinite(d).all() and up.sum() >= 3 and dn.sum() >= 3 and v[up].mean() >= 1.5 * v[dn].mean())
    out.update({"q106_quiet": float(q), "q106_p1_volume_up": float(q and rv >= 1.5), "q106_p2_volume_dry": float(q and rv <= 0.5), "q106_p3_up_volume": float(q and p3), "q106_p5_trades_up": float(q and np.isfinite(rn) and rn >= 1.5)})
    return out


def compare(res, f, st, mine, tol=2e-4):
    e = res.setdefault(f, {"rows": 0, "both_known": 0, "equal": 0, "near": 0, "differ": 0, "stored_only": 0, "mine_only": 0, "both_missing": 0, "largest": 0.0, "examples": []})
    e["rows"] += 1
    a_, b_ = np.isfinite(st), mine is not None and np.isfinite(mine)
    if a_ and b_:
        e["both_known"] += 1
        d = abs(st - mine)
        if d <= tol * max(1.0, abs(st)):
            e["equal"] += 1
        else:
            e["near" if d <= 0.02 * max(1.0, abs(st)) else "differ"] += 1
            e["largest"] = max(e["largest"], float(d))
            if len(e["examples"]) < 5:
                e["examples"].append([float(st), float(mine)])
    elif a_:
        e["stored_only"] += 1
    elif b_:
        e["mine_only"] += 1
    else:
        e["both_missing"] += 1


def lines(res):
    return ["%s|rows %d|both %d|equal %d|near %d|differ %d|stored only %d|mine only %d|none %d|largest %.4g|%s" % (f, e["rows"], e["both_known"], e["equal"], e["near"], e["differ"], e["stored_only"], e["mine_only"], e["both_missing"], e["largest"],
            ";".join("%.5g/%.5g" % tuple(x) for x in e["examples"])) for f, e in res.items()]


def part_rebuildc():
    sp, sf = R.spine()
    cal_s = np.sort(sp["date"].unique())
    U = read("v11r/stage1/universe_daily.parquet", ["stock_id", "sid", "date", "sec_type", "is_dup", "spac_shell"], [("date", "<=", UNTIL), ("date", ">=", pd.Timestamp("2023-12-01"))])
    U["date"], U["stock"] = day(U["date"]), U["stock_id"].astype(str)
    pool = sp[(sp["mcap"] < 60e6) & (sp["date"] >= pd.Timestamp("2024-02-01")) & (sp["date"] <= LAST)]
    sam = pool.sample(n=320, random_state=SEED + 2).reset_index(drop=True)
    Uc = U[(U["sec_type"] == "common") & ~U["is_dup"].fillna(False).astype(bool) & ~U["spac_shell"].fillna(False).astype(bool)]
    line = Uc.drop_duplicates(["stock", "date"], keep="last").set_index(["stock", "date"])
    k = pd.MultiIndex.from_frame(sam[["stock", "date"]])
    sam["sid_use"] = pd.Series(line["sid"].reindex(k).to_numpy()).where(lambda x: x.notna(), sam["sid"]).to_numpy()
    P = read("v11r/stage1/prices_daily.parquet", ["sid", "date", "o", "h", "l", "c", "v", "n", "dv", "raw_c", "fac"], [("sid", "in", sorted(set(sam["sid_use"].dropna())))])
    P["date"] = day(P["date"])
    P = P[P["date"] <= UNTIL]
    calP = read("v11r/stage1/prices_daily.parquet", ["date", "n", "v"], [("date", ">=", pd.Timestamp("2022-01-01")), ("date", "<=", UNTIL)])
    calP["date"] = day(calP["date"])
    cnt = calP.loc[(calP["n"] > 0) & (calP["v"] > 0), "date"].value_counts()
    cal = np.sort(cnt.index[cnt >= 0.2 * cnt.median()].to_numpy())
    del calP
    S = R.split_table()
    S["sid"] = S["sid"].astype(str)
    HALF = pd.DatetimeIndex(["2023-11-24", "2024-07-03", "2024-11-29", "2024-12-24", "2025-07-03"])
    made = {}
    for r in sam.itertuples():
        t = pd.Timestamp(r.date)
        b = R.series_of(P, r.sid_use, t)
        o = {}
        if len(b["c"]) and pd.Timestamp(b["date"][-1]) == t:
            tr = (b["n"] > 0) & (b["v"] > 0)
            bt = {k_: v_[tr] for k_, v_ in b.items()}
            if tr[-1]:
                i = int(tr.sum()) - 1
                o.update(trend_again(bt["h"], bt["l"], bt["c"], i))
                h, c_, dv = bt["h"], bt["c"], bt["dv"]
                up = np.r_[np.nan, h[1:] / c_[:-1] - 1]
                w30 = np.flatnonzero(up >= 0.30)
                o["wave_days"] = float(i - w30[-1]) if len(w30) and i - w30[-1] <= 250 else np.nan
                w5 = np.flatnonzero((up >= 0.30) & (dv >= 50000))
                o["wave_days_50k"] = float(i - w5[-1]) if len(w5) and i - w5[-1] <= 250 else np.nan
                a = max(i - 249, 0)
                o["spark_conversion"] = float((np.nansum(up[a:i + 1] >= 0.30) + 1) / (np.nansum(up[a:i + 1] >= 0.10) + 4))
                if i >= 59:
                    s10, s60 = np.nansum(up[i - 9:i + 1] >= 0.10), np.nansum(up[i - 59:i + 1] >= 0.10)
                    o["spark_excess"] = float(s10 - (s60 - s10) / 5)
                o["h83_h13"] = float(c_[i] / c_[:i + 1].max() - 1)
            ti = int(np.searchsorted(cal, np.datetime64(t)))
            if ti < len(cal) and cal[ti] == np.datetime64(t) and np.isin(bt["date"], cal).all():
                ix = np.searchsorted(cal, bt["date"])
                G = {k_: np.full(len(cal), np.nan) for k_ in ("h", "l", "c", "v", "n")}
                for k_ in G:
                    G[k_][ix] = bt[k_]
                if np.isfinite(G["c"][ti]):
                    o.update(quiet_again(G["h"], G["l"], G["c"], G["v"], G["n"], ti))
            e = np.sort(S.loc[(S["sid"] == str(r.sid_use)) & (S["split_ratio"] < 1 / 1.2), "eff"].to_numpy("datetime64[ns]"))
            dts = b["date"].astype("datetime64[ns]")
            for nme, back in (("pt_rs120", 120), ("rs20", 20)):
                lo = dts[max(len(dts) - 1 - back, 0)]
                o[nme] = float(((e > lo) & (e <= np.datetime64(t))).any())
        j = int(np.searchsorted(cal_s, np.datetime64(t)))
        if j + 1 < len(cal_s):
            nx = pd.Timestamp(cal_s[j + 1])
            o["md_weekday"] = float(nx.weekday())
            o["md_half_tomorrow"] = float(nx in HALF)
            o["md_month_edge"] = float((nx.month != t.month) * 1 + ((j + 2 < len(cal_s)) and pd.Timestamp(cal_s[j + 2]).month != nx.month) * 2)
        made[r.Index] = o
    cut = (pd.DatetimeIndex(sam["date"]) + pd.Timedelta(hours=20, minutes=40)).to_numpy("datetime64[ns]")
    stocks = set(sam["stock"])

    def filings():
        F = read("v11r/stage1/records/filings.parquet", ["stock_id", "form", "available_at", "accession"])
        F = F[F["stock_id"].astype(str).isin(stocks)]
        F["available_at"] = pd.to_datetime(F["available_at"], errors="coerce")
        F["form"] = F["form"].astype(str).str.strip().str.upper()
        by = {s_: g_ for s_, g_ in F.dropna(subset=["available_at"]).groupby(F["stock_id"].astype(str))}
        for r in sam.itertuples():
            g_ = by.get(r.stock)
            if g_ is None:
                continue
            a = g_[g_["available_at"] <= cut[r.Index]]
            made[r.Index]["new_5pct_holder90"] = float((a["form"].isin(["SC 13D", "SC 13G", "SCHEDULE 13D", "SCHEDULE 13G"]) & (a["available_at"] > cut[r.Index] - np.timedelta64(90, "D"))).sum() > 0)
            jj = int(np.searchsorted(cal_s, np.datetime64(pd.Timestamp(r.date))))
            lo = np.datetime64(pd.Timestamp(cal_s[max(jj - 120, 0)]) + pd.Timedelta(hours=20, minutes=40))
            made[r.Index]["pt_registration120"] = float((a["form"].str.replace("/A", "").isin(["S-1", "F-1", "S-3", "F-3", "S-3ASR", "F-3ASR", "S-1MEF", "EFFECT"]) & (a["available_at"] > lo)).sum() > 0)
    guard("rebuildc_filings", filings)

    def events():
        E = read("v11r/stage2/events.parquet", ["stock_id", "type", "available_at", "ts_quality"])
        E = E[E["stock_id"].astype(str).isin(stocks) & E["type"].isin(["buyback", "cluster_buy"])]
        E["available_at"] = pd.to_datetime(E["available_at"], errors="coerce")
        for r in sam.itertuples():
            a = E[(E["stock_id"].astype(str) == r.stock) & (E["available_at"] <= cut[r.Index])]
            made[r.Index]["buyback_open"] = float(((a["type"] == "buyback") & (a["available_at"] > cut[r.Index] - np.timedelta64(365, "D"))).any())
            made[r.Index]["cluster_buy90"] = float(((a["type"] == "cluster_buy") & (a["available_at"] > cut[r.Index] - np.timedelta64(90, "D"))).any())
    guard("rebuildc_events", events)

    def shortvol():
        V = read("v11r/stage1/records/short_volume.parquet", ["stock_id", "available_at", "short_volume", "finra_total_volume", "date"], [("stock_id", "in", sorted(stocks))])
        V["available_at"] = pd.to_datetime(V["available_at"], errors="coerce")
        V = V.dropna(subset=["available_at"]).sort_values("available_at")
        by = {s_: g_ for s_, g_ in V.groupby(V["stock_id"].astype(str))}
        for r in sam.itertuples():
            g_ = by.get(r.stock)
            if g_ is None:
                continue
            a = g_[g_["available_at"] <= cut[r.Index]]
            if len(a) and (cut[r.Index] - a["available_at"].iloc[-1].to_datetime64()) / np.timedelta64(1, "D") <= 6:
                last = a[a["available_at"] == a["available_at"].iloc[-1]]
                tot = float(last["finra_total_volume"].sum())
                if tot > 0:
                    made[r.Index]["short_volume_share"] = 100.0 * float(last["short_volume"].sum()) / tot
    guard("rebuildc_shortvol", shortvol)
    c, cf = R.card()
    ck = c.set_index(["stock", "date"])
    w, wf = R.wave()
    wk = w.set_index(["stock", "date"])
    res = {}
    for idx, o in made.items():
        r = sam.loc[idx]
        key = (r["stock"], r["date"])
        for f, mine in o.items():
            src_ = ck if f in cf else (wk if f in wf else None)
            if src_ is None or key not in src_.index:
                continue
            compare(res, f, float(src_.loc[key, f]), mine)
    RES["rebuild3"] = lines(res)


# ------------------------------------------------------------------ five-minute bars
def bars_month(m):
    parts = []
    for k in (pd.Period(m, "M"), pd.Period(m, "M") + 1):
        for folder in ("intraday5m", "intraday5m_fill"):
            try:
                x = read("full_real/%s/%s.parquet" % (folder, k), ["stock_id", "symbol", "ts", "h", "c", "v", "vw"])
            except Exception:
                continue
            ts = pd.to_datetime(x["ts"])
            if getattr(ts.dt, "tz", None) is not None:
                ts = ts.dt.tz_convert("America/New_York").dt.tz_localize(None)
            x["ts"] = ts
            parts.append(x[(x["ts"] >= pd.Period(m, "M").start_time) & (x["ts"] < (pd.Period(m, "M") + 1).start_time)])
    b = pd.concat(parts, ignore_index=True)
    b["stock"], b["date"] = b["stock_id"].astype(str), b["ts"].dt.normalize()
    b = b.drop_duplicates(["stock", "symbol", "ts"])
    nb = b.groupby(["stock", "date", "symbol"]).size().rename("nb").reset_index().sort_values(["stock", "date", "nb", "symbol"], ascending=[True, True, False, True]).drop_duplicates(["stock", "date"])
    b = b.merge(nb[["stock", "date", "symbol"]], on=["stock", "date", "symbol"])
    b["minute"] = b["ts"].dt.hour * 60 + b["ts"].dt.minute
    return b


def part_bars():
    X = {}
    sp, sf = R.spine()
    HALF = pd.DatetimeIndex(["2024-07-03", "2024-11-29", "2024-12-24"])
    cal = np.sort(sp["date"].unique())
    pos = pd.Series(np.arange(len(cal)), index=cal)
    # sparks10 and spark_ago from the stored table of sparks, on every row
    def from_sparks():
        K = keyed_sparks()
        t = sp["date"].map(pos).to_numpy()
        names = pd.Index(sp["stock"].unique())
        M = np.zeros((len(names), len(cal) + 1), bool)
        ks, kt = names.get_indexer(K["stock"]), K["date"].map(pos).to_numpy("float64")
        ok = (ks >= 0) & np.isfinite(kt)
        M[ks[ok], kt[ok].astype(int)] = True
        s = names.get_indexer(sp["stock"])
        many, ago = np.zeros(len(sp)), np.full(len(sp), np.nan)
        for j in range(10, 0, -1):
            x = M[s, np.maximum(t - j + 1, 0)] & (t - j + 1 >= 0)
            many += x
            ago[x] = j
        a, b_ = sp["sparks10"].to_numpy("float64"), sp["spark_ago"].to_numpy("float64")
        k = np.isfinite(a)
        X["sparks_from_the_stored_table"] = {"rows_known": int(k.sum()), "count_equal": int((a[k] == many[k]).sum()), "count_stored_lower": int((a[k] < many[k]).sum()), "count_stored_higher": int((a[k] > many[k]).sum()),
                                             "age_equal": int((np.nan_to_num(b_[k], nan=-1) == np.nan_to_num(ago[k], nan=-1)).sum()), "sparks_in_table": int(len(K)), "today_counts": int(((M[s, t]) & k & (b_ == 1)).sum()), "today_spark_rows": int((M[s, t] & k).sum())}

    def keyed_sparks():
        K = read("feature_gate_v1/sparks.parquet")
        K["stock"], K["date"] = K["stock"].astype(str), day(K["date"])
        return K[K["date"] <= UNTIL]
    guard("bars_sparks_table", from_sparks)
    for m in ("2024-11", "2025-03"):
        def one(m=m):
            b = bars_month(m)
            o = {"bars": int(len(b)), "by_hour_share": {str(int(k)): round(float(v), 4) for k, v in (b["minute"] // 60).value_counts(normalize=True).sort_index().items()}, "zero_volume_bars": int((b["v"] <= 0).sum())}
            b = b[b["v"] > 0]
            end = np.where(b["date"].isin(HALF), 780, 960)
            eve = b[(b["minute"] >= end + 5) & (b["minute"] < 1200)].sort_values(["stock", "ts"])
            last = eve.groupby(["stock", "date"])["c"].last()
            r = sp[(sp["date"].dt.to_period("M").astype(str) == m) & (sp["mcap"] < 60e6)]
            mine = last.reindex(pd.MultiIndex.from_frame(r[["stock", "date"]])).to_numpy("float64") / r["close"].to_numpy("float64") - 1
            st = r["eve_move"].to_numpy("float64")
            a_, b_ = np.isfinite(st), np.isfinite(mine)
            eq = a_ & b_ & (np.abs(st - mine) <= 2e-4 * np.maximum(1, np.abs(st)))
            o["eve_move"] = {"rows": int(len(r)), "both_known": int((a_ & b_).sum()), "equal": int(eq.sum()), "differ": int((a_ & b_ & ~eq).sum()), "differ_by_over_5_points": int((a_ & b_ & (np.abs(st - mine) > 0.05)).sum()), "stored_only": int((a_ & ~b_).sum()),
                             "mine_only": int((~a_ & b_).sum()), "none": int((~a_ & ~b_).sum())}
            byd = pd.DataFrame({"date": r["date"].to_numpy(), "eq": eq, "both": a_ & b_, "mo": ~a_ & b_}).groupby("date").sum()
            o["eve_move"]["worst_days_mine_only"] = sorted([int(x) for x in byd["mo"].to_numpy()])[-3:]
            o["eve_move"]["half_session"] = {str(d.date()): [int(byd.loc[d, "both"]), int(byd.loc[d, "eq"]), int(byd.loc[d, "mo"])] for d in HALF if d in byd.index}
            o["eve_move"]["first_week"] = [[int(v) for v in byd.iloc[k][["both", "eq", "mo"]]] for k in range(min(8, len(byd)))]
            # a spark of session d: a bar from the evening of the session before to 20:00 of d stands 10% over the close of the session before
            t = b["date"].map(pos).to_numpy("float64")
            owner = np.where(b["minute"].to_numpy() >= end + 5, t + 1, t)                                 # an evening bar belongs to the next session
            hi = pd.DataFrame({"stock": b["stock"].to_numpy(), "w": owner, "h": b["h"].to_numpy("float64"), "usd": (b["v"] * b["vw"]).to_numpy("float64")}).dropna(subset=["w"])
            hi = hi[hi["w"] < len(cal)]
            gmax = hi.groupby(["stock", "w"])["h"].max()
            nbar = hi.assign(x=1).groupby(["stock", "w"])["x"].sum()
            closes = sp.set_index(["stock", "date"])["close"]
            idx = gmax.index
            wd = pd.DatetimeIndex(cal[idx.get_level_values(1).astype(int)])
            pd_ = pd.DatetimeIndex(cal[np.maximum(idx.get_level_values(1).astype(int) - 1, 0)])
            prev = closes.reindex(pd.MultiIndex.from_arrays([idx.get_level_values(0), pd_])).to_numpy("float64")
            mine_s = np.rint(gmax.to_numpy() * 1e4) * 100 >= np.rint(prev * 1e4) * 110
            inm = (wd.to_period("M").astype(str) == m) & (wd.day > 3) & np.isfinite(prev)
            K = keyed_sparks()
            stored = pd.MultiIndex.from_arrays([idx.get_level_values(0), wd]).isin(pd.MultiIndex.from_frame(K[["stock", "date"]]))
            S = R.split_table()
            own = sp.drop_duplicates("stock").set_index("stock")["sid"].astype(str)
            sids = own.reindex(idx.get_level_values(0)).to_numpy()
            spl = pd.MultiIndex.from_arrays([sids, wd]).isin(pd.MultiIndex.from_arrays([S["sid"].astype(str), pd.DatetimeIndex(S["eff"])]))
            inm &= ~spl
            o["sparks"] = {"stock_sessions": int(inm.sum()), "both": int((inm & mine_s & stored).sum()), "stored_only": int((inm & ~mine_s & stored).sum()), "mine_only": int((inm & mine_s & ~stored).sum()), "neither": int((inm & ~mine_s & ~stored).sum()),
                           "mine_only_with_one_or_two_bars": int((inm & mine_s & ~stored & (nbar.to_numpy() <= 2)).sum())}
            return o
        X[m] = guard("bars_" + m, one)
    RES["bars"] = X


# ------------------------------------------------------------------ the live twins
def part_live():
    X = {}
    T = {}
    for k in ("alpaca", "archive", "base"):
        p = "new_model_live_v1/parity/%s.parquet" % k
        cols = R.cols_of(p)
        X[k + "_columns"] = cols
        if k != "base":
            dc = next((c for c in ("date", "night", "evening") if c in cols), None)
            got = None
            for lim in (UNTIL, str(UNTIL.date()), UNTIL.date()):
                try:
                    got = read(p, filters=[(dc, "<=", lim)])                    # no later row leaves the file
                    break
                except Exception:
                    continue
            if got is None:
                X["not_read"] = "no date column that can be cut at 30 June 2025"
                RES["live"] = X
                return
            T[k] = got
    a, b = T["alpaca"], T["archive"]
    keys = [c for c in ("stock", "stock_id", "sid", "date", "night", "evening") if c in a and c in b]
    X["keys"] = keys
    dcol = next((c for c in ("date", "night", "evening") if c in keys), None)
    if dcol:
        for d in (a, b):
            d[dcol] = day(d[dcol])
        X["evenings"] = {"alpaca": [str(a[dcol].min().date()), str(a[dcol].max().date()), int(a[dcol].nunique())], "archive": [str(b[dcol].min().date()), str(b[dcol].max().date()), int(b[dcol].nunique())]}
        a, b = a[a[dcol] <= UNTIL], b[b[dcol] <= UNTIL]
    X["rows"] = {"alpaca": int(len(a)), "archive": int(len(b))}
    if keys and len(a) and len(b):
        a, b = (d.drop(columns=[c for c in d.columns if c.startswith("_")]).drop_duplicates(keys) for d in (a, b))
        j = a.merge(b, on=keys, how="outer", suffixes=("_live", "_file"), indicator="both_")
        X["rows"].update({str(k): int(v) for k, v in j["both_"].value_counts().items()})
        both = j[j["both_"] == "both"]
        out = {}
        for c in [c for c in a.columns if c not in keys and c in b.columns and not R.BAD_NAME(c)]:
            x, y = pd.to_numeric(both[c + "_live"], errors="coerce").to_numpy("float64"), pd.to_numeric(both[c + "_file"], errors="coerce").to_numpy("float64")
            k = np.isfinite(x) & np.isfinite(y)
            if not (np.isfinite(x).any() or np.isfinite(y).any()):
                continue
            d = np.abs(x - y)
            out[c] = {"both_known": int(k.sum()), "equal": int((k & (d <= 2e-4 * np.maximum(1, np.abs(y)))).sum()), "differ_by_over_2_per_cent": int((k & (d > 0.02 * np.maximum(1, np.abs(y)))).sum()), "live_only": int((np.isfinite(x) & ~np.isfinite(y)).sum()),
                      "file_only": int((~np.isfinite(x) & np.isfinite(y)).sum()), "largest": float(np.nanmax(np.where(k, d, np.nan))) if k.any() else None, "median_live": float(np.nanmedian(x)) if np.isfinite(x).any() else None,
                      "median_file": float(np.nanmedian(y)) if np.isfinite(y).any() else None}
        X["inputs"] = out
    RES["live"] = X


# ------------------------------------------------------------------ the exam window: the same fingerprints, month by month, from January 2022
def part_exam():
    X = {}
    P = read("v11r/stage1/prices_daily.parquet", ["sid", "date", "h", "l", "c", "v", "n", "dv"], [("date", "<=", UNTIL)])
    P["date"] = day(P["date"])
    P = P.sort_values(["sid", "date"]).reset_index(drop=True)
    g = P.groupby("sid", sort=False)
    pc = g["c"].shift(1)
    tr = ((P["n"] > 0) & (P["v"] > 0)).astype("float32")
    P["ret1"] = (P["c"] / pc - 1).astype("float32")
    P["rng"] = ((P["h"] - P["l"]) / pc).astype("float32")
    run = (((P["h"] / pc - 1) >= 0.3) & (P["dv"] >= 50000)).astype("float32")
    big = (((P["h"] / pc - 1) >= 0.15) & (P["dv"] >= 50000)).astype("float32")
    roll = lambda s, w, f, mp: getattr(s.groupby(P["sid"], sort=False).rolling(w, min_periods=mp), f)().reset_index(level=0, drop=True).sort_index().astype("float32")
    P["runner_c20"], P["runner_c250"], P["big_c20"] = roll(run, 20, "sum", 1), roll(run, 250, "sum", 1), roll(big, 20, "sum", 1)
    P["hist_n"] = np.minimum(tr.groupby(P["sid"], sort=False).cumsum(), 250).astype("float32")
    P["zero20"] = 1 - roll(tr, 20, "mean", 5)
    P["vol20d"] = roll(P["ret1"], 20, "std", 10)
    P["relvol"] = (P["v"] / roll(g["v"].shift(1), 20, "median", 5).replace(0, np.nan)).astype("float32")
    P["off_high"] = (P["c"] / roll(P["h"], 252, "max", 20)).astype("float32")
    for k in (20, 60):
        P["ret%d" % k] = (P["c"] / g["c"].shift(k) - 1).astype("float32")
    P["lndv0"] = np.log1p(P["dv"]).astype("float32")
    P["rows_before"] = g.cumcount().astype("float32")
    feats = ["ret1", "rng", "runner_c20", "runner_c250", "big_c20", "hist_n", "zero20", "vol20d", "relvol", "off_high", "ret20", "ret60", "lndv0", "rows_before"]
    P = P[P["date"] >= pd.Timestamp("2022-01-01")][["sid", "date"] + feats]
    U = read("v11r/stage1/universe_daily.parquet", ["stock_id", "sid", "date", "cik", "close", "shares", "mcap", "shares_age", "sec_type", "is_dup", "spac_shell", "member"], [("date", ">=", pd.Timestamp("2022-01-01")), ("date", "<=", UNTIL)])
    U["date"] = day(U["date"])
    U = U[(U["sec_type"] == "common") & ~U["is_dup"].fillna(False).astype(bool) & ~U["spac_shell"].fillna(False).astype(bool) & (U["member"].astype(str) == "in") & ~(U["mcap"] >= 3e8)]
    U = U.drop_duplicates(["stock_id", "date"], keep="last")
    D = U.merge(P, on=["sid", "date"], how="left")
    del P
    D["month"] = D["date"].dt.to_period("M").astype(str)
    D["u60"] = D["mcap"] < 60e6
    X["rows"] = {m: [int(len(x)), int(x["stock_id"].nunique()), int(x["u60"].sum()), round(float(x["mcap"].isna().mean()), 4), round(float(x["ret1"].isna().mean()), 4), float(x["shares_age"].median())] for m, x in D.groupby("month")}
    d6 = D[D["u60"]]
    out = {}
    for f in feats:
        gm = d6.groupby("month")[f]
        q = gm.quantile([0.1, 0.5, 0.9]).unstack()
        out[f] = {m: [round(float(gm.apply(lambda s: s.isna().mean())[m]), 4), round(float(gm.apply(lambda s: (s == 0).mean())[m]), 4)] + [float("%.4g" % v) if np.isfinite(v) else None for v in q.loc[m]] for m in q.index}
    out["hist_under_250"] = d6.assign(x=d6["hist_n"] < 250).groupby("month")["x"].mean().round(4).to_dict()
    out["no_runner_in_250"] = d6.assign(x=d6["runner_c250"] == 0).groupby("month")["x"].mean().round(4).to_dict()
    X["under_60M_by_month"] = out
    keys = d6[["stock_id", "cik", "date", "month"]].assign(stock_id=d6["stock_id"].astype(str)).sort_values("date").reset_index(drop=True)
    keys["date"] = keys["date"].astype("datetime64[ns]")
    keys["cut"] = (keys["date"] + pd.Timedelta(hours=20, minutes=40)).astype("datetime64[ns]")

    def cover(name, path, col, days, flt=None, by="stock_id", extra=None):
        def f():
            E = read(path, [by, col] + (extra or []))
            if flt is not None:
                E = flt(E)
            E[col] = pd.to_datetime(E[col], errors="coerce").astype("datetime64[ns]")
            E = E.dropna(subset=[by, col])
            E[by] = E[by].astype(str) if by == "stock_id" else pd.to_numeric(E[by], errors="coerce")
            E = E.dropna(subset=[by]).sort_values(col)[[by, col]].rename(columns={col: "t"})
            k = keys if by == "stock_id" else keys.assign(cik=pd.to_numeric(keys["cik"], errors="coerce")).dropna(subset=["cik"])
            left = "cut" if col != "usable_from" else "date"
            j = pd.merge_asof(k.sort_values(left), E, left_on=left, right_on="t", by=by, direction="backward", tolerance=pd.Timedelta(days=days))
            X.setdefault("covered_by_month", {})[name] = j.assign(x=j["t"].notna()).groupby("month")["x"].mean().round(4).to_dict()
        guard("exam_" + name, f)
    cover("short_interest_line_in_45_days", "v11r/stage1/records/short_interest.parquet", "available_at", 45)
    cover("any_filing_in_365_days", "v11r/stage1/records/filings.parquet", "available_at", 365)
    cover("filing_with_exact_minute_in_365_days", "v11r/stage1/records/filings.parquet", "available_at", 365, flt=lambda E: E[E["ts_quality"].astype(str) == "exact"], extra=["ts_quality"])
    cover("event_in_365_days", "v11r/stage2/events.parquet", "available_at", 365)
    cover("event_with_exact_minute_in_365_days", "v11r/stage2/events.parquet", "available_at", 365, flt=lambda E: E[E["ts_quality"].astype(str).isin(["exact", "newswire"])], extra=["ts_quality"])
    cover("release_in_365_days", "v11r/stage1/records/releases.parquet", "available_at", 365)
    cover("halt_in_365_days", "v11r/stage1/records/halts.parquet", "available_at", 365)
    cover("form144_in_365_days", "v11r/stage1/records/form144.parquet", "available_at", 365)
    cover("insider_filing_in_365_days", "v11r/stage1/records/insider.parquet", "available_at", 365)
    cover("short_volume_in_6_days", "v11r/stage1/records/short_volume.parquet", "available_at", 6)
    cover("threshold_record_in_365_days", "v11r/stage1/records/threshold.parquet", "available_at", 365)
    cover("fails_record_in_60_days", "v11r/stage1/records/ftd.parquet", "available_at", 60)
    cover("balance_sheet_in_550_days", "v11r/stage1/fin_facts.parquet", "usable_from", 550, by="cik")
    cover("cash_report_in_450_days", "v11r/stage1/fin_quarterly.parquet", "usable_from", 450, by="cik")

    def flo():
        F5 = read("v11c/stage5/scores_daily.parquet", ["stock_id", "date", "float", "float_basis"], [("date", "<=", UNTIL), ("date", ">=", pd.Timestamp("2022-01-01"))])
        F5["date"], F5["stock_id"] = pd.to_datetime(day(F5["date"])).astype("datetime64[ns]"), F5["stock_id"].astype(str)
        j = keys.merge(F5, on=["stock_id", "date"], how="left")
        X["covered_by_month"]["stage5_row"] = j.assign(x=j["float_basis"].notna()).groupby("month")["x"].mean().round(4).to_dict()
        X["covered_by_month"]["float_estimate"] = j.assign(x=j["float_basis"].isin(["estimated", "cover-page estimate"]) & j["float"].notna()).groupby("month")["x"].mean().round(4).to_dict()
    guard("exam_float", flo)

    def pool():
        Q = read("sandbox_backup_2026-11-10/v11c_local/lab/s4/daily_features.parquet", ["stock_id", "date"], [("date", "<=", UNTIL)])
        Q["date"], Q["stock_id"] = pd.to_datetime(day(Q["date"])).astype("datetime64[ns]"), Q["stock_id"].astype(str)
        X["night_pool_file"] = {"first": str(Q["date"].min().date()), "last": str(Q["date"].max().date())}
        j = keys.merge(Q.assign(x=True), on=["stock_id", "date"], how="left")
        X["covered_by_month"]["night_pool_row"] = j.assign(x=j["x"].eq(True)).groupby("month")["x"].mean().round(4).to_dict()
    guard("exam_pool", pool)

    def bars5():
        o = {}
        for m in pd.period_range("2022-01", "2025-06", freq="M"):
            n = 0
            for folder in ("intraday5m", "intraday5m_fill"):
                try:
                    import pyarrow.parquet as pq
                    n += pq.ParquetFile(R.get("full_real/%s/%s.parquet" % (folder, m))).metadata.num_rows
                except Exception:
                    pass
                finally:
                    import os
                    q = os.path.join(R.ROOT, "full_real/%s/%s.parquet" % (folder, m))
                    if os.path.exists(q):
                        os.remove(q)
            o[str(m)] = int(n)
        X["five_minute_bars_by_month"] = o
    guard("exam_bars", bars5)
    RES["exam"] = X
    L = ["month|rows|stocks|u60|mcap missing|no price row|share age"] + ["%s|%s" % (m, "|".join(str(x) for x in v)) for m, v in X["rows"].items()]
    L.append("feature by month under $60M: missing, zero, p10, p50, p90")
    pick = [m for m in sorted(X["rows"]) if m[5:] in ("01", "04", "07", "10") or m in ("2022-05", "2022-06", "2023-08", "2023-09", "2023-11", "2023-12")]
    for f, v in out.items():
        L.append(f + "|" + "|".join("%s:%s" % (m, v.get(m)) for m in pick))
    for f, v in X.get("covered_by_month", {}).items():
        L.append("covered " + f + "|" + "|".join("%s:%s" % (m, v.get(m)) for m in pick))
    if "five_minute_bars_by_month" in X:
        L.append("five-minute bars|" + "|".join("%s:%s" % (m, X["five_minute_bars_by_month"].get(m)) for m in pick))
    RES["digest_exam"] = L


def odd_mask(day_id, h, usd, fallback):
    """the lab's odd print by its words: the day's highest bar, alone (1.2 times the next highest of the day, or the day's close when it is the only bar) and with under $2,500; taken out and looked again, three times"""
    odd = np.zeros(len(h), bool)
    order = np.argsort(day_id, kind="stable")
    cut = np.flatnonzero(np.r_[True, day_id[order][1:] != day_id[order][:-1], True])
    for a_, b_ in zip(cut[:-1], cut[1:]):
        ix = order[a_:b_]
        for _ in range(3):
            live = ix[~odd[ix]]
            if not len(live):
                break
            top = live[np.argmax(h[live])]
            rest = live[live != top]
            second = h[rest].max() if len(rest) else fallback[top]
            if usd[top] < 2500 and np.isfinite(second) and h[top] >= 1.2 * second * (1 - 1e-12):
                odd[top] = True
            else:
                break
    return odd


def part_touch():
    """touch_ago and cooled of the new model, like for like. A touch belongs to a ROW: a Night row (price = the 16:00 close, window = the five sessions after) or a Day row (price = the last print before 9:25,
    window = that day and four more). It is complete with the bar in which a high has stood 30% over the row's price and $10,000 have traded in bars whose mean price stood there. touch_ago at the evening of
    session n = n + 1 less the session of the newest completion up to 20:40; over 20: none"""
    X = {}
    sp, sf = R.spine()
    cal = np.sort(sp["date"].unique())
    pos = pd.Series(np.arange(len(cal)), index=cal)
    sp["t"] = sp["date"].map(pos).to_numpy()
    names = pd.Index(sp["stock"].unique())
    s_i = names.get_indexer(sp["stock"])
    n_c = len(cal)
    has = np.zeros((len(names), n_c + 2), bool)
    has[s_i, sp["t"].to_numpy()] = True
    # ---- cooled, on every row, from the stored touch age and the stored table of sparks
    K = read("feature_gate_v1/sparks.parquet")
    K["stock"], K["date"] = K["stock"].astype(str), day(K["date"])
    K = K[K["date"] <= UNTIL]
    spark = np.zeros((len(names), n_c + 2), bool)
    ks, kt = names.get_indexer(K["stock"]), K["date"].map(pos).to_numpy("float64")
    ok = (ks >= 0) & np.isfinite(kt)
    spark[ks[ok], kt[ok].astype(int)] = True
    rowb = np.concatenate([np.zeros((len(names), 1), bool), has[:, :-1]], 1)                # a Night row the evening before session x
    quiet = rowb & ~spark
    row5 = np.concatenate([np.zeros((len(names), 5), bool), has[:, :-5]], 1)                # a row whose window ends with session x
    out = {}
    ta, co, t = sp["touch_ago"].to_numpy("float64"), sp["cooled"].to_numpy("float64"), sp["t"].to_numpy()
    k = np.isfinite(ta)
    for name, Qm in (("a quiet session between", quiet), ("a quiet session between, its five-session window ended", quiet & row5)):
        cs = np.concatenate([np.zeros((len(names), 1), int), np.cumsum(Qm, 1)], 1)           # cs[s, c] = quiet sessions before session c
        p = (t + 1 - np.nan_to_num(ta, nan=1)).astype(int)                                  # the session of the touch
        mine = (cs[s_i, t + 1] - cs[s_i, np.minimum(p + 1, t + 1)]) > 0
        out[name] = {"rows_with_a_touch_age": int(k.sum()), "equal": int((k & (mine == (co == 1))).sum()), "stored_cooled_mine_not": int((k & (co == 1) & ~mine).sum()), "mine_cooled_stored_not": int((k & (co == 0) & mine).sum())}
    X["cooled_from_stored_parts"] = out
    X["cooled_form"] = {"touch_today_and_cooled": int(((ta == 1) & (co == 1)).sum()), "touch_today": int((ta == 1).sum()), "cooled_share_by_age": {str(int(a_)): round(float(co[ta == a_].mean()), 4) for a_ in range(1, 21) if (ta == a_).any()}}
    # ---- touch_ago from the raw five-minute bars
    months = ("2025-02", "2025-03")
    b = pd.concat([bars_month(m) for m in months], ignore_index=True)
    b = b[(b["v"] > 0) & (b["minute"] >= 240) & (b["minute"] < 1200)]
    b["t"] = b["date"].map(pos).to_numpy("float64")
    b = b[b["t"].notna()]
    b["t"] = b["t"].astype(int)
    first_t, last_t = int(b["t"].min()), int(b["t"].max())
    S = R.split_table()
    own = sp.drop_duplicates("stock").set_index("stock")["sid"].astype(str)
    hot = set(S.loc[(S["eff"] >= pd.Timestamp("2025-01-15")) & (S["eff"] <= pd.Timestamp("2025-04-10")), "sid"].astype(str))
    closes = np.full((len(names), n_c + 2), np.nan)
    closes[s_i, sp["t"].to_numpy()] = sp["close"].to_numpy("float64")
    HALFD = set()
    b = b.sort_values(["stock", "ts"]).reset_index(drop=True)
    b["usd"] = b["v"] * b["vw"]
    nights = np.arange(first_t + 26, last_t + 1)
    res = {v: {"rows": 0, "both_equal": 0, "both_differ": 0, "stored_only": 0, "mine_only": 0, "neither": 0, "difference": {}} for v in ("night_and_day_rows", "night_rows_only", "no_dollar_rule", "no_odd_print_rule")}
    skipped, done = 0, 0
    tmin = (b["ts"].to_numpy("datetime64[m]") - np.datetime64("2024-01-01T00:00", "m")).astype("int64")
    T0 = ((cal.astype("datetime64[m]") - np.datetime64("2024-01-01T00:00", "m")).astype("int64"))
    grp = b.groupby("stock", sort=False).indices
    u6 = np.zeros((len(names), n_c + 2), bool)
    u6[s_i, sp["t"].to_numpy()] = (sp["mcap"] < 60e6).to_numpy()
    stored = np.full((len(names), n_c + 2), np.nan)
    stored[s_i, sp["t"].to_numpy()] = ta
    hc_all, vw_all, usd_all, c_all, ses_all, min_all = (np.rint(b["h"].to_numpy("float64") * 1e4), np.rint(b["vw"].to_numpy("float64") * 1e4), b["usd"].to_numpy("float64"), b["c"].to_numpy("float64"), b["t"].to_numpy(), b["minute"].to_numpy())
    for stock, ix in grp.items():
        si = names.get_indexer([stock])[0]
        if si < 0 or not u6[si, nights].any():
            continue
        if own.get(stock) in hot:
            skipped += 1
            continue
        done += 1
        h, vw, usd, c, ses, mi, tm = hc_all[ix], vw_all[ix], usd_all[ix], c_all[ix], ses_all[ix], min_all[ix], tmin[ix]
        fb = closes[si, ses]
        with np.errstate(all="ignore"):
            reg = (mi >= 570) & (mi < 960)
            lastreg = pd.Series(np.where(reg, c, np.nan)).groupby(ses).transform("last").to_numpy()
            other = np.abs(np.log(lastreg / fb)) > np.log(1.5)
        odd = odd_mask(ses, h / 1e4, usd, np.where(np.isfinite(fb), fb, c))
        known = {v: [] for v in res}
        for j in range(first_t, last_t + 1):
            for kind in ("night", "day"):
                if kind == "night":
                    if not has[si, j] or not closes[si, j] > 0:
                        continue
                    price, w = closes[si, j], (ses >= j + 1) & (ses <= j + 5)
                else:
                    if j < 1 or not has[si, j - 1]:
                        continue
                    e = (ses == j) & (mi < 565) & ~odd & ~other
                    price = c[e][-1] if e.any() else closes[si, j - 1]
                    if not price > 0:
                        continue
                    w = (ses >= j) & (ses <= j + 4) & ~((ses == j) & (mi < 565))
                line = np.round(np.rint(price * 1e4) * 130, 6)
                for v in res:
                    if v == "night_rows_only" and kind == "day":
                        continue
                    g = w & ~other & (~odd if v != "no_odd_print_rule" else True)
                    top = 100 * h[g] >= line
                    if not top.any():
                        continue
                    money = np.cumsum(np.where(100 * vw[g] >= line, usd[g], 0.0))
                    sure = np.maximum.accumulate(top) & ((money >= 10000) if v != "no_dollar_rule" else True)
                    if sure.any():
                        known[v].append(tm[g][sure.argmax()] + 5)
        for v in res:
            kt_ = np.sort(np.array(known[v], "int64"))
            for n_ in nights:
                if not u6[si, n_]:
                    continue
                cutm = T0[n_] + 20 * 60 + 40
                i = np.searchsorted(kt_, cutm, "right") - 1
                mine = np.nan
                if i >= 0:
                    ago = n_ + 1 - (np.searchsorted(T0, kt_[i], "right") - 1)
                    mine = float(ago) if ago <= 20 else np.nan
                st = stored[si, n_]
                e = res[v]
                e["rows"] += 1
                if np.isfinite(st) and np.isfinite(mine):
                    if st == mine:
                        e["both_equal"] += 1
                    else:
                        e["both_differ"] += 1
                        d = str(int(mine - st))
                        e["difference"][d] = e["difference"].get(d, 0) + 1
                elif np.isfinite(st):
                    e["stored_only"] += 1
                elif np.isfinite(mine):
                    e["mine_only"] += 1
                else:
                    e["neither"] += 1
    X["touch_ago_from_raw_bars"] = {"evenings": [str(pd.Timestamp(cal[nights[0]]).date()), str(pd.Timestamp(cal[nights[-1]]).date()), int(len(nights))], "stocks": done, "stocks_left_out_for_a_split_nearby": skipped, "readings": res}
    RES["touch"] = X


def part_rest():
    """what the second auditor left open, and the three points on which we differ"""
    X = {}
    sp, sf = R.spine()
    cal = np.sort(sp["date"].unique())
    pos = pd.Series(np.arange(len(cal)), index=cal)
    w, wf = R.wave()
    w = w.merge(sp[["stock", "date", "mcap", "close", "ret5", "ret1", "sess_since_run", "sid"]], on=["stock", "date"], how="left").sort_values(["stock", "date"]).reset_index(drop=True)
    X["new_table_columns"] = len(wf)

    def clocks():
        o = {}
        same = np.r_[False, (w["stock"].to_numpy()[1:] == w["stock"].to_numpy()[:-1])]
        gap = np.r_[np.nan, (w["date"].to_numpy()[1:] - w["date"].to_numpy()[:-1]) / np.timedelta64(1, "D")]
        for f in [x for x in ("deadline_days", "sec_deadline_days", "exp_report_days", "rs_vote_days", "ev_meeting_vote", "ev_fda_date", "rs_days_to", "rs_days_since", "supply_waiting_days", "pt_ipo_age") if x in w]:
            v = w[f].to_numpy("float64")
            d = v - np.r_[np.nan, v[:-1]]
            m = same & np.isfinite(d)
            sign = 1 if f in ("rs_days_since", "supply_waiting_days", "pt_ipo_age") else -1
            o[f] = {"known": int(np.isfinite(v).sum()), "pairs_of_next_evenings": int(m.sum()), "moves_by_the_calendar_days": int((m & (d == sign * gap)).sum()), "stands_still": int((m & (d == 0)).sum()),
                    "jumps": int((m & (d != sign * gap) & (d != 0)).sum()), "appears": int((same & np.isfinite(v) & ~np.isfinite(np.r_[np.nan, v[:-1]])).sum()), "ends": int((same & ~np.isfinite(v) & np.isfinite(np.r_[np.nan, v[:-1]])).sum()),
                    "min": float(np.nanmin(v)) if np.isfinite(v).any() else None, "max": float(np.nanmax(v)) if np.isfinite(v).any() else None}
        X["clocks_from_one_evening_to_the_next"] = o
    guard("rest_clocks", clocks)

    def deadline():
        L = read("v11r/stage2/listing_fields.parquet")
        X["listing_fields_columns"] = list(L.columns)
        L["stock"], L["deadline"], L["public_time"] = L["stock_id"].astype(str), pd.to_datetime(L["deadline"], errors="coerce"), pd.to_datetime(L["public_time"], errors="coerce")
        k = w[w["deadline_days"].notna()][["stock", "date", "deadline_days"]]
        j = k.merge(L[["stock", "deadline", "public_time"]].dropna(subset=["deadline"]), on="stock", how="left")
        j["hit"] = ((j["deadline"].dt.normalize() - j["date"]).dt.days == j["deadline_days"]) & (j["public_time"] <= j["date"] + pd.Timedelta(hours=20, minutes=40))
        j["late"] = ((j["deadline"].dt.normalize() - j["date"]).dt.days == j["deadline_days"]) & (j["public_time"] > j["date"] + pd.Timedelta(hours=20, minutes=40))
        g = j.groupby(["stock", "date"]).agg(hit=("hit", "any"), late=("late", "any"))
        X["deadline_days"] = {"rows_with_a_value": int(len(k)), "a_stated_deadline_public_by_the_evening_gives_it": int(g["hit"].sum()), "only_a_notice_public_later_gives_it": int((~g["hit"] & g["late"]).sum()),
                              "no_stated_deadline_gives_it": int((~g["hit"] & ~g["late"]).sum()), "notices": int(len(L)), "notices_with_a_stated_deadline": int(L["deadline"].notna().sum()),
                              "rules": {str(a_): int(b_) for a_, b_ in L["rule"].astype(str).value_counts().head(8).items()} if "rule" in L else None}
        nd = k.merge(L[["stock", "public_time"]].assign(d180=lambda x: x["public_time"].dt.normalize() + pd.Timedelta(days=180)), on="stock", how="left")
        nd["hit"] = ((nd["d180"] - nd["date"]).dt.days == nd["deadline_days"])
        X["deadline_days"]["notice_day_plus_180_gives_it"] = int(nd.groupby(["stock", "date"])["hit"].any().sum())
    guard("rest_deadline", deadline)

    def taxrank():
        c, cf = R.card(["tax_gap", "tax_rank"])
        c = c.merge(sp[["stock", "date", "mcap"]], on=["stock", "date"], how="left")
        g = c["tax_gap"]
        r, n_ = g.groupby(c["date"]).rank(method="average"), g.groupby(c["date"]).transform("count")
        mine = ((r - 1) / (n_ - 1)).to_numpy("float64")
        st = c["tax_rank"].to_numpy("float64")
        k = np.isfinite(st) & np.isfinite(mine)
        X["tax_rank"] = {"rows_both": int(k.sum()), "equal_to_1e-6": int((k & (np.abs(st - mine) < 1e-6)).sum()), "within_0_005": int((k & (np.abs(st - mine) < 0.005)).sum()), "largest": float(np.nanmax(np.abs(st - mine)[k])),
                         "stored_only": int((np.isfinite(st) & ~np.isfinite(mine)).sum()), "mine_only": int((~np.isfinite(st) & np.isfinite(mine)).sum()), "low_rank_is_the_largest_loss": bool(np.corrcoef(st[k], c["tax_gap"].to_numpy("float64")[k])[0, 1] > 0)}
    guard("rest_taxrank", taxrank)

    def industry():
        U = read("v11r/stage1/universe_daily.parquet", ["stock_id", "date", "sic"], [("date", ">=", FIRST), ("date", "<=", UNTIL)])
        U["date"], U["stock"] = day(U["date"]), U["stock_id"].astype(str)
        U = U.dropna(subset=["sic"]).drop_duplicates(["stock", "date"], keep="last")

        def group(s_):
            s_ = int(s_)
            if 2833 <= s_ <= 2836 or s_ == 8731: return "Biotech"
            if 3841 <= s_ <= 3851 or 8000 <= s_ <= 8099: return "Medical"
            if 3570 <= s_ <= 3579 or 3600 <= s_ <= 3699 or 3820 <= s_ <= 3829 or 4800 <= s_ <= 4899 or 7370 <= s_ <= 7379: return "Technology"
            if 1000 <= s_ <= 1499 or 2900 <= s_ <= 2999 or 4900 <= s_ <= 4999: return "Energy"
            if 6000 <= s_ <= 6799 and s_ != 6770: return "Financials"
            if 1500 <= s_ <= 1799 or 3400 <= s_ <= 3569 or 3580 <= s_ <= 3599 or 3700 <= s_ <= 3799 or 4000 <= s_ <= 4799: return "Industrials"
            if 2000 <= s_ <= 2399 or 2500 <= s_ <= 2599 or 3900 <= s_ <= 3999 or 5000 <= s_ <= 5999 or 7000 <= s_ <= 7299 or 7800 <= s_ <= 7999: return "Consumer"
            return "Other"
        U["grp"] = U["sic"].map(group)
        names = ["Biotech", "Medical", "Technology", "Energy", "Financials", "Industrials", "Consumer"]
        G = w[["stock", "date"] + ["g_" + n_ for n_ in names]].merge(U[["stock", "date", "grp", "sic"]], on=["stock", "date"], how="left")
        M = G[["g_" + n_ for n_ in names]].to_numpy("float64")
        known = np.isfinite(M).all(1)
        mark = np.where(known & (M.sum(1) == 1), np.array(names + ["x"])[np.nan_to_num(M).argmax(1)], np.where(known & (M.sum(1) == 0), "Other", "bad"))
        both = known & G["grp"].notna().to_numpy()
        ch = pd.DataFrame({"stock": G["stock"], "m": mark})[known].groupby("stock")["m"].nunique()
        X["industry_marks"] = {"rows": int(len(G)), "marks_known": int(known.sum()), "more_than_one_mark": int((known & (M.sum(1) > 1)).sum()), "universe_code_known": int(G["grp"].notna().sum()), "both": int(both.sum()),
                               "same_group_as_the_universe_code_by_the_labs_table": int((both & (mark == G["grp"].to_numpy())).sum()), "stocks": int(len(ch)), "stocks_whose_mark_changes_in_the_months": int((ch > 1).sum()),
                               "share_by_mark": {str(a_): int(b_) for a_, b_ in pd.Series(mark[known]).value_counts().items()},
                               "pairs_that_differ": {str(a_): int(b_) for a_, b_ in pd.Series(list(zip(mark[both], G["grp"].to_numpy()[both])))[mark[both] != G["grp"].to_numpy()[both]].astype(str).value_counts().head(10).items()}}
    guard("rest_industry", industry)

    def mood():
        o = {}
        ev = w.groupby("date").first()
        u = sp[["date", "close", "ret5", "ret1", "mcap", "sess_since_run", "runner_c20"]]
        def one(g):
            q1, q5 = g["close"].quantile(0.2), g["close"].quantile(0.8)
            return pd.Series({"junk": g.loc[g["close"] <= q1, "ret5"].median() - g.loc[g["close"] >= q5, "ret5"].median(), "ran_today_u60": float(((g["sess_since_run"] == 0) & (g["mcap"] < 60e6)).sum()), "n": float(len(g))})
        m = u.groupby("date").apply(one)
        m["log_runners_less_middle"] = np.log(np.maximum(m["ran_today_u60"], 1)) - np.log(np.maximum(m["ran_today_u60"], 1)).shift(1).rolling(60, min_periods=20).median()
        prev_ran = sp.assign(t=sp["date"].map(pos))[["stock", "t", "sess_since_run"]]
        prev_ran = prev_ran[prev_ran["sess_since_run"] == 0].assign(t=lambda x: x["t"] + 1)[["stock", "t"]]
        ft = sp.assign(t=sp["date"].map(pos)).merge(prev_ran, on=["stock", "t"]).groupby("date")["ret1"].agg(["mean", "count"])
        m["follow"] = ft["mean"].where(ft["count"] >= 3)
        j = ev.join(m)
        for a_, b_ in (("junk_appetite", "junk"), ("md_runners_today", "log_runners_less_middle"), ("md_follow_through", "follow")):
            if a_ in j:
                k = j[[a_, b_]].dropna()
                o[a_] = {"evenings": int(len(k)), "correlation": round(float(k[a_].corr(k[b_])), 4), "equal_to_1e-4": int((np.abs(k[a_] - k[b_]) < 1e-4).sum()), "within_0_01": int((np.abs(k[a_] - k[b_]) < 0.01).sum()), "stored_only": int(j[a_].notna().sum() - len(k))}
        for a_ in [x for x in ("w_breadth", "w_runners", "w_offerings", "mood") if x in j]:
            o[a_] = {"evenings_known": int(j[a_].notna().sum()), "min": float(j[a_].min()), "max": float(j[a_].max()), "largest_step_between_evenings": float(j[a_].diff().abs().max()), "correlation_with_junk_appetite": round(float(j[a_].corr(j["junk"])), 3),
                     "correlation_with_runners_today": round(float(j[a_].corr(np.log(np.maximum(j["ran_today_u60"], 1)))), 3)}
        X["mood_parts"] = o
    guard("rest_mood", mood)

    def related():
        U = read("v11r/stage1/universe_daily.parquet", ["stock_id", "date", "symbol"], [("date", ">=", FIRST), ("date", "<=", UNTIL)])
        U["date"], U["stock"] = day(U["date"]), U["stock_id"].astype(str)
        d = w[["stock", "date", "rel_name_alike", "rel_theme_ran", "rel_peer_ran", "sess_since_run", "news_theme"]].merge(U.drop_duplicates(["stock", "date"], keep="last")[["stock", "date", "symbol"]], on=["stock", "date"], how="left")
        ran = d["sess_since_run"] == 0
        o = {"rows": int(len(d)), "ran_today": int(ran.sum()), "name_alike_ones": int((d["rel_name_alike"] == 1).sum()), "name_alike_on_a_stock_that_ran": int(((d["rel_name_alike"] == 1) & ran).sum()),
             "theme_positive": int((d["rel_theme_ran"] > 0).sum()), "theme_positive_on_a_stock_that_ran": int(((d["rel_theme_ran"] > 0) & ran).sum()), "theme_positive_without_a_theme_in_90_days": int(((d["rel_theme_ran"] > 0) & (d["news_theme"] == 0)).sum()),
             "peer_ones_on_a_stock_that_ran": int(((d["rel_peer_ran"] == 1) & ran).sum()), "peer_ones": int((d["rel_peer_ran"] == 1).sum())}
        near, hit, miss = 0, 0, 0
        days_ = np.sort(d["date"].unique())
        pick = days_[np.random.default_rng(SEED).choice(len(days_), 40, replace=False)]
        for t_ in pick:
            x = d[d["date"] == t_]
            rs = set(x.loc[x["sess_since_run"] == 0, "symbol"].dropna())
            if not rs:
                continue
            def one_letter(a_):
                for b_ in rs:
                    if a_ == b_:
                        continue
                    if len(a_) == len(b_) and sum(p != q for p, q in zip(a_, b_)) == 1:
                        return True
                    if abs(len(a_) - len(b_)) == 1:
                        lo, hi = (a_, b_) if len(a_) < len(b_) else (b_, a_)
                        if any(hi[:i] + hi[i + 1:] == lo for i in range(len(hi))):
                            return True
                return False
            y = x[(x["sess_since_run"] != 0) & x["symbol"].notna()]
            mine = y["symbol"].map(one_letter).to_numpy()
            st = (y["rel_name_alike"] == 1).to_numpy()
            near += int(mine.sum()); hit += int((mine & st).sum()); miss += int((st & ~mine).sum())
        o["forty_evenings"] = {"ticker_one_letter_from_a_runner": near, "of_them_marked": hit, "marked_without_such_a_ticker": miss}
        X["related"] = o
    guard("rest_related", related)

    def ring():
        F = read("v11r/stage1/records/filings.parquet", ["stock_id", "form", "available_at", "accession"])
        F["available_at"], F["form"], F["stock"] = pd.to_datetime(F["available_at"], errors="coerce"), F["form"].astype(str).str.strip().str.upper().str.replace("/A", ""), F["stock_id"].astype(str)
        F = F[F["form"].isin(["S-1", "F-1", "S-3", "F-3", "S-3ASR", "F-3ASR", "S-1MEF"]) & F["available_at"].notna()]
        F["agent"] = F["accession"].astype(str).str.replace("-", "").str[:10]
        days_ = np.sort(w["date"].unique())
        o = []
        for t_ in days_[[len(days_) // 5, len(days_) // 2, len(days_) - 30]]:
            x = w[(w["date"] == t_) & w["filer_agent_ring"].notna()][["stock", "filer_agent_ring"]]
            f_ = F[F["available_at"] <= pd.Timestamp(t_) + pd.Timedelta(hours=20, minutes=40)].sort_values("available_at").drop_duplicates("stock", keep="last")
            x = x.merge(f_[["stock", "agent"]], on="stock", how="left")
            g = x.dropna(subset=["agent"]).groupby("agent")["filer_agent_ring"].agg(["min", "max", "count"])
            g = g[g["count"] >= 2]
            o.append({"rows_with_a_value": int(len(x)), "with_an_agent_by_my_reading": int(x["agent"].notna().sum()), "agents_with_two_or_more_rows": int(len(g)), "agents_whose_rows_lie_within_0_05": int(((g["max"] - g["min"]) <= 0.05).sum()),
                      "agents_whose_rows_lie_over_0_2_apart": int(((g["max"] - g["min"]) > 0.2).sum()), "different_values_that_evening": int(x["filer_agent_ring"].nunique())})
        X["filer_agent_ring"] = o
    guard("rest_ring", ring)

    def cashdates():
        Q = read("v11r/stage1/fin_quarterly.parquet", ["cik", "end", "usable_from", "runway_q"]).dropna(subset=["runway_q", "usable_from", "end"])
        A = read("v11r/stage1/fin_facts.parquet", ["cik", "field", "end", "usable_from"])
        for d in (Q, A):
            d["cik"], d["end"], d["usable_from"] = pd.to_numeric(d["cik"], errors="coerce"), pd.to_datetime(d["end"], errors="coerce"), pd.to_datetime(d["usable_from"], errors="coerce")
        X["fin_facts_fields"] = {str(a_): int(b_) for a_, b_ in A["field"].astype(str).value_counts().head(25).items()}
        c1 = A[A["field"] == "cash"].groupby(["cik", "end"])["usable_from"].min().rename("cash_first")
        j = Q[(Q["end"] >= pd.Timestamp("2022-06-01")) & (Q["end"] <= pd.Timestamp("2025-03-31"))].groupby(["cik", "end"])["usable_from"].min().rename("row").reset_index().merge(c1.reset_index(), on=["cik", "end"], how="left")
        j["late"] = (j["row"] - j["cash_first"]).dt.days
        j["wait"] = (j["row"] - j["end"]).dt.days
        j["m"] = j["end"].dt.month
        X["cash_quarter_dates"] = {"quarters": int(len(j)), "with_a_cash_fact": int(j["cash_first"].notna().sum()), "row_usable_over_30_days_after_its_cash_was_filed": int((j["late"] > 30).sum()), "over_150_days_after": int((j["late"] > 150).sum()),
                                   "by_month_of_quarter_end_share_over_30": {str(int(a_)): round(float(b_), 4) for a_, b_ in (j.assign(x=j["late"] > 30).groupby("m")["x"].mean()).items()},
                                   "middle_wait_from_quarter_end_by_month": {str(int(a_)): float(b_) for a_, b_ in j.groupby("m")["wait"].median().items()}, "row_before_its_cash_fact": int((j["late"] < -1).sum())}
    guard("rest_cash", cashdates)

    def halts():
        H = read("v11r/stage1/records/halts.parquet", ["stock_id", "event_time", "available_at", "reason_code", "halt_date", "halt_time"])
        H["t"] = pd.to_datetime(H["event_time"], errors="coerce")
        H = H[(H["t"] >= pd.Timestamp("2025-02-01")) & (H["t"] < pd.Timestamp("2025-04-01")) & H["stock_id"].notna()]
        X["halt_reasons_two_months"] = {str(a_): int(b_) for a_, b_ in H["reason_code"].astype(str).value_counts().head(8).items()}
        H = H[H["reason_code"].astype(str).str.upper().str.contains("LUDP")]
        b = pd.concat([bars_month(m) for m in ("2025-02", "2025-03")], ignore_index=True)
        b = b[b["v"] > 0].sort_values(["stock", "ts"])
        grp = {k_: g_ for k_, g_ in b.groupby("stock")}
        n, own_up, own_dn, bef_up, bef_dn, opp, big_own, big_bef, big_opp, no = 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
        for r in H.itertuples():
            g_ = grp.get(str(r.stock_id))
            if g_ is None:
                no += 1; continue
            ts = g_["ts"].to_numpy("datetime64[ns]")
            i = int(np.searchsorted(ts, np.datetime64(r.t.floor("5min")), "left"))
            if i >= len(ts) or ts[i] != np.datetime64(r.t.floor("5min")) or i < 2 or ts[i - 2] < np.datetime64(r.t.normalize()):
                no += 1; continue
            c, vw = g_["c"].to_numpy("float64"), g_["vw"].to_numpy("float64")
            a_, b_ = c[i] / vw[i - 1] - 1, c[i - 1] / vw[i - 2] - 1
            n += 1
            own_up += a_ > 0; own_dn += a_ < 0; bef_up += b_ > 0; bef_dn += b_ < 0; opp += (a_ > 0) != (b_ > 0)
            big_own += abs(a_) >= 0.05; big_bef += abs(b_) >= 0.05; big_opp += (abs(a_) >= 0.05) and ((a_ > 0) != (b_ > 0))
        X["halt_side"] = {"volatility_halts_with_bars": n, "without_bars_around": no, "own_bar_up": int(own_up), "own_bar_down": int(own_dn), "bar_before_up": int(bef_up), "bar_before_down": int(bef_dn), "the_two_readings_opposite": int(opp),
                          "own_bar_moves_5_per_cent": int(big_own), "bar_before_moves_5_per_cent": int(big_bef), "opposite_where_the_own_bar_moves_5_per_cent": int(big_opp)}
    guard("rest_halts", halts)

    def sparkgap():
        m = "2025-03"
        b = bars_month(m)
        b = b[(b["v"] > 0) & (b["minute"] >= 240) & (b["minute"] < 1200)]
        t = b["date"].map(pos).to_numpy("float64")
        owner = np.where(b["minute"].to_numpy() >= 965, t + 1, t)
        hi = pd.DataFrame({"stock": b["stock"].to_numpy(), "w": owner, "h": b["h"].to_numpy("float64"), "usd": (b["v"] * b["vw"]).to_numpy("float64"), "min": b["minute"].to_numpy()}).dropna(subset=["w"])
        hi = hi[hi["w"] < len(cal)]
        hi["w"] = hi["w"].astype(int)
        closes = sp.set_index(["stock", "date"])["close"]
        hi["prev"] = closes.reindex(pd.MultiIndex.from_arrays([hi["stock"], pd.DatetimeIndex(cal[np.maximum(hi["w"] - 1, 0)])])).to_numpy("float64")
        hi["up"] = np.rint(hi["h"] * 1e4) * 100 >= np.rint(hi["prev"] * 1e4) * 110
        g = hi.groupby(["stock", "w"]).agg(mine=("up", "any"), top=("h", "max"), prev=("prev", "first"), n=("h", "size"))
        K = read("feature_gate_v1/sparks.parquet")
        K["stock"], K["date"] = K["stock"].astype(str), day(K["date"])
        K = K[K["date"].dt.to_period("M").astype(str) == m]
        K["w"] = K["date"].map(pos).to_numpy()
        k = K.merge(g.reset_index(), on=["stock", "w"], how="left")
        k = k[pd.DatetimeIndex(k["date"]).day > 3]
        so = k[~k["mine"].eq(True)]
        ratio = (so["top"] / so["prev"]).to_numpy("float64")
        X["sparks_only_the_lab_finds"] = {"sparks_of_the_month": int(len(k)), "not_found_by_me": int(len(so)), "no_bar_in_my_window": int(so["n"].isna().sum()), "no_close_the_evening_before_in_the_spine": int((so["n"].notna() & so["prev"].isna()).sum()),
                                          "my_highest_print_over_the_close_before": {"under_1_00": int((ratio < 1).sum()), "1_00_to_1_05": int(((ratio >= 1) & (ratio < 1.05)).sum()), "1_05_to_1_0999": int(((ratio >= 1.05) & (ratio < 1.0999)).sum()), "from_1_0999": int((ratio >= 1.0999).sum())}}
    guard("rest_sparkgap", sparkgap)
    RES["rest"] = X


PARTS = {"rest": part_rest, "touch": part_touch, "rules": part_rules, "rebuildc": part_rebuildc, "bars": part_bars, "live": part_live, "exam": part_exam}
