"""Amendment 72, erratum 5: an impossible market value is unknown for the below-floor night model. The frozen text's section 4 (control, later-split
test), 5 (the one comparison), 6 (guard), 7 (final fit). Development rows only. Public words and counts only. Research only, not trading advice."""
import contextlib, base64, json, lzma, os, pickle, sys, time
import numpy as np, pandas as pd

V = "v11/stage1/"
FIT4 = {"w": ("w_refit_v1/W-U_wmodel_dev_all.pkl", "18d0082437b0639271dff9f54b5d2b2d08125e0e51ee2a97ee14b7d81949a485"),
        "platt": ("w_refit_v1/W-U_platt_wmodel.pkl", "1973237f5a0ffccef19dd3c048e0479bbf9c265f5ba3070c9c0588681efff651")}
FROM_TABLE = ("lpx", "sub10c", "lmcap", "mcap_known", "lshares", "ldv20")
OUT5, LO, HI = "w_refit_v2/", pd.Timestamp("2023-10-02"), pd.Timestamp("2025-05-30")


def blank(W, M):
    """the one change: the model's inputs of the impossible rows; every other column and the rows stay"""
    x = M.impossible(W.lmcap, W.ldv20)
    out = W.copy()
    for c in ("lmcap", "lshares", "turnover"):
        out[c] = out[c].where(~x)
    out["mcap_known"] = np.where(x, 0.0, out.mcap_known).astype("float32")
    return out, x


def differs(a, b, tol=1e-4, floor=1e-6):
    a, b = np.asarray(a, "float64"), np.asarray(b, "float64")
    na, nb = ~np.isfinite(a), ~np.isfinite(b)
    with np.errstate(all="ignore"):
        d = np.abs(a - b) > tol * np.maximum(np.abs(a), np.abs(b)) + floor
    return np.where(na | nb, na != nb, d)


def undone(P, k):
    """the layer with every split after the night undone: k = raw close over adjusted close of the night (the later factor), by series"""
    f = P.sid.map(k).to_numpy("float64")
    return P.assign(**{c: P[c].to_numpy("float64") * f for c in ("o", "h", "l", "c")}, v=P.v.to_numpy("float64") / f)


def one_more(P):
    return P.assign(v=np.where((P.v > 0) | (P.dv > 0), P.v + 1.0, P.v))


def night(P, T, wf):
    F = wf.price_features(P)
    return F[F.date == T].set_index("sid")


def no_ties(P):
    """the same prices with ties settled one way: nine digits, and the high a ten-millionth higher, so that a move of exactly 30% or 15% (or two equal
    lows) is not decided by the last bit of a number"""
    def d9(x):
        x = np.asarray(x, "float64")
        with np.errstate(all="ignore"):
            e = np.where((x > 0) & np.isfinite(x), np.floor(np.log10(np.where(x > 0, x, 1.0))), 0.0)
        return np.round(x / 10 ** e, 8) * 10 ** e
    return P.assign(**{c: d9(P[c]) for c in ("o", "l", "c")}, h=d9(P.h) * (1 + 1e-7))


def later_splits(M, U, Wn, res, days=5000, clean=lambda P: P):
    wf, C = U.wfeat, list(U.WU_IN)
    norm = lambda x: pd.to_datetime(x).dt.tz_localize(None).dt.normalize().astype("datetime64[ns]")
    import pyarrow.parquet as pq
    ids = set(Wn.stock_id)
    Uv = pq.read_table(M.get(V + "universe_daily.parquet"), columns=["stock_id", "sid", "symbol", "date", "sec_type", "is_dup", "spac_shell", "close", "shares", "mcap"],
                       filters=[("stock_id", "in", list(ids))]).to_pandas()
    Uv["date"] = norm(Uv.date)
    Uv = Uv[(Uv.date <= HI) & (Uv.sec_type == "common") & ~Uv.is_dup.astype(bool) & ~Uv.spac_shell.fillna(False).astype(bool)].drop_duplicates(["sid", "date"], keep="last")
    X = Wn[["stock_id", "symbol", "date"] + C].merge(Uv[["stock_id", "symbol", "date", "sid", "close", "shares", "mcap"]], on=["stock_id", "symbol", "date"], how="left")
    X = X[X.sid.notna()]
    P = pq.read_table(M.get(V + "prices_daily.parquet"), columns=["sid", "date", "o", "h", "l", "c", "v", "n", "dv", "raw_c"], filters=[("sid", "in", list(set(X.sid)))]).to_pandas()
    P["date"] = norm(P.date)
    P = P[P.date <= HI].sort_values(["sid", "date"]).reset_index(drop=True)           # nothing after the last training night is kept
    S = pd.read_parquet(M.get(V + "splits.parquet"), columns=["sid", "eff", "split_ratio"]); S["eff"] = norm(S.eff); S = S[S.sid.isin(set(X.sid)) & (S.split_ratio > 0)]
    nights = pd.Series(sorted(X.date.unique())); nights = nights.groupby(nights.dt.to_period("M")).max()
    bad, move, seen, old_bad, rnd, same_file, table_same, n = {c: 0 for c in C}, {c: 0 for c in C}, 0, 0, {c: 0 for c in C}, {c: 0 for c in C}, 0, 0
    pr = va = dol = 0
    for T in nights:
        x = X[X.date == T].drop_duplicates("sid").set_index("sid")
        q = P[P.sid.isin(set(x.index)) & (P.date <= T) & (P.date > T - pd.Timedelta(days=days))]
        t = q[q.date == T].set_index("sid"); k = t.raw_c / t.c; k = k[np.isfinite(k) & (np.abs(k - 1) > .02)]
        x = x.loc[x.index.intersection(k.index)]
        if not len(x):
            continue
        q = q[q.sid.isin(set(x.index))].reset_index(drop=True)
        A, B, D1 = night(clean(q.copy()), T, wf), night(clean(undone(q, k)), T, wf), night(clean(one_more(q)), T, wf)
        A, B, D1 = (z.reindex(x.index) for z in (A, B, D1))
        n += len(x)
        L = S[S.eff > T].groupby("sid").split_ratio.prod().reindex(x.index).fillna(1.0)
        table_same += int((np.abs(np.log(L / k.reindex(x.index))) < .05).sum())
        for z in (A, B, D1):
            z["hist_n"] = np.minimum(z.hist_raw, 250)
            z["turnover"] = M.turnover(z.lndv0, x.lmcap)
        for c in C:
            if c in FROM_TABLE:
                continue
            d, m = differs(A[c].astype("float32"), B[c].astype("float32")), differs(A[c].astype("float32"), D1[c].astype("float32"))
            rounding = d & (np.abs(A[c].to_numpy("float64") - B[c].to_numpy("float64")) <= np.abs(A[c].to_numpy("float64") - D1[c].to_numpy("float64")) + 1e-6)
            bad[c] += int((d & ~rounding).sum()); rnd[c] += int((d & rounding).sum()); move[c] += int(m.sum())
            same_file[c] += int((~differs(A[c].astype("float32"), x[c])).sum()) if c != "turnover" else int((~differs(A[c].astype("float32"), M.turnover(x.lndv0, x.lmcap))).sum())
        sh = x.shares.to_numpy("float64")
        old_bad += int(differs((A.v / sh).astype("float32"), (B.v / sh).astype("float32"), floor=0).sum())
        rc = t.raw_c.reindex(x.index)
        dol += int((np.abs(np.expm1(x.ldv20.to_numpy("float64")) / A.dv20_own.to_numpy("float64") - 1) < .01).sum())
        pr += int((~differs(x.close, rc, 1e-3)).sum()); va += int((~differs(x.mcap, x.close * x.shares, 1e-2) | x.mcap.isna()).sum())
    # the share count steps when a split takes effect
    s = S[(S.eff > LO) & (S.eff <= HI) & (np.abs(np.log(S.split_ratio)) > np.log(1.2))]
    G = {a: g.sort_values("date") for a, g in Uv[Uv.sid.isin(set(s.sid)) & (Uv.shares > 0)].groupby("sid")}
    step = tot = 0
    for r in s.itertuples():
        g = G.get(r.sid)
        if g is None:
            continue
        a, b = g[g.date < r.eff], g[g.date >= r.eff]
        if len(a) and len(b) and (r.eff - a.date.iloc[-1]).days <= 10 and (b.date.iloc[0] - r.eff).days <= 10:
            j, l = np.log(b.shares.iloc[0] / a.shares.iloc[-1]), np.log(r.split_ratio); tot += 1; step += int(abs(j - l) < abs(j))
    zero = int(((P.v == 0) & (P.dv > 0) & (P.date >= LO)).sum())
    names = [c for c in C if c not in FROM_TABLE]
    fails = [c for c in names if bad[c] > n / 1000]
    table = {"price_is_raw_close": pr, "value_is_price_times_shares": va, "usual_dollars_are_the_mean_of_20": dol, "splits_seen": tot, "share_count_steps": step}
    if pr < .99 * n:
        fails += ["lpx", "sub10c"]
    if va < .99 * n:
        fails += ["lmcap", "mcap_known"]
    if not tot or step < .9 * tot:
        fails += ["lshares"]
    res["later_splits"] = {"rows": n, "nights": int(len(nights)), "differ": bad, "rounding": rnd, "one_share_more_moves": move, "rebuilt_equals_stored": same_file, "old_turnover_differs": old_bad,
                           "factor_equals_recorded_splits": table_same, "from_the_table": table, "zero_volume_with_dollars": zero, "fails": fails}
    say = M.say
    say("LATER_SPLIT_ROWS", n, "NIGHTS", len(nights), "FACTOR_AS_RECORDED", table_same, "OLD_ONE_DIFFERS", old_bad, "REBUILT_AS_STORED_LEAST", min(same_file[c] for c in names))
    say("REBUILT_NOT_AS_STORED", " ".join("%d:%d" % (i, n - same_file[c]) for i, c in enumerate(C, 1) if c in names and same_file[c] < n))
    for i, c in enumerate(C, 1):
        if c in names and (bad[c] or rnd[c]):
            say("INPUT", i, "DIFFERS", bad[c], "ROUNDING", rnd[c])
    say("ROUNDING_COULD_MOVE", " ".join("%d:%d" % (i, move[c]) for i, c in enumerate(C, 1) if c in names and move[c]))
    say("TABLE_PRICE", pr, "TABLE_VALUE", va, "TABLE_DOLLARS", dol, "SPLITS", tot, "COUNT_STEPS", step, "ZERO_VOLUME_DAYS", zero)
    good = n > 0 and old_bad > n / 1000
    say("SPLIT_TEST", "BROKEN" if not good else "FAILS " + " ".join(str(C.index(c) + 1) for c in fails) if fails else "PASSED")
    return good and not fails


def first(D, ep, u=False):
    e = D.u60(ep) if u else ep
    return e[D.day_rank(e, "arm") <= 10]


def go(M, U, D, B, res, log, O):
    say, Wn = M.say, B["Wn"]
    res["note1_sha256"] = "29dc7ce3022750addc1cf0525dd71f17197304235e4c1e4b2133bf38765e2e9b"
    W4 = Wn.assign(turnover=M.turnover(Wn.lndv0, Wn.lmcap))
    fz = {k: M.get(rel, "/tmp/lay/fit4/" + os.path.basename(rel)) for k, (rel, _) in FIT4.items()}
    assert all(M.sha(fz[k]) == FIT4[k][1] for k in fz)
    with contextlib.redirect_stdout(log):
        w4, _ = U.wu_walk(W4); e4, _ = U.wu_frame(dict(B, Wn=W4), w4); f4 = U.wu_freeze(dict(B, Wn=W4), w4, O + "/old")
    a, b = (pickle.load(open(p, "rb"))["model"] for p in (fz["w"], O + "/old/frozen/W-U_wmodel_dev_all.pkl"))
    tr = ((Wn.date >= U.WU_FROZEN_START) & np.isfinite(Wn.y)).to_numpy(); A = W4.loc[tr, U.WU_IN].to_numpy("float64")
    d = np.abs(a.predict_proba(A)[:, 1] - b.predict_proba(A)[:, 1])
    res["control"] = {"rows": int(len(A)), "same_1e6": int((d < 1e-6).sum()), "max_diff": float(d.max()), "refit_file_sha256": f4["fit"]["sha256"]}
    say("TRAINING_ROWS", len(A), "SAME_TO_A_MILLIONTH", int((d < 1e-6).sum())); ok = len(A) == 206836 and bool((d < 1e-6).all())
    say("CONTROL_SAME" if ok else "CONTROL_NOT_SAME")
    if not ok:
        return
    # note 1: as written first; only when nothing but exact ties can explain the differing rows does the same test with ties settled one way decide
    passed = later_splits(M, U, Wn, res); res["later_splits_as_written"] = res["later_splits"]
    if not passed and res["later_splits"]["fails"] == ["runner_c250"]:
        passed = later_splits(M, U, Wn, res, clean=no_ties) and not any(res["later_splits"]["differ"].values())
    if not passed:
        json.dump(res, open(O + "/stop.json", "w"), default=str)
        return say("STOPPED_BEFORE_THE_COMPARISON")
    W5, x = blank(W4, M)
    assert len(W5) == len(W4) and all(W5[c].equals(W4[c]) for c in W4.columns if c not in ("lmcap", "lshares", "turnover", "mcap_known"))
    res["condition"] = {"rows": int(len(x)), "impossible": int(x.sum()), "in_training_fit": int(x[tr].sum())}
    say("ROWS", len(x), "IMPOSSIBLE", int(x.sum()))
    with contextlib.redirect_stdout(log):
        w5, _ = U.wu_walk(W5); e5, _ = U.wu_frame(dict(B, Wn=W5), w5); f5 = U.wu_freeze(dict(B, Wn=W5), w5, O + "/new")
    res["comparison"] = M.pair(D, e5, e4)
    res["against_spike_radar"] = {"erratum4": dict(zip(("all", "u60"), U.p0_block(e4))), "erratum5": dict(zip(("all", "u60"), U.p0_block(e5)))}
    key = set(zip(Wn.stock_id[x], Wn.date[x])); bes = {}
    for g, u in (("u60", True), ("all", False)):
        p, q = first(D, e4, u), first(D, e5, u); kp, kq = set(zip(p.stock_id, p.date)), set(zip(q.stock_id, q.date))
        ip, iq = (np.array([(s, t) in key for s, t in zip(z.stock_id, z.date)]) for z in (p, q))
        bes[g] = {"slots": len(kp), "names_changed": len(kp - kq), "impossible_before": int(ip.sum()), "touched_before": int(p.y[ip].sum()), "impossible_after": int(iq.sum()), "touched_after": int(q.y[iq].sum())}
    res["beside"] = bes
    c = res["comparison"]["u60"]
    res["guard"] = {"interval_not_wholly_below_zero": bool(not c["gain_hi90"] < 0), "difference_not_below_minus_1_point": bool(not c["gain_points"] < -.01)}
    res["guard"]["goes_live"] = bool(all(res["guard"].values()))
    res["final"] = {"erratum4_refit": f4, "new": f5}; res["log"] = log.getvalue()[-6000:]
    sys.path.insert(0, os.path.join(M.LAB, "code", "live"))
    import export_a72_models as X72, spike_json as SJ
    fr = O + "/new/frozen/"
    m, cal = (pickle.load(open(fr + f, "rb"))["model"] for f in ("W-U_wmodel_dev_all.pkl", "W-U_platt_wmodel.pkl"))
    spec = {"member": "W-U", "inputs": list(U.WU_IN), "gbm": X72.gbm_export(m), "platt": X72.platt_of(cal), "train_rows": int(f5["fit"]["training_rows"]),
            "status": "below-floor night model of W-U (frozen, development W rows; impossible values unknown, amendment 72 erratum 5)"}
    pr = X72.probe_matrix(spec, 60000, 20261231); raw = m.predict_proba(pr)[:, 1]
    J = {"model": spec, "sha256": SJ.sha256(spec), "files": {f: M.sha(fr + f) for f in sorted(os.listdir(fr))},
         "check_rows": {"inputs": [[X72.enc(v) for v in r] for r in pr[:120]], "raw": raw[:120].tolist(), "calibrated": D.platt_apply(cal, raw)[:120].tolist()}}
    t = base64.b64encode(lzma.compress(json.dumps(J, separators=(",", ":")).encode(), preset=9)).decode()
    open(O + "/new/W-U_W_packed.txt", "w").write("\n".join(t[i:i + 1000] for i in range(0, len(t), 1000)) + "\n"); json.dump(res, open(O + "/new/result.json", "w"), indent=1, default=str)
    say("FITTED")
    while True:                                              # no archive commit from 13:30 to 15:30 UTC
        now = pd.Timestamp.now(tz="UTC"); m_ = now.hour * 60 + now.minute
        if not 13 * 60 + 25 <= m_ < 15 * 60 + 31:
            break
        time.sleep(30)
    from huggingface_hub import HfApi, CommitOperationAdd
    ops = [CommitOperationAdd(OUT5 + os.path.basename(p), p) for p in [O + "/new/W-U_W_packed.txt", O + "/new/result.json"] + [fr + f for f in J["files"]]]
    HfApi(token=os.environ["HF_TOKEN"]).create_commit(M.REPO, ops, commit_message="below-floor night model: impossible values unknown, one comparison, final fit", repo_type="dataset")
    say("STORED", len(ops), "FILES")


def why(M):
    """inputs only: in what way do the few rows differ? The same test with the whole price history, then with ties settled one way. No label, no score"""
    import types
    sys.path.insert(0, os.path.join(M.LAB, "code", "lab", "a72_w_rows"))
    import wfeat
    U = types.SimpleNamespace(wfeat=wfeat, WU_IN=list(wfeat.FEAT))
    W = pd.read_parquet(M.get("a72/inputs_w/w_night_main.parquet")); W["date"] = pd.to_datetime(W.date).astype("datetime64[ns]")
    W = W[(W.date >= LO) & (W.date <= HI)].sort_values(["stock_id", "date", "hist_n", "symbol"], ascending=[True, True, False, True], kind="mergesort").drop_duplicates(["stock_id", "date"]).reset_index(drop=True)
    M.say("INPUTS_READY WHOLE_HISTORY"); later_splits(M, U, W, {}, days=5000)
    M.say("INPUTS_READY TIES_SETTLED"); later_splits(M, U, W, {}, days=5000, clean=no_ties)
