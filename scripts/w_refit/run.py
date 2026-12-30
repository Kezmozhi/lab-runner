"""The below-floor night model: the control refit and the registered comparison of one corrected input. Research only, not trading advice.
python3 run.py control   the original code and seed on the original inputs: does it give the frozen model again? No corrected input is made.
python3 run.py compare   the control again, then the one comparison and the final fit of the frozen rule text (its SHA-256 must be given).
Development rows only (to 30 May 2025). Prices after the last label window of those rows are blanked before anything reads them. The public log
holds words and counts only; the result goes to the private archive in one commit."""
import contextlib, hashlib, io, json, os, pickle, sys, time, traceback
import numpy as np, pandas as pd

REPO, OUT = "Kemo2026/microcap-research-archive", "w_refit_v1/"
LAB, BOX = os.environ.get("LAB", "lab"), "/tmp/box"
FROZEN = {"w": ("a72/frozen/W-U_wmodel_dev_all.pkl", "075e8a5b2276523887105ed9435a00ea394576befebe2c283deb1262f517f84c"),
          "platt": ("a72/frozen/W-U_platt_wmodel.pkl", "43c553c71016ca5419b00f84cf723c0106df0669bda7529d739c2b87f6b60d67")}
DEV_END, WINDOW = pd.Timestamp("2025-05-30"), 5          # the last development night and the sessions its label looks at


def say(*w):
    print(*w, flush=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def turnover(lndv0, lmcap):
    """the corrected definition: the night's dollars over the market value of the same night. Both are of that day's own shares, so a later split
    changes neither. Missing where the market value is missing"""
    with np.errstate(all="ignore"):
        x = np.expm1(np.asarray(lndv0, "float64")) / np.exp(np.asarray(lmcap, "float64"))
    return np.where(np.isfinite(x), x, np.nan).astype("float32")


def blank_after(out, end=DEV_END, k=WINDOW):
    """the panel without any price after the label window of the last development night"""
    i = int(out["sess"].searchsorted(end, side="right")) + k
    for c, v in out.items():
        if isinstance(v, np.ndarray) and v.ndim == 2 and v.shape[0] == len(out["sess"]):
            v[i:] = np.nan
    return out


def get(rel, dst=None):
    from huggingface_hub import hf_hub_download
    for k in range(4):
        try:
            p = hf_hub_download(REPO, rel, repo_type="dataset", token=os.environ["HF_TOKEN"], local_dir=BOX)
            break
        except Exception:
            if k == 3:
                raise
            time.sleep(20 * (k + 1))
    if dst:
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        os.replace(p, dst)
    return dst or p


def pair(D, new, old):
    """the paired frame: the corrected list (arm) against the old one (cmp) on the same rows"""
    k = ["date", "stock_id"]
    assert len(new) == len(old)
    E = new.merge(old[k + ["src", "arm", "y"]].rename(columns={"arm": "arm_old", "src": "src_old", "y": "y_old"}), on=k, how="inner", validate="1:1")
    assert len(E) == len(new) and (E.src == E.src_old).all() and (E.y == E.y_old).all()
    E["cmp"] = E.arm_old
    return {"u60": D.paired_p0(D.u60(E), "arm", "cmp", 10), "all": D.paired_p0(E, "arm", "cmp", 10)}


def main(part, rule):
    import sklearn
    assert sklearn.__version__ == "1.9.1"
    if part in ("compare", "unknown"):
        assert len(rule) == 64, "no rule text"
    L, P, O = "/tmp/lay/lab", "/tmp/lay/panel", "/tmp/lay/out"
    os.makedirs(O + "/old", exist_ok=True); os.makedirs(O + "/new", exist_ok=True); os.makedirs("/tmp/lay/docs", exist_ok=True)
    os.environ.update(LAB_OUT=L, LAB_S4PANEL=P, LAB_ROOT="/tmp/lay", LAB_WORK="/tmp/lay/work", LAB_BUILD="1.1", LAB_V12="1", LAB_DOCS="/tmp/lay/docs",
                      LAB_DATA="/tmp/lay/none", A72_CODE_COMMIT=os.environ.get("LAB_COMMIT", ""))
    os.environ.pop("LAB_STALE_COUNT", None)
    for f in ("daily_features", "sc_v1_scores", "sc_v1_weekly"):
        d = L + "/s4/%s.parquet" % f
        X = pd.read_parquet(get("a72/gate_inputs/v11/%s.parquet" % f, d))
        c = "date" if "date" in X else None
        if c:                                               # rows after the development nights are not needed and not kept
            X[pd.to_datetime(X[c]) <= DEV_END].to_parquet(d, index=False)
    pkl = get("v11/stage4/spike_dev.pkl", L + "/s4/spike_dev.pkl")
    get("v11/stage4_panel/panel.npz", P + "/panel.npz"); get("v11/stage4_panel/rows.parquet", P + "/rows.parquet")
    wf = get("a72/inputs_w/w_night_main.parquet", "/tmp/lay/in/w_night_main.parquet")
    fz = {k: get(rel, "/tmp/lay/frozen/" + os.path.basename(rel)) for k, (rel, _) in FROZEN.items()}
    assert all(sha(fz[k]) == FROZEN[k][1] for k in fz)
    say("INPUTS_READY")
    sys.path.insert(0, os.path.join(LAB, "code", "lab"))
    # the gate of the original code checks two targets; the second (+100% in 20 sessions) looks past the blanked date and is not this model's target:
    # the original source is run with the gate on this model's own target only, and nothing else in it is changed
    code = open(os.path.join(LAB, "code", "lab", "a72_stage5u.py")).read()
    cut = code.index("def wu_build(")
    tail = code[cut:]
    for a_, b_ in (('for target in ("spike50_5", "spike100_20"):', 'for target in ("spike50_5",):'), ("len(rep) != 32", "len(rep) != 16")):
        assert tail.count(a_) == 1
        tail = tail.replace(a_, b_)
    import types
    U = types.ModuleType("a72_stage5u"); U.__file__ = os.path.join(LAB, "code", "lab", "a72_stage5u.py"); sys.modules["a72_stage5u"] = U
    exec(compile(code[:cut] + tail, U.__file__, "exec"), U.__dict__)
    D = U.D
    R, *_ = D._lab_modules("N1")
    load = R.panel
    R.panel = lambda *a, **k: blank_after(load(*a, **k))
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        res = {"part": part, "rule_sha256": rule, "lab_commit": os.environ.get("LAB_COMMIT", "")}
        res.update(U.verify_texts())
        B = U.wu_build(os.path.join(LAB, "docs", "spike_catcher_trials_v11.csv"), pkl, wf, res)
    rep = res["reproduction"]
    say("ORIGINAL_NUMBERS_AGAIN", rep["matched"], "OF", rep["of"])
    if B is None:
        return say("CONTROL_NOT_SAME")
    Wn = B["Wn"]
    if part == "unknown":
        import unknown
        return unknown.go(sys.modules[__name__], U, D, B, res, log, O)
    with contextlib.redirect_stdout(log):
        ws, _ = U.wu_walk(Wn)
        eo, _ = U.wu_frame(B, ws)
        old = U.wu_freeze(B, ws, O + "/old")
    a, b = (pickle.load(open(p, "rb")) for p in (fz["w"], O + "/old/frozen/W-U_wmodel_dev_all.pkl"))
    tr = ((Wn.date >= U.WU_FROZEN_START) & np.isfinite(Wn.y)).to_numpy()
    X = Wn.loc[tr, U.WU_IN].to_numpy("float64")
    d = np.abs(a["model"].predict_proba(X)[:, 1] - b["model"].predict_proba(X)[:, 1])
    ca, cb = (pickle.load(open(p, "rb"))["model"] for p in (fz["platt"], O + "/old/frozen/W-U_platt_wmodel.pkl"))
    dp = float(max(np.abs(ca.coef_ - cb.coef_).max(), np.abs(ca.intercept_ - cb.intercept_).max()))
    res["control"] = {"rows": int(len(X)), "recorded_rows": int(a["train_rows"]), "max_diff": float(d.max()), "same_1e12": int((d < 1e-12).sum()), "same_1e6": int((d < 1e-6).sum()),
                      "platt_diff": dp, "old_against_spike_radar": dict(zip(("all", "u60"), U.p0_block(eo)))}
    ok = len(X) == a["train_rows"] and (d < 1e-6).all() and dp < 1e-6
    say("TRAINING_ROWS", len(X), "RECORDED", a["train_rows"], "SAME_SCORE", int((d < 1e-12).sum()), "SAME_TO_A_MILLIONTH", int((d < 1e-6).sum()), "CALIBRATION_SAME", "yes" if dp < 1e-6 else "no")
    say("CONTROL_SAME" if ok else "CONTROL_NOT_SAME")
    if part == "control" or not ok:
        return
    # ---- the one comparison
    Wc = Wn.assign(turnover=turnover(Wn.lndv0, Wn.lmcap))
    assert all((Wc[c].equals(Wn[c])) for c in Wn.columns if c != "turnover")
    with np.errstate(all="ignore"):
        q = np.log10(Wc.turnover.to_numpy("float64") / Wn.turnover.to_numpy("float64"))
    q = q[np.isfinite(q)]
    res["input"] = {"rows": int(len(Wc)), "missing_old": int(Wn.turnover.isna().sum()), "missing_new": int(Wc.turnover.isna().sum()), "over_3x": float((q > np.log10(3)).mean()),
                    "under_a_third": float((q < -np.log10(3)).mean()), "median_old": float(Wn.turnover.median()), "median_new": float(Wc.turnover.median())}
    Bc = dict(B, Wn=Wc)
    with contextlib.redirect_stdout(log):
        wc, _ = U.wu_walk(Wc)
        ec, _ = U.wu_frame(Bc, wc)
        new = U.wu_freeze(Bc, wc, O + "/new")
    res["comparison"] = pair(D, ec, eo)
    res["new_against_spike_radar"] = dict(zip(("all", "u60"), U.p0_block(ec)))
    hi = res["comparison"]["u60"]["gain_hi90"]
    res["guard"] = {"group": "under $60M", "interval_upper_end": hi, "corrected_model_goes_live": bool(not hi < 0)}
    res["final"] = {"old_refit": old, "new": new}
    res["log"] = log.getvalue()[-6000:]
    sys.path.insert(0, os.path.join(LAB, "code", "live"))
    import export_a72_models as X72, spike_json as SJ
    m, c = (pickle.load(open(O + "/new/frozen/" + f, "rb"))["model"] for f in ("W-U_wmodel_dev_all.pkl", "W-U_platt_wmodel.pkl"))
    spec = {"member": "W-U", "inputs": list(U.WU_IN), "gbm": X72.gbm_export(m), "platt": X72.platt_of(c), "train_rows": int(new["fit"]["training_rows"]),
            "status": "below-floor night model of W-U (frozen, development W rows; turnover corrected, amendment 72 erratum 4)"}
    pr = X72.probe_matrix(spec, 60000, 20261230); raw = m.predict_proba(pr)[:, 1]; cal = D.platt_apply(c, raw)
    J = {"model": spec, "sha256": SJ.sha256(spec), "files": {f: sha(O + "/new/frozen/" + f) for f in sorted(os.listdir(O + "/new/frozen"))},
         "check_rows": {"inputs": [[X72.enc(v) for v in r] for r in pr[:300]], "raw": raw[:300].tolist(), "calibrated": cal[:300].tolist()}}
    json.dump(J, open(O + "/new/W-U_W.json", "w")); json.dump(res, open(O + "/new/result.json", "w"), indent=1, default=str)
    from huggingface_hub import HfApi, CommitOperationAdd
    ops = [CommitOperationAdd(OUT + os.path.basename(p), p) for p in [O + "/new/W-U_W.json", O + "/new/result.json"] + [O + "/new/frozen/" + f for f in J["files"]]]
    HfApi(token=os.environ["HF_TOKEN"]).create_commit(REPO, ops, commit_message="below-floor night model: corrected input, one comparison, final fit", repo_type="dataset")
    say("STORED", len(ops), "FILES")


def impossible(lmcap, ldv20):
    """a value that cannot be right: under $300,000, or a usual day (mean of 20 sessions) trades more than five times the whole company. Known that night"""
    with np.errstate(all="ignore"):
        m, d = np.exp(np.asarray(lmcap, "float64")), np.expm1(np.asarray(ldv20, "float64"))
        return np.isfinite(m) & ((m < 3e5) | (np.isfinite(d) & (d > 5 * m)))


def count():
    """inputs only: how many training rows the condition meets, by quarter; no label, price or score is read"""
    W = pd.read_parquet(get("a72/inputs_w/w_night_main.parquet"), columns=["date", "lmcap", "ldv20", "lshares", "mcap_known"])
    W["date"] = pd.to_datetime(W.date); W = W[(W.date >= "2023-10-02") & (W.date <= DEV_END)]
    x, miss = impossible(W.lmcap, W.ldv20), W.lmcap.isna().to_numpy(); m = np.exp(W.lmcap.to_numpy("float64"))
    say("ROWS", len(W), "UNDER_300K", int((m < 3e5).sum()), "FIVE_TIMES", int((np.expm1(W.ldv20.to_numpy("float64")) > 5 * m).sum()), "EITHER", int(x.sum()), "ALREADY_UNKNOWN", int(miss.sum()),
        "OF_THEM_SHARES_UNKNOWN", int((miss & W.lshares.isna()).sum()), "OF_THEM_KNOWN_MARK_ZERO", int((miss & (W.mcap_known == 0)).sum()))
    q = W.date.dt.to_period("Q").astype(str)
    for k in sorted(set(q)):
        say("QUARTER", k, "ROWS", int((q == k).sum()), "EITHER", int(x[(q == k).to_numpy()].sum()))


def pack():
    """the stored model again as short text (packed), so that it can be carried into the live models file; nothing is fitted or compared"""
    import base64, lzma
    from huggingface_hub import HfApi
    J = json.load(open(get(OUT + "W-U_W.json")))
    J["check_rows"] = {k: v[:120] for k, v in J["check_rows"].items()}
    t = base64.b64encode(lzma.compress(json.dumps(J, separators=(",", ":")).encode(), preset=9)).decode()
    open("/tmp/m.txt", "w").write("\n".join(t[i:i + 1000] for i in range(0, len(t), 1000)) + "\n")
    HfApi(token=os.environ["HF_TOKEN"]).upload_file(path_or_fileobj="/tmp/m.txt", path_in_repo=OUT + "W-U_W_packed.txt", repo_id=REPO, repo_type="dataset", commit_message="below-floor night model: the stored fit, packed")
    say("STORED", 1, "FILES")


if __name__ == "__main__":
    try:
        (pack if sys.argv[1] == "pack" else count)() if sys.argv[1] in ("pack", "count") else __import__("unknown").why(sys.modules["__main__"]) if sys.argv[1] == "why" else main(sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "").strip())
    except BaseException as e:                               # the public log: the kind of fault and where, never a value
        f = traceback.extract_tb(e.__traceback__)
        say("STOPPED", type(e).__name__, " ".join("%s:%d" % (os.path.basename(x.filename), x.lineno) for x in f[-4:]))
        sys.exit(1)
