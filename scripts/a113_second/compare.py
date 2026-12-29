"""The first program's own input and label code (read-only copy of the lab repository) on the same files to 30 June 2025, held against mine: every input of arm A on every stock-evening, the sample asked for, the labels, and the fit. Totals only."""
import os, sys
import numpy as np, pandas as pd
import build as U, count as C, raw as R, refit as RF, spikes as S
from box import allowed

LAB = os.environ.get("LAB", "/tmp/lab") + "/code/lab"
near = lambda a, b, tol=2e-5: (np.isnan(a) & np.isnan(b)) | (a == b) | (np.abs(a - b) <= tol * np.maximum(1, np.abs(a)))


class Reader:
    log = []

    def __init__(self, box):
        self.box = box

    def get(self, p):
        q = "/tmp/box/" + p; return q if os.path.exists(q) else self.box.get(p)


def main(box):
    sys.path[:0] = [LAB + "/a113", LAB + "/a111", LAB + "/a91", LAB]
    import a113_inputs as IN, a113_labels as LA, a113_model as M, a113_run as RUN, a111_walk as A
    names = [x for x in box.api.list_repo_files("Kemo2026/microcap-research-archive", repo_type="dataset") if allowed(x)]
    F = RUN.Files(Reader(box), names, pd.Timestamp("2025-06-30"), True, lambda x: None); F.filings = lambda: IN.Filings(pd.DataFrame({"stock_id": ["none"], "form": ["8-K"], "items": [""], "available_at": [pd.Timestamp("2024-01-02")], "ts_quality": ["exact"]}))
    rows, X, cal, _ = RUN.lines(F, lambda x: None); cols = IN.names("night", "A"); n = rows["night"]; out = {"inputs_of_arm_A": cols}; his = pd.concat([n[["stock", "date", "mcap", "unit", "sess"]].reset_index(drop=True), X["night"][cols].reset_index(drop=True)], axis=1); his["row"] = np.arange(len(his))
    own = pd.read_parquet(box.get("a113_second_v1/own.parquet"), columns=["stock_id", "date"] + R.FORTY + R.STATE).rename(columns={"stock_id": "stock"}); m = his.merge(own, on=["stock", "date"], how="left", suffixes=("", "_my"), indicator=True); bad = {c: ~near(m[c].to_numpy(float), m[c + "_my"].to_numpy(float)) for c in cols}; every = np.any(list(bad.values()), 0)
    f = lambda q: {"rows": int(q.sum()), "all_inputs_same": int((q & ~every).sum()), "differ": {c: int((b & q).sum()) for c, b in bad.items() if (b & q).any()}}
    test = (m["date"] >= pd.Timestamp("2024-07-01")).to_numpy(); out["every_evening"] = {"only_his": int((m["_merge"] != "both").sum()), "since_January_2024": f(np.ones(len(m), bool)), "test_quarters": f(test)}
    night, day, sc = (pd.read_parquet(box.get(p)) for p in (C.R + "night_all_rows.parquet", C.R + "day_all_rows.parquet", "a113_v1/run/scores_to_30_June_2025.parquet")); c2 = C.calendar(night); first, last = c2.get_loc(C.FIRST), c2.get_loc(C.LAST)
    ev = S.all_spikes(S.world(night, day, c2), first, last); ev = ev[ev["mcap"] < S.CAP].reset_index(drop=True); m = m.merge(sc[sc["line"] == "night"][["stock", "date", "A"]], on=["stock", "date"], how="left"); m["w"] = c2.get_indexer(pd.DatetimeIndex(m["date"])) + 1; z = m[(m["w"] >= first) & (m["w"] <= last) & (m["mcap"] < S.CAP) & m["A"].notna()]
    l = S.top(z, [("A", True)], 60).merge(z[["stock", "w", "A", "row"]], on=["stock", "w"]).sort_values("A", ascending=False); w_of = {}
    for s, a, b in zip(ev["stock"], ev["at"], ev["start"]):
        w_of.setdefault(s, []).append((a, b))
    eve = c2[l["w"].to_numpy() - 1] + pd.Timedelta(hours=20, minutes=40); hit = [any(a <= t < b for a, b in w_of.get(s, ())) for s, t in zip(l["stock"], eve)]; top = l["row"].to_numpy()[np.array(hit)][:100]
    g = np.random.default_rng(20261229); q = m["unit"].to_numpy(str); rand = np.concatenate([g.choice(m["row"].to_numpy()[(q == u) & test], 80, replace=False) for u in ("2024Q3", "2024Q4", "2025Q1", "2025Q2")]); at = m["row"].to_numpy(); out["sample_320_random"], out["sample_100_highest_hits"] = f(np.isin(at, rand)), f(np.isin(at, top)); out["hits_among_all_places"] = [int(np.sum(hit)), len(l)]; box.put("compare.json", out)
    # part c: the window of every training row, and labels after everything from the quarter on is turned to nonsense
    out["training"] = {}
    for u in ("2024Q3", "2024Q4", "2025Q1", "2025Q2"):
        fs = M.first_session(rows, u); lab = M.labels_until(rows, fs, cal); day0 = cal[fs]; o = {"first_day_is_the_first_session_of_the_quarter": bool(day0 == cal[cal >= pd.Period(u, "Q").start_time][0])}; wrong = {k: r.copy() for k, r in rows.items()}
        for k in ("night", "day"):
            r = rows[k].iloc[lab[k][0]]; end = r["sess"].to_numpy() + (5 if k == "night" else 4); late = np.zeros(len(r), bool)
            for c in ("first_touch", "first_10", "first_known_touch"):
                late |= (r[c] >= day0).to_numpy()
            o[k] = {"training_rows": len(r), "windows_that_reach_the_quarter": int((end >= fs).sum()), "marks_dated_in_the_quarter": int(late.sum()), "classes": np.bincount(lab[k][1], minlength=5).tolist()}
            x = wrong[k]["sess"].to_numpy() + 5 >= fs; p = np.flatnonzero(x); i = np.arange(len(x)); i[p] = g.permutation(p)
            for c in ("touch30", "already", "sessions_not_covered", "crosses_a_split", "splits_contradict", "first_touch", "first_10", "first_known_touch"):
                wrong[k][c] = wrong[k][c].to_numpy()[i]
        two = M.labels_until(wrong, fs, cal); o["labels_same_after_nonsense"] = bool(all(np.array_equal(a, b) for k in lab for a, b in zip(lab[k], two[k]))); out["training"][u] = o
        if u == "2024Q4":
            keep = lab
    box.put("compare.json", out)
    # his classes against mine, on his rows of the training of Q4 2024
    tr, c, spike = keep["night"]; k = {x: rows[x].iloc[keep[x][0]][["stock", "date", "already", "touch30", "first_touch", "first_known_touch", "first_10", "mcap", "sessions_not_covered", "crosses_a_split", "splits_contradict"]].reset_index(drop=True) for x in ("night", "day")}
    for x in k:
        k[x]["already"] = (k[x]["already"] == 1).astype(float)
    W = S.world(k["night"], k["day"], pd.DatetimeIndex(cal)); mine = pd.concat([pd.DataFrame({"stock": s, "sess": Y.w[Y.night] - 1, "mine": Y.classes()[0][Y.night]}) for s, Y in W.items()]); j = rows["night"].iloc[tr][["stock", "sess"]].assign(his=c).merge(mine, on=["stock", "sess"], how="left"); out["classes_Q4"] = {"rows": len(j), "same": int((j["his"] == j["mine"]).sum()), "table": pd.crosstab(j["his"], j["mine"]).to_dict()}; box.put("compare.json", out)
    # his fit again on this machine, and the same fit on my inputs
    st = M.SETTINGS[2]; te = np.flatnonzero((n["unit"] == "2024Q4").to_numpy()); out["fit_again"] = {}
    ix = own.set_index(["stock", "date"]).reindex(pd.MultiIndex.from_frame(n[["stock", "date"]])); hisX, myX = X["night"][cols].to_numpy("float32"), np.where(np.isfinite(ix[cols].to_numpy(float)), ix[cols].to_numpy(float), np.nan).astype("float32")
    for name, Z in (("his_inputs", hisX), ("my_inputs_his_labels", myX)):
        s = M.chance(M.fit_line(Z, keep["night"], st), Z[te]); out["fit_again"][name] = RF.held(box, pd.DataFrame({"stock": n["stock"].to_numpy()[te], "date": n["date"].to_numpy()[te], "mine": s})); box.put("compare.json", out)
