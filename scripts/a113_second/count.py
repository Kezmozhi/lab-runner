"""Part 1: the counts from the stored rows and the stored scores. Totals only."""
import itertools
import numpy as np, pandas as pd, pyarrow.parquet as pq
import spikes as S

R = "a111_rounds_v2/round_2/parts/"
SHUT_DAYS = ["2024-05-27", "2024-06-19", "2024-07-04", "2024-09-02", "2024-11-28", "2024-12-25", "2025-01-01", "2025-01-09", "2025-01-20", "2025-02-17", "2025-04-18", "2025-05-26", "2025-06-19", "2025-07-04"]
FIRST, LAST = pd.Timestamp("2024-07-02"), pd.Timestamp("2025-05-30")


def calendar(night):
    cal = pd.bdate_range("2024-04-01", "2025-07-15").difference(pd.DatetimeIndex(SHUT_DAYS)); seen = pd.DatetimeIndex(np.unique(night["date"]))
    if not seen.equals(cal[cal <= seen.max()]):
        raise ValueError("the calendar and the days of the rows differ")
    return cal


def ranges(box, sids_days):
    """yesterday's range of every row: (high - low) / close before, from the daily prices"""
    P = pq.read_table(box.get("v11r/stage1/prices_daily.parquet"), columns=["sid", "date", "h", "l", "c"], filters=[("date", ">=", pd.Timestamp("2024-02-01")), ("date", "<=", pd.Timestamp("2025-06-30"))]).to_pandas()
    P["sid"] = P["sid"].astype(str); P["date"] = P["date"].astype("datetime64[ns]"); P = P.sort_values(["sid", "date"]).drop_duplicates(["sid", "date"], keep="last"); P["rng"] = (P["h"] - P["l"]) / P.groupby("sid")["c"].shift(1)
    U = pq.read_table(box.get("v11r/stage1/universe_daily.parquet"), columns=["stock_id", "sid", "date", "sec_type", "is_dup", "spac_shell", "member", "mcap"], filters=[("date", ">=", pd.Timestamp("2024-04-01")), ("date", "<=", pd.Timestamp("2025-06-30"))]).to_pandas()
    U["sid"], U["stock_id"], U["date"] = U["sid"].astype(str), U["stock_id"].astype(str), U["date"].astype("datetime64[ns]")
    U = U[(U["sec_type"] == "common") & ~U["is_dup"].astype(bool) & ~U["spac_shell"].fillna(False).astype(bool) & (U["member"] == "in") & ~(U["mcap"] >= 3e8)].sort_values(["stock_id", "date", "sid"]).drop_duplicates(["stock_id", "date"], keep="last")
    x = U.merge(P[["sid", "date", "rng"]], on=["sid", "date"], how="left").rename(columns={"stock_id": "stock"})
    return sids_days.merge(x[["stock", "date", "rng"]], on=["stock", "date"], how="left")["rng"].to_numpy(float), len(x)


def main(box):
    night, day, ns = (pd.read_parquet(box.get(R + k)) for k in ("night_all_rows.parquet", "day_all_rows.parquet", "night_scores.parquet")); sc = pd.read_parquet(box.get("a113_v1/run/scores_to_30_June_2025.parquet"))
    cal = calendar(night); first, last = cal.get_loc(FIRST), cal.get_loc(LAST); out = {"sessions": int(last - first + 1), "rows": {"night": len(night), "day": len(day), "scores": len(sc)}, "readings": {}}
    night = night.sort_values(["stock", "date"]).reset_index(drop=True); night["w"] = cal.get_indexer(pd.DatetimeIndex(night["date"])) + 1
    night["rng"], n_lines = ranges(box, night[["stock", "date"]])
    stored = night[["stock", "date"]].merge(ns[["stock", "date", "range1"]].assign(there=True), on=["stock", "date"], how="left"); night["ranked2"] = stored["there"].eq(True).to_numpy(); a, b = night["rng"].to_numpy(), stored["range1"].to_numpy(float)
    out["range"] = {"lines": n_lines, "stored": int(np.isfinite(b).sum()), "same": int(np.isclose(a, b, rtol=1e-5, atol=1e-7)[np.isfinite(b)].sum()), "rows_without": int(np.isnan(a).sum()), "ranked_without_stored": int((night["ranked2"] & ~np.isfinite(b)).sum())}
    s = sc[sc["line"] == "night"]; night = night.merge(s[["stock", "date", "A", "B"]], on=["stock", "date"], how="left"); inside = (night["w"] >= first) & (night["w"] <= last)
    out["scores"] = {"night_rows_in_the_window": int(inside.sum()), "with_A": int(night.loc[inside, "A"].notna().sum()), "scored_rows_without_a_stored_row": int((~pd.MultiIndex.from_frame(s[["stock", "date"]]).isin(pd.MultiIndex.from_frame(night[["stock", "date"]]))).sum()), "equal_scores_in_a_session": int(night[inside & night["A"].notna()].duplicated(["w", "A"]).sum())}
    for name, x in {"evening to the next session alone": (False, False), "full day quiet": (True, False), "start on its day": (False, True), "both": (True, True)}.items():
        S.FULL_DAY_QUIET, S.START_ON_ITS_DAY = x
        W = S.world(night, day, cal); ev = S.all_spikes(W, first, last); all_ = len(ev); ev = ev[ev["mcap"] < S.CAP].reset_index(drop=True); q = S.restart_state(W, night, cal); d = pd.concat([night, q], axis=1); d = d[inside & (d["mcap"] < S.CAP)]
        out.setdefault("rows_already", int((night["already"] == 1).sum())); out.setdefault("already_and_touching", int(((night["already"] == 1) & (night["touch30"] == 1)).sum()))
        o = {"spikes_all_sizes": all_, "spikes_under_60M": len(ev), "restarts": int(ev["restart"].sum()), "by_rule_2": int(ev["by_rule_2"].sum()), "lists": {}}
        for pool in ("ranked_in_round_2", "every_row"):
            x = d if pool == "every_row" else d[d["ranked2"]]; c = x[x["rested"] & (x["far"] <= S.NEAR)]
            L = {"A": (x[x["A"].notna()], [("A", True)]), "B": (x[x["B"].notna()], [("B", True)]), "restart_widest": (c, [("rng", True)]), "restart_freshest": (c, [("far", False), ("rng", True)]), "restart_not_begun": (c[c["not_begun"]], [("rng", True)]), "range": (x[x["rng"].notna()], [("rng", True)])}
            got, o["lists"][pool] = {}, {}
            for k, (t, keys) in L.items():
                t = t.assign(rng=t["rng"].fillna(-1))
                for n in (20, 60, 100):
                    l = S.top(t, keys, n); g = got[k, n] = S.named(l, ev, cal)
                    o["lists"][pool]["%s_%d" % (k, n)] = {"places": len(l), "stocks": int(l["stock"].nunique()), "before_10": int(g[0].sum()), "before_30": int(g[1].sum()), "by_quarter": {str(u): int(v) for u, v in pd.Series(g[0]).groupby(cal[ev["w"]].to_period("Q")).sum().items()}}
            o["lists"][pool]["differences"] = {"%s_less_%s_%d" % (a, b, n): S.interval(got[a, n][0], got[b, n][0], ev["w"], first, last) for a, b in itertools.product("AB", ("restart_freshest", "restart_not_begun")) for n in (20, 60)}
        out["readings"][name] = o
    box.put("count.json", out)
    box.put("count_short.json", {k: {"spikes": v["spikes_under_60M"], "all": v["spikes_all_sizes"], "restarts": v["restarts"], **{p + " " + n: [x["before_10"], x["before_30"]] for p, q in v["lists"].items() for n, x in q.items() if n != "differences"}} for k, v in out["readings"].items()})
