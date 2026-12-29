"""Is a named spike a spike? Closes that the bars do not confirm, spikes that jump over the +10% line, and share counts first filed after the night. Totals only; nothing here is a new list."""
import numpy as np, pandas as pd, pyarrow.parquet as pq
import build as U, count as C, prints as B, raw as R, spikes as S


def last_regular(box, codes, key, rc, pv):
    out = []
    for p in R.bars_paths("2024-07", "2025-05"):
        b, _, _ = B.month(box.get(p), codes, key, rc, pv); box.drop(p); m = b["t"] % 1440; d = b["t"] // 1440; half = np.isin(d, list(B.HALF)); end = np.where(half, 780, 960); k = b["stock"].astype(np.int64) * 100000 + d
        for name, w in (("before", (m >= 570) & (m < end)), ("at", m == end)):
            i = np.flatnonzero(w); o = i[np.lexsort((b["t"][i], k[i]))]; j = np.append(k[o][1:] != k[o][:-1], True) if len(o) else np.array([], bool); out.append(pd.DataFrame({"key": k[o][j], "what": name, "c": b["c"][o][j]}))
    return pd.concat(out).drop_duplicates(["key", "what"], keep="last").pivot(index="key", columns="what", values="c")


def main(box):
    night, day, sc = (pd.read_parquet(box.get(p)) for p in (C.R + "night_all_rows.parquet", C.R + "day_all_rows.parquet", "a113_v1/run/scores_to_30_June_2025.parquet")); cal = C.calendar(night); first, last = cal.get_loc(C.FIRST), cal.get_loc(C.LAST); night = night.sort_values(["stock", "date"]).reset_index(drop=True); night["w"] = cal.get_indexer(pd.DatetimeIndex(night["date"])) + 1
    night["rng"], _ = C.ranges(box, night[["stock", "date"]]); W = S.world(night, day, cal); ev = S.all_spikes(W, first, last); ev = ev[ev["mcap"] < S.CAP].reset_index(drop=True); d = pd.concat([night, S.restart_state(W, night, cal)], axis=1).merge(sc[sc["line"] == "night"][["stock", "date", "A"]], on=["stock", "date"]); d = d[(d["w"] >= first) & (d["w"] <= last) & (d["mcap"] < S.CAP)]
    r = d[d["rested"] & (d["far"] <= S.NEAR) & d["not_begun"] & d["rng"].notna()]; L = {"A": S.top(d, [("A", True)], 60), "not_begun": S.top(r, [("rng", True)], 60)}; hit = {k: S.named(x, ev, cal) for k, x in L.items()}
    codes = {s: k for k, s in enumerate(sorted(set(night["stock"])))}; key = night["stock"].map(codes).to_numpy(np.int64) * 100000 + U.num(night["date"]); o = np.argsort(key); z = last_regular(box, codes, key[o], night["close"].to_numpy(float)[o], np.full(len(key), np.nan)); close = pd.Series(night["close"].to_numpy(float), index=key)
    # the close that the spike is measured from: that of the evening before its first list day
    e = ev["stock"].map(codes).to_numpy(np.int64) * 100000 + U.num(cal[ev["w"].to_numpy() - 1]); c, b, at = close.reindex(e).to_numpy(), z["before"].reindex(e).to_numpy(), z["at"].reindex(e).to_numpy(); real = np.fmin(b, at); out = {"spikes": len(ev), "rows": {}}
    T, F = ev["touch"].to_numpy("datetime64[ns]"), ev["start"].to_numpy("datetime64[ns]"); minute = (T - T.astype("datetime64[D]")) / np.timedelta64(1, "m"); marks = {"close_10_percent_under_all_last_bars": c < real / 1.1, "close_20_percent_under": c < real / 1.2, "no_bar_near_the_close": np.isnan(real), "start_and_touch_in_the_same_bar": T == F, "touch_before_9_30": minute < 570, "touch_in_the_first_bar_of_4_00": minute < 245}
    for k in ("all", "A", "not_begun"):
        h = np.ones(len(ev), bool) if k == "all" else hit[k][0]; out["rows"][k] = {"spikes": int(h.sum()), **{n: int((m & h).sum()) for n, m in marks.items()}}
    bad = marks["close_10_percent_under_all_last_bars"] | marks["start_and_touch_in_the_same_bar"]; out["without_false_closes_and_jumps"] = {"spikes": int((~bad).sum()), **{k: int((hit[k][0] & ~bad).sum()) for k in hit}}
    a, n = hit["A"][0], hit["not_begun"][0]; w = ev["w"].to_numpy(); out["difference_there"] = S.interval(a[~bad], n[~bad], w[~bad], first, last); out["difference"] = S.interval(a, n, w, first, last)
    # share counts that a filing named only after the night
    q = pq.read_table(box.get(R.S1 + "universe_daily.parquet"), columns=["stock_id", "sid", "date", "cik", "shares", "sec_type", "is_dup", "spac_shell", "member", "mcap"], filters=[("date", ">=", pd.Timestamp("2024-07-01")), ("date", "<=", pd.Timestamp("2025-05-30")), ("sec_type", "=", "common"), ("member", "=", "in")]).to_pandas(); q["stock"], q["date"] = q["stock_id"].astype(str), q["date"].astype("datetime64[ns]"); q = q[~q["is_dup"].astype(bool) & ~q["spac_shell"].fillna(False).astype(bool)].sort_values(["stock", "date", "sid"]).drop_duplicates(["stock", "date"], keep="last"); q["key"] = np.rint(np.log(q["shares"].astype(float)) * 1e6)
    G = pq.read_table(box.get(R.S1 + "fin_facts.parquet"), columns=["cik", "unit", "value", "filed"], filters=[("unit", "=", "shares")]).to_pandas(); G = G[G["value"] > 0]; G["key"] = np.rint(np.log(G["value"]) * 1e6); G = G.groupby(["cik", "key"])["filed"].min().rename("filed").reset_index(); q = q.merge(G, on=["cik", "key"], how="left"); late = q[q["filed"] > q["date"]][["stock", "date"]].assign(late=True)
    m = d.merge(late, on=["stock", "date"], how="left"); m["late"] = m["late"].eq(True); names = set(late["stock"]); keep = ~ev["stock"].isin(names).to_numpy(); m2, r2 = m[~m["stock"].isin(names)], r[~r["stock"].isin(names)]; x, y = S.named(S.top(m2, [("A", True)], 60), ev[keep], cal)[0], S.named(S.top(r2, [("rng", True)], 60), ev[keep], cal)[0]
    out["share_counts_first_filed_later"] = {"rows": int(m["late"].sum()), "stocks": len(names), "places_of_A_on_such_rows": int(L["A"].merge(late.assign(w=cal.get_indexer(pd.DatetimeIndex(late["date"])) + 1), on=["stock", "w"]).shape[0]), "without_these_stocks": {"spikes": int(keep.sum()), "A": int(x.sum()), "not_begun": int(y.sum())}}
    # every quarter apart
    qn = cal[ev["w"]].to_period("Q").astype(str); out["quarters"] = {u: [int((qn == u).sum()), int(a[qn == u].sum()), int(n[qn == u].sum())] for u in np.unique(qn)}; box.put("checks.json", out)
