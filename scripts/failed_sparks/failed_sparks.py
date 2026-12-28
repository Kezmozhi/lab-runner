"""Failed sparks before the real spike: the count of RULES.md. Reads stored rows of amendment 111's round 2 once and stores one table of totals in the private archive. Public print: one word."""
import json, os, sys
import numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(H, "..", "restart_looks"), os.path.join(H, "..", "fresh_hot")]
import restart_looks as T
import fresh_hot as F

OUT, SPIKES, BACK, SEEN = "failed_sparks_v1/result.json", 8068, 10, 8


def sessions(W):
    """per stock and session: did it print 10% above the close before (spark), and was it seen whole and quiet"""
    n = len(W.cal); a = W.a; q = a[a["night"] & ~a["broken"] & (a["w"] < n)]; spark = np.zeros((len(W.names), n), bool)
    spark[q["s"], q["w"]] = q["ten"].to_numpy() < W.T[q["w"].to_numpy()] + T.NIGHT_END
    return spark, np.diff(W.Q_past, axis=1) > 0


def evenings(W, L, scores):
    """the stock-evenings that are counted, with the number of failed sparks and the sessions since the last one (0 without one)"""
    d = scores[scores["range1"].notna() & (scores["mcap"] < T.CAP)]
    d = pd.DataFrame({"s": W.names.get_indexer(d["stock"]), "w": W.cal.get_indexer(pd.DatetimeIndex(d["date"])) + 1, "at": T.minutes(d["date"]) + T.EVENING, "range1": d["range1"].to_numpy(float)})
    d = d[(d["w"] >= L.first) & (d["w"] <= L.last)].reset_index(drop=True); s, w = d["s"].to_numpy(), d["w"].to_numpy(); spark, quiet = sessions(W)
    last = W.last_touch(s, d["at"].to_numpy()); free = (last < 0) | (w - T.session_of(np.maximum(last, 0), W.cal) > BACK)
    many, since, seen = np.zeros(len(d), int), np.zeros(len(d), int), np.zeros(len(d), int)
    for k in range(BACK, 0, -1):                                                             # from the oldest session to the one just ended
        x = spark[s, w - k]; many += x; since = np.where(x, k, since); seen += x | quiet[s, w - k]
    d = d.assign(many=many, since=since)[free & (seen >= SEEN) & quiet[s, w - 1] & ~spark[s, w - 1]]
    return d.reset_index(drop=True)


def word(x, line, low):
    return "open" if x is None else "yes" if x[0] >= line and x[1] > low else "no" if x[2] < line else "open"


def count(W, L, ev, d):
    n = L.last - L.first + 1; win = L.windows(ev); (a, b, _), _ = win; ok = (b >= a) & (b == np.searchsorted(L.eve, ev["start"], "left") - 1)
    hit = pd.MultiIndex.from_arrays([d["s"], d["w"]]).isin(list(zip(ev["s"].to_numpy()[ok], b[ok]))); w, many, since = d["w"].to_numpy() - L.first, d["many"].to_numpy(), d["since"].to_numpy()
    per = lambda m: np.bincount(w[m], minlength=n)
    over = lambda p, q: F.blocks(np.stack([per(p & hit), per(p), per(q & hit), per(q)], 1), F.rate)
    groups = {"0": many == 0, "1": many == 1, "2": many == 2, "3 or more": many >= 3}
    out = {"stock_evenings": int(len(d)), "hits": int(hit.sum()), "by_failed_sparks": {k: {"stock_evenings": int(m.sum()), "hits": int((m & hit).sum())} for k, m in groups.items()},
           "one_spark_by_distance": {str(k): {"stock_evenings": int(((many == 1) & (since == k)).sum()), "hits": int(((many == 1) & (since == k) & hit).sum())} for k in range(2, BACK + 1)},
           "A_two_or_more_over_none": over(many >= 2, many == 0), "B_2_to_4_over_7_to_10": over((many == 1) & (since >= 2) & (since <= 4), (many == 1) & (since >= 7)), "C_lists": {}}
    fifth = np.minimum((pd.Series(d["range1"]).groupby(d["w"]).rank(pct=True) * 5).to_numpy() // 1, 4).astype(int)
    out["A_inside_five_groups_of_range"] = [over((many >= 2) & (fifth == k), (many == 0) & (fifth == k)) for k in range(5)]
    s, o = d["s"].to_numpy(), np.lexsort((d["s"], -d["range1"], since, -many, w)); x = w[o]; e = ev["w"].to_numpy() - L.first
    for N in (20, 60):
        t = o[np.arange(len(o)) - np.searchsorted(x, x, "left") < N]; M = np.zeros(L.shape, bool); M[s[t], d["w"].to_numpy()[t]] = True; g = L.caught(M, None, ev, win); rate = F.blocks(np.stack([np.bincount(e[g[0]], minlength=n), per(t)], 1), lambda v: 100 * v[0] / v[1] if v[1] else np.nan)
        out["C_lists"][str(N)] = {"places": int(len(t)), "before_10": int(g[0].sum()), "before_30": int(g[1].sum()), "per_100_before_10": rate}
    out["any_name_per_100_next_session"] = float(100 * hit.mean()) if len(d) else None
    return out, {"A": word(out["A_two_or_more_over_none"], 1.5, 1.2), "B": word(out["B_2_to_4_over_7_to_10"], 1.3, 1.1), "C": word(out["C_lists"]["20"]["per_100_before_10"], 6, 5)}


def counts(rows, scores, result, known=SPIKES):
    cal = T.calendar(); T.check_calendar(rows, cal); rows = {k: d.assign(sess=cal.get_indexer(pd.DatetimeIndex(d["date"]))) for k, d in rows.items()}
    again = T.reproduce(rows, scores, result) if known else None
    night = scores["night"].merge(rows["night"][["stock", "date", "mcap"]], on=["stock", "date"], how="left", validate="one_to_one")
    first, last = cal.get_loc(T.FIRST), cal.get_loc(T.LAST); W = T.World(rows, cal); L = T.Lists(W, first, last); ev = W.spikes(first, last); ev = ev[ev["mcap"] < T.CAP].reset_index(drop=True)
    if known and len(ev) != known:
        raise T.NotReproducedError("restart_looks")
    d = evenings(W, L, night); one, lines = count(W, L, ev, d); far = ev["far"].to_numpy()
    return {"note": "Research only, not trading advice. Workshop months, read before: a diagnosis, never a proof. Rules: scripts/failed_sparks/RULES.md", "round_2_again": again, "spikes_under_60M": int(len(ev)), "of_them_restarts_within_10": int(((far >= 1) & (far <= T.NEAR)).sum()), **one, "lines": lines}


if __name__ == "__main__":
    from huggingface_hub import HfApi, hf_hub_download
    REPO, t = "Kemo2026/microcap-research-archive", os.environ["HF_TOKEN"]; api = HfApi(token=t); F.OUT, F.counts = OUT, counts
    def fetch(p):
        if p not in T.FILES.values():
            raise T.DataError("a file that this count may not open")
        return hf_hub_download(REPO, p, repo_type="dataset", token=t)
    F.main(lambda p: api.file_exists(REPO, p, repo_type="dataset"), fetch, lambda a, b: api.upload_file(path_or_fileobj=a, path_in_repo=b, repo_id=REPO, repo_type="dataset"), "/tmp/result.json"); print("STORED")
