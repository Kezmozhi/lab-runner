"""Quiet evenings: the count of RULES.md. Reads stored rows of amendment 111's round 2 once and stores one table of totals in the private archive. Public print: one word."""
import json, os, sys
import numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(H, "..", k) for k in ("restart_looks", "fresh_hot", "failed_sparks")]
import restart_looks as T, fresh_hot as F, failed_sparks as S

OUT = "quiet_evenings_v1/result.json"


def evenings(W, L, scores):
    """every quiet evening of a ranked stock under $60M: number and age of the sparks, age of the last touch (0: none in 10 sessions), hits"""
    d = scores[scores["range1"].notna() & (scores["mcap"] < T.CAP)]
    d = pd.DataFrame({"s": W.names.get_indexer(d["stock"]), "w": W.cal.get_indexer(pd.DatetimeIndex(d["date"])) + 1, "at": T.minutes(d["date"]) + T.EVENING, "range1": d["range1"].to_numpy(float)}); d = d[(d["w"] >= L.first) & (d["w"] <= L.last)]
    a = W.a[W.a["night"]].assign(known5=lambda x: x["touch30"] | (~x["broken"] & (x["lost"] == 0)))
    d = d.merge(a[["s", "w", "ten", "touch", "touch30", "already", "broken", "known5"]], on=["s", "w"], how="left", validate="one_to_one"); s, w, at = d["s"].to_numpy(), d["w"].to_numpy(), d["at"].to_numpy(); spark, quiet = S.sessions(W)
    last = W.last_touch(s, at); age = np.where(last >= 0, w - T.session_of(np.maximum(last, 0), W.cal), 0); far, _ = W.cooled(s, at, w, W.Q_past); many, since, seen = (np.zeros(len(d), int) for _ in range(3))
    for k in range(S.BACK, 0, -1):
        x = spark[s, w - k]; many += x; since = np.where(x, k, since); seen += x | quiet[s, w - k]
    free = (last < 0) | (age > S.BACK); again = (far >= 1) & (far <= T.NEAR); calm = quiet[s, w - 1] & ~spark[s, w - 1] & (d["ten"].to_numpy() > at) & ~d["already"].to_numpy(bool) & ~d["broken"].to_numpy(bool) & d["known5"].to_numpy(bool)
    d = d.assign(many=many, since=since, far=np.where(again, far, 0), sparks=free & (seen >= S.SEEN), five=d["touch30"].to_numpy(bool)); d["one"] = d["five"] & (T.session_of(np.where(d["five"], d["touch"], 0), W.cal) == w)
    return d[calm & (d["sparks"] | (d["far"] > 0))].reset_index(drop=True)


def count(L, d):
    n = L.last - L.first + 1; w = d["w"].to_numpy() - L.first; col = lambda k: d[k].to_numpy(); per = lambda m: np.bincount(w[m], minlength=n); many, since, far, sp = col("many"), col("since"), col("far"), col("sparks").astype(bool)
    def rates(m): return {"places": int(m.sum()), "next_session": int((m & col("one")).sum()), "within_5": int((m & col("five")).sum())}
    over = lambda p, q, h="five": F.blocks(np.stack([per(p & col(h)), per(p), per(q & col(h)), per(q)], 1), F.rate)
    def top(m, keys, N=20):
        i = np.flatnonzero(m); o = i[np.lexsort([col("s")[i]] + [k[i] for k in keys] + [w[i]])]; x = w[o]; t = np.zeros(len(d), bool); t[o[np.arange(len(o)) - np.searchsorted(x, x, "left") < N]] = True; return t
    one, re = sp & (many == 1), far > 0; best = top(sp, [-col("range1"), since, -many]); fresh, wide = top(re, [-col("range1"), far]), top(re, [-col("range1")])
    fifth = np.minimum((pd.Series(col("range1")).groupby(d["w"]).rank(pct=True) * 5).to_numpy() // 1, 4).astype(int); three = lambda f: {"within_5": f("five"), "next_session": f("one")}
    out = {"quiet_evenings": {"without_a_touch": rates(sp), "restarts": rates(re)}, "by_failed_sparks": {k: rates(sp & m) for k, m in (("0", many == 0), ("1", many == 1), ("2", many == 2), ("3 or more", many >= 3))}, "one_spark_by_distance": {str(k): rates(one & (since == k)) for k in range(2, S.BACK + 1)},
           "restarts_by_distance": {str(k): rates(re & (far == k)) for k in range(2, T.NEAR + 1)}, "two_or_more_over_none": three(lambda h: over(sp & (many >= 2), sp & (many == 0), h)), "B2": three(lambda h: over(one & (since >= 2) & (since <= 4), one & (since >= 7), h)),
           "R2": three(lambda h: over(re & (far >= 2) & (far <= 4), re & (far >= 7), h)), "C2": three(lambda h: over(best, sp, h)), "lists_of_20": {"most failed sparks": rates(best), "freshest re-starts": rates(fresh), "widest re-starts": rates(wide)},
           "two_or_more_over_none_inside_five_groups_of_range": [over(sp & (many >= 2) & (fifth == k), sp & (many == 0) & (fifth == k)) for k in range(5)]}
    return out, {"B2": S.word(out["B2"]["within_5"], 1.3, 1.1), "R2": S.word(out["R2"]["within_5"], 1.3, 1.1), "C2": S.word(out["C2"]["within_5"], 1.5, 1.2)}


def counts(rows, scores, result, known=True):
    cal = T.calendar(); T.check_calendar(rows, cal); rows = {k: d.assign(sess=cal.get_indexer(pd.DatetimeIndex(d["date"]))) for k, d in rows.items()}
    again = T.reproduce(rows, scores, result) if known else None; night = scores["night"].merge(rows["night"][["stock", "date", "mcap"]], on=["stock", "date"], how="left", validate="one_to_one")
    W = T.World(rows, cal); L = T.Lists(W, cal.get_loc(T.FIRST), cal.get_loc(T.LAST)); one, lines = count(L, evenings(W, L, night))
    return {"note": "Research only, not trading advice. Workshop months, read before: a diagnosis, never a proof. Rules: scripts/quiet_evenings/RULES.md", "round_2_again": again, **one, "lines": lines}


if __name__ == "__main__":
    from huggingface_hub import HfApi, hf_hub_download
    REPO, t = "Kemo2026/microcap-research-archive", os.environ["HF_TOKEN"]; api = HfApi(token=t); F.OUT, F.counts = OUT, counts
    def fetch(p):
        if p not in T.FILES.values():
            raise T.DataError("a file that this count may not open")
        return hf_hub_download(REPO, p, repo_type="dataset", token=t)
    F.main(lambda p: api.file_exists(REPO, p, repo_type="dataset"), fetch, lambda a, b: api.upload_file(path_or_fileobj=a, path_in_repo=b, repo_id=REPO, repo_type="dataset"), "/tmp/result.json"); print("STORED")
