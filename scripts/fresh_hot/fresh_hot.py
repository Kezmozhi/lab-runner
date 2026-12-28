"""Freshest re-starts first, and hot days: the two counts of RULES.md. Reads stored rows of amendment 111's round 2 once and stores one table of totals in the private archive. Public print: one word."""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "restart_looks"))
import restart_looks as T

OUT, KNOWN = "fresh_hot_v1/result.json", (8068, 1396)
FRESH, OLD, PLACES, BACK, MOST, FEW, SEED = (2, 4), (7, 10), (20, 60, 100), 20, 15, 25, 20261229


def blocks(sums, f, draws=2000):
    """f of the total sums per column with its 90% interval; sums: sessions x columns, blocks of 5 sessions in a row drawn anew"""
    sums = np.asarray(sums, float); k = np.arange(len(sums)) // 5; b = np.zeros((k[-1] + 1, sums.shape[1])); np.add.at(b, k, sums)
    g = np.random.default_rng(SEED).integers(0, len(b), (draws, len(b))); x = np.array([f(v) for v in b[g].sum(1)], float); x = x[np.isfinite(x)]
    p = f(sums.sum(0))
    return [float(p), float(np.percentile(x, 5)), float(np.percentile(x, 95))] if np.isfinite(p) and len(x) >= 0.9 * draws else None


def rate(v):
    """(first over second) over (third over fourth)"""
    return (v[0] / v[1]) / (v[2] / v[3]) if v[1] and v[2] and v[3] else np.nan


def line(x):
    return "open" if x is None else "yes" if x[0] >= 1.5 and x[1] > 1.2 else "no" if x[2] < 1.5 else "open"


def pool(W, scores):
    """the candidates of restart_looks under $60M with their distance"""
    C = T.candidates(W, scores); C = C[C["mcap"] < T.CAP].reset_index(drop=True)
    return C.assign(far=W.cooled(C["s"].to_numpy(), C["at"].to_numpy(), C["w"].to_numpy(), W.Q_past)[0])


def question_1(W, L, ev, C):
    n = L.last - L.first + 1; c = C[(C["w"] >= L.first) & (C["w"] <= L.last)].reset_index(drop=True); win = L.windows(ev); (a, b, _), _ = win; ok = (b >= a) & (b == np.searchsorted(L.eve, ev["start"], "left") - 1)      # a start after the last session belongs to no evening here
    hit = pd.MultiIndex.from_arrays([c["s"], c["w"]]).isin(list(zip(ev["s"].to_numpy()[ok], b[ok]))); w, far = c["w"].to_numpy() - L.first, c["far"].to_numpy()
    per = lambda m: np.bincount(w[m], minlength=n)
    def group(x, y):
        p, q = (far >= x[0]) & (far <= x[1]), (far >= y[0]) & (far <= y[1])
        return blocks(np.stack([per(p & hit), per(p), per(q & hit), per(q)], 1), rate)
    out = {"candidate_evenings": int(len(c)), "hits": int(hit.sum()), "by_distance": {str(d): {"candidate_evenings": int((far == d).sum()), "hits": int(hit[far == d].sum())} for d in range(1, T.NEAR + 1)},
           "2_to_4_over_7_to_10": group(FRESH, OLD), "3_to_4_over_7_to_10": group((3, 4), OLD), "lists": {}}
    s, rng = c["s"].to_numpy(), c["range1"].to_numpy(); orders = {"widest range first": np.lexsort((s, -rng, w)), "freshest first": np.lexsort((s, -rng, far, w))}
    for N in PLACES:
        got = {}
        for k, o in orders.items():
            M, x = np.zeros(L.shape, bool), w[o]; t = o[np.arange(len(o)) - np.searchsorted(x, x, "left") < N]; M[s[t], c["w"].to_numpy()[t]] = True; got[k] = (int(len(t)), *L.caught(M, None, ev, win))
        old, new = (got[k] for k in orders); e = ev["w"].to_numpy() - L.first; day = lambda g: np.bincount(e[g], minlength=n)
        out["lists"][str(N)] = {**{k: {"places": g[0], "before_10": int(g[1].sum()), "before_30": int(g[2].sum())} for k, g in got.items()}, "freshest_over_widest": blocks(np.stack([day(new[1]), day(old[1])], 1), lambda v: v[0] / v[1] if v[1] else np.nan)}
    x = out["lists"]["60"]["freshest_over_widest"]
    return out, {"A": line(out["2_to_4_over_7_to_10"]), "B": "open" if x is None else "yes" if x[0] >= 1.1 and x[1] > 1 else "no" if x[2] < 1.1 else "open"}


def question_2(W, L, ev, C):
    """ev: spikes from BACK + 1 sessions before the first evening on"""
    n = L.last - L.first + 1; s, start, touch = (ev[k].to_numpy() for k in ("s", "start", "touch")); eve = L.eve                  # eve[w] = 20:40 of the evening before session w
    w_touch, w_start = np.searchsorted(eve, touch, "left"), np.searchsorted(eve, start, "left") - 1                               # the first evening that knows the touch; the last evening before the start
    heat = np.bincount(np.clip(w_touch, 0, len(eve)), minlength=len(eve) + 1)[:len(eve)]; inside = {}
    for i, w in zip(s, w_touch):
        inside.setdefault(int(w), set()).add(int(i))
    after = np.zeros(len(eve))
    for i, w in zip(s, w_start):
        if 0 <= w < len(eve) and int(i) not in inside.get(int(w), ()):
            after[w] += 1
    kind = np.zeros(len(eve), int); W_ = np.arange(L.first, L.last + 1)
    for w in W_:
        past = heat[w - BACK:w]; kind[w] = 1 if (past < heat[w]).sum() >= MOST else -1 if (past > heat[w]).sum() >= MOST else 0
    month = pd.Series(heat[W_]).groupby(W.cal[W_ - 1].to_period("M").to_numpy()).rank(pct=True).to_numpy(); quarter = np.where(month > 0.75, 1, np.where(month <= 0.25, -1, 0))
    def over(k):
        h, c = k == 1, k == -1; return blocks(np.stack([after[W_] * h, h, after[W_] * c, c], 1), rate)
    c = C[(C["w"] >= L.first) & (C["w"] <= L.last)]; o = np.lexsort((c["s"], -c["range1"], c["w"])); x = c["w"].to_numpy()[o]; t = o[np.arange(len(o)) - np.searchsorted(x, x, "left") < 60]; rows = set(zip(c["s"].to_numpy()[t], c["w"].to_numpy()[t]))
    first = np.searchsorted(eve, ev["at"], "left"); hit = np.array([w >= f and (i, w) in rows for i, w, f in zip(s, w_start, first)], bool); places = np.bincount(c["w"].to_numpy()[t], minlength=len(eve)); hits = np.bincount(w_start[hit], minlength=len(eve))
    out = {"evenings": int(n), "hot_over_cold": over(kind[W_]), "inside_the_month_top_over_bottom_quarter": over(quarter), "kinds": {}}
    for name, k in (("hot", 1), ("middle", 0), ("cold", -1)):
        m = W_[kind[W_] == k]; out["kinds"][name] = {"evenings": int(len(m)), "heat": int(heat[m].sum()), "spikes_of_other_stocks_next": int(after[m].sum()), "restart_places": int(places[m].sum()), "restart_hits_next_session": int(hits[m].sum())}
    few = min(out["kinds"]["hot"]["evenings"], out["kinds"]["cold"]["evenings"]) < FEW
    return out, {"C": "open" if few else line(out["hot_over_cold"])}


def counts(rows, scores, result, known=KNOWN):
    cal = T.calendar(); T.check_calendar(rows, cal); rows = {k: d.assign(sess=cal.get_indexer(pd.DatetimeIndex(d["date"]))) for k, d in rows.items()}
    again = T.reproduce(rows, scores, result) if known else None
    scores = {k: s.merge(rows[k][["stock", "date", "mcap"]], on=["stock", "date"], how="left", validate="one_to_one") for k, s in scores.items()}
    first, last = cal.get_loc(T.FIRST), cal.get_loc(T.LAST); W = T.World(rows, cal); L = T.Lists(W, first, last); small = lambda e: e[e["mcap"] < T.CAP].reset_index(drop=True)
    ev, more, C = small(W.spikes(first, last)), small(W.spikes(first - BACK - T.WINDOW - 1, last)), pool(W, scores["night"])
    one, a = question_1(W, L, ev, C); two, b = question_2(W, L, more, C)
    if known and (len(ev), one["lists"]["60"]["widest range first"]["before_10"]) != tuple(known):
        raise T.NotReproducedError("restart_looks")
    return {"note": "Research only, not trading advice. Workshop months, read before: a diagnosis, never a proof. Rules: scripts/fresh_hot/RULES.md", "round_2_again": again, "spikes_under_60M": int(len(ev)), "question_1": one, "question_2": two, "lines": {**a, **b}}


def main(exists, get, put, out):
    if exists(OUT):
        raise T.DoneBeforeError
    text = json.dumps(counts(*T.load(get)), indent=1, allow_nan=False)
    with open(out, "w") as f:
        f.write(text)
    if exists(OUT):
        raise T.DoneBeforeError
    put(out, OUT)


if __name__ == "__main__":
    from huggingface_hub import HfApi, hf_hub_download
    REPO, t = "Kemo2026/microcap-research-archive", os.environ["HF_TOKEN"]; api = HfApi(token=t)
    def fetch(p):
        if p not in T.FILES.values():
            raise T.DataError("a file that this count may not open")
        return hf_hub_download(REPO, p, repo_type="dataset", token=t)
    main(lambda p: api.file_exists(REPO, p, repo_type="dataset"), fetch, lambda a, b: api.upload_file(path_or_fileobj=a, path_in_repo=b, repo_id=REPO, repo_type="dataset"), "/tmp/result.json"); print("STORED")
