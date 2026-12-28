"""Twenty new names a day: the count of RULES.md. Reads stored rows of round 2 once and stores totals. Public print: one word."""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "restart_looks"))
import restart_looks as T

OUT, DEPTHS, PAUSE, SEED = "new_names_v1/result.json", (10, 20, 50, 100), 4, 20261228


def shown(order, n, names, pause):
    """order: per day the stock numbers, best first. The marks (day x stock) of the first n; with a pause a stock shown in the last `pause` days is skipped"""
    M, last = np.zeros((len(order), names), bool), np.full(names, -10 ** 6)
    for d, x in enumerate(order):
        x = x[d - last[x] > pause][:n]; M[d, x] = True; last[x] = d
    return M


def caught(M, first, end, who):
    c = np.concatenate([np.zeros((1, M.shape[1]), np.int32), M.cumsum(0, dtype=np.int32)]); e = np.maximum(end, first - 1)
    return int((c[e + 1, who] > c[first, who]).sum())


def one_line(rows, scores, line, draws=20):
    minute = T.MORNING if line == "day" else T.EVENING; s = scores[scores["V1"].notna()]; days = np.sort(s.loc[s["base"] == "dxt", "date"].unique() if line == "day" else s["date"].unique())
    s = s.assign(V1=T.place(s, "V1"), V4=T.place(s, "V4"))[s["date"].isin(days)].merge(rows[["stock", "date", "touch30", "already"]], on=["stock", "date"], how="left", validate="one_to_one")
    ev = T.round2_events(rows, days, minute); ev = ev[ev["mcap"] < T.CAP]; at = T.minutes(days) + minute; first, last = np.searchsorted(at, ev["at"], "left"), np.searchsorted(at, ev["touch"], "right") - 1; before = np.minimum(np.searchsorted(at, ev["start"], "left") - 1, last)
    names = pd.Index(np.sort(rows["stock"].unique())); who = names.get_indexer(ev["stock"]); out = {"events": int(len(ev)), "days": int(len(days))}; rng = np.random.default_rng(SEED)
    hit = np.zeros((len(days), len(names)), bool); t = s[(s["touch30"] == 1) & (s["already"] != 1)]; hit[np.searchsorted(days, t["date"].to_numpy()), names.get_indexer(t["stock"])] = True

    def table(order, pause):
        r = {}
        for n in DEPTHS:
            M = shown(order, n, len(names), pause); W = M.cumsum(0, dtype=np.int32); W[5:] -= W[:-5].copy() if len(W) > 5 else 0
            r[str(n)] = {"before_10": caught(M, first, before, who), "before_30": caught(M, first, last, who), "shown": int(M.sum()), "of_them_touch_30": float(hit[M].mean()) if M.any() else None, "different_names_on_five_lists": float((W[4:] > 0).sum(1).mean()) if len(W) > 4 else None}
        return r
    for v in ("V4", "V1", "range1"):
        for kind in ("fresh_rows", "all_rows"):
            x = s[s[v].notna() & (s["fresh"].astype(bool) | (kind == "all_rows"))].sort_values(["date", v, "stock"], ascending=[True, False, True], kind="stable"); d, k = np.searchsorted(days, x["date"].to_numpy()), names.get_indexer(x["stock"]); a = np.searchsorted(d, np.arange(len(days) + 1))
            order = [k[a[i]:a[i + 1]] for i in range(len(days))]; r = out.setdefault(v, {})[kind] = {"plain": table(order, 0), "pause": table(order, PAUSE)}
            if v == "V4":
                z = [table([rng.permutation(o) for o in order], PAUSE) for _ in range(draws)]
                r["random_with_pause"] = {n: {c: [float(np.mean([y[n][c] for y in z])), float(np.percentile([y[n][c] for y in z], 95))] for c in ("before_10", "before_30")} for n in map(str, DEPTHS)}
    return out


def counts(rows, scores, result, draws=20):
    cal = T.calendar(); T.check_calendar(rows, cal); rows = {k: d.assign(sess=cal.get_indexer(pd.DatetimeIndex(d["date"]))) for k, d in rows.items()}
    out = {"round_2_again": T.reproduce(rows, scores, result), "day": one_line(rows["day"], scores["day"], "day", draws), "night": one_line(rows["night"], scores["night"], "night", draws)}
    x = out["day"]["V4"]["fresh_rows"]; a, b, c = x["pause"]["20"]["before_10"], x["plain"]["20"]["before_10"], x["random_with_pause"]["20"]["before_10"][0]
    out["lines"] = {"1.3_times_the_plain_list": bool(a >= 1.3 * b), "2_times_the_random_list": bool(a >= 2 * c)}; out["answer"] = "propose the pause" if all(out["lines"].values()) else "closed"
    return out


if __name__ == "__main__":
    from huggingface_hub import HfApi, hf_hub_download
    REPO, t = "Kemo2026/microcap-research-archive", os.environ["HF_TOKEN"]; api = HfApi(token=t)
    if api.file_exists(REPO, OUT, repo_type="dataset"):
        raise T.DoneBeforeError
    def fetch(p):
        if p not in T.FILES.values():
            raise T.DataError("a file that this count may not open")
        return hf_hub_download(REPO, p, repo_type="dataset", token=t)
    json.dump(counts(*T.load(fetch)), open("/tmp/new_names.json", "w"), indent=1, allow_nan=False)
    api.upload_file(path_or_fileobj="/tmp/new_names.json", path_in_repo=OUT, repo_id=REPO, repo_type="dataset"); print("STORED")
