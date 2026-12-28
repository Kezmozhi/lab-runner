"""Low morning price: the count of RULES.md. Public print: one word."""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "restart_looks"))
import restart_looks as T

OUT = "low_base_v1/result.json"


def line_of(rows, scores, line):
    minute = T.MORNING if line == "day" else T.EVENING; s = scores[scores["V1"].notna()]; days = np.sort(s.loc[s["base"] == "dxt", "date"].unique() if line == "day" else s["date"].unique())
    t = rows[rows["date"].isin(days) & (rows["touch30"] == 1) & (rows["already"] != 1)]; no = lambda d: ~(T.minutes(d["first_10"]) <= T.minutes(d["first_touch"]))
    small = (t["mcap"] < T.CAP).to_numpy(); n = no(t); out = {"touching_rows_under_60M": int(small.sum()), "of_them_never_10_above": int((n & small).sum())}
    d = t.sort_values(["stock", "sess"]); d = d[(d["stock"] != d["stock"].shift()) | (d["sess"] - d["sess"].shift() > T.WINDOW - 1)]; assert len(d) == len(T.round2_events(rows, days, minute))
    e = d[d["mcap"] < T.CAP]; n = no(e); out.update(new_spikes=int(len(e)), never_10_above=int(n.sum()), share=float(n.mean()))
    c = np.digitize(e["mcap"], [5e6, 2e7]); out["by_market_value"] = {k: [int((c == i).sum()), int((n & (c == i)).sum())] for i, k in enumerate(("under $5M", "$5M to $20M", "$20M to $60M"))}
    s = s[s["date"].isin(days)]; s = s.assign(p=T.place(s, "V4")); s = s[s["fresh"].astype(bool)].sort_values(["date", "p", "stock"], ascending=[True, False, True], kind="stable"); top = s[s.groupby("date").cumcount() < 20]
    at = T.minutes(days) + minute; g = {k: at[np.searchsorted(days, np.sort(v.to_numpy()))] for k, v in top.groupby("stock")["date"]}
    a, b, u = T.minutes(e["date"]) + minute, T.minutes(e["first_touch"]), T.minutes(e["first_10"]); start = np.where(u == T.NEVER, b, u)
    named = np.array([bool(((g[k] >= x) & (g[k] < z) & (g[k] <= y)).any()) if k in g else False for k, x, y, z in zip(e["stock"], a, b, start)]); out["named_before_10_by_V4_first_20"] = int(named.sum()); out["of_them_never_10_above"] = [out["of_them_never_10_above"], int((named & n).sum())]
    return out


def counts(rows, scores, result):
    cal = T.calendar(); T.check_calendar(rows, cal); rows = {k: d.assign(sess=cal.get_indexer(pd.DatetimeIndex(d["date"]))) for k, d in rows.items()}
    out = {"round_2_again": T.reproduce(rows, scores, result), **{k: line_of(rows[k], scores[k], k) for k in ("day", "night")}}; x = out["day"]["share"]
    out["answer"] = "closed" if x < 0.01 else "leave out of training" if x <= 0.03 else "look at the bars first"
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
    json.dump(counts(*T.load(fetch)), open("/tmp/low_base.json", "w"), indent=1, allow_nan=False)
    api.upload_file(path_or_fileobj="/tmp/low_base.json", path_in_repo=OUT, repo_id=REPO, repo_type="dataset"); print("STORED")
