"""CHECK.md: price scale, clock and share count behind the reverse-split count. Public print: one word."""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import after_split as S


def interval(x, draws=2000):
    by = x.groupby("stock")[["touch30", "like30"]].sum().to_numpy(); r = np.random.default_rng(20261228); z = []
    for _ in range(draws if len(by) else 0):
        q = by[r.integers(0, len(by), len(by))].sum(0); z.append(q[0] / q[1] if q[1] > 0 else np.nan)
    return [float(v) for v in np.nanpercentile(z, [5, 95])] if len(z) and np.isfinite(z).any() else None


def check(rows, splits, draws=2000):
    cal = pd.DatetimeIndex(np.sort(rows["date"].unique())); a = S.mark(rows, splits, cal).sort_values(["stock", "date"]); out = {}
    first = a[(a["k"] == 1) & (a["date"] >= S.FIRST) & (a["date"] <= S.LAST)]; per = first.groupby("date").size()
    out["old_splits"] = {"rows_begin": str(cal[0].date()), "most_session_1_rows_on_a_day": int(per.max()) if len(per) else 0}
    a["ratio"] = a["mcap"] / a["close"] / a["shares"]; a["t"] = cal.searchsorted(pd.DatetimeIndex(a["date"]))
    g = a.groupby("stock"); nxt = pd.DataFrame({c: g[c].shift(-1) for c in ("k", "t", "shares", "mcap")})
    p = (a["k"] == 1) & (nxt["k"] == 2) & (nxt["t"] == a["t"] + 1) & (a["date"] >= S.FIRST) & (a["date"] <= S.LAST) & ~a["doubtful"]; q = (nxt["shares"] / a["shares"])[p].dropna()
    out["share_count"] = {"pairs": int(len(q)), "outside_half_to_double": float(((q < 0.5) | (q > 2)).mean()) if len(q) else None, "above_double": int((q > 2).sum()), "below_half": int((q < 0.5).sum()),
                          "from_under_60M_to_more": int(((a["mcap"] < S.CAP) & (nxt["mcap"] >= S.CAP))[p].sum())}
    last = a["t"].where(a["vol20"].notna()).groupby(a["stock"]).ffill(); a["vol20"] = a.groupby("stock")["vol20"].ffill().where(a["t"] - last <= 5)          # as in the count
    a = a[(a["date"] >= S.FIRST) & (a["date"] <= S.LAST) & (a["mcap"] < S.CAP) & ~a["doubtful"] & (a["crosses_a_split"] != 1) & ~(a["sessions_not_covered"] > 0) & a["touch30"].notna()].copy()
    a["v"] = np.ceil(a.groupby("date")["vol20"].rank(pct=True) * 3).fillna(0).astype(int); a["cap"] = np.select([a["mcap"] < 5e6, a["mcap"] < 2e7], ["a", "b"], "c")
    like = a[~a["k"].between(1, S.SPAN)].groupby(["date", "cap", "v"])["touch30"].mean().rename("like30").reset_index()
    m = a[a["k"] == 1].merge(like, on=["date", "cap", "v"], how="left"); m = m[m["like30"].notna()]; m["scale"] = (m["touch30"] == 1) & (m["ratio"] >= 5) & (m["best_move"] >= 0.7 * m["ratio"] - 1)
    big = m[(m["touch30"] == 1) & (m["ratio"] >= 5)]; out["price_scale"] = {"rows": int(len(m)), "touches": int((m["touch30"] == 1).sum()), "touches_ratio_5": int(len(big)), "like_a_scale_fault": float(big["scale"].mean()) if len(big) else None,
                                                                            "highest_gain_quartiles": [float(x) for x in big["best_move"].quantile([.25, .5, .75])] if len(big) else None, "ratio_quartiles": [float(x) for x in big["ratio"].quantile([.25, .5, .75])] if len(big) else None}
    x = m[~m["scale"]]; out["all"] = {**S.rate(m, "like30"), "interval_90": interval(m, draws)}; out["without"] = {**S.rate(x, "like30"), "interval_90": interval(x, draws)}
    h = m[m["touch30"] == 1]; f = pd.to_datetime(h["first_10"]); day = pd.to_datetime(h["date"]); o = f - day; T = pd.Timedelta
    out["first_10_of_touches"] = {"before_9_25": int((o < T("9h25min")).sum()), "9_25_to_9_35": int(((o >= T("9h25min")) & (o < T("9h35min"))).sum()), "later_that_day": int(((o >= T("9h35min")) & (o < T("1D"))).sum()), "later_days": int((o >= T("1D")).sum()), "none": int(f.isna().sum())}
    return out


if __name__ == "__main__":
    from huggingface_hub import HfApi, hf_hub_download
    REPO, F, t = "Kemo2026/microcap-research-archive", "after_split_v1/check.json", os.environ["HF_TOKEN"]; api = HfApi(token=t)
    if api.file_exists(REPO, F, repo_type="dataset"):
        sys.exit("done before")
    S.table = check
    S.main(lambda p: hf_hub_download(REPO, p, repo_type="dataset", token=t), "/tmp/check.json")
    api.upload_file(path_or_fileobj="/tmp/check.json", path_in_repo=F, repo_id=REPO, repo_type="dataset"); print("STORED")
