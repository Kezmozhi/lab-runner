"""How good are the places 1 to 20, 21 to 50 and 51 to 100 of round 2's list of fresh names? Read once from the round's own stored rows (1 July 2024 to 30 June 2025, workshop months).
Rule, written before the read (project document audit_research_map_2026-12-27, 16:05 Qatar): a group stays only if at least twice as many of its names touch +30% within 5 sessions as of all fresh ranked rows.
The list as in the round: place = rank within the day and the own model over its size; one list of both, fresh rows only, all sizes. Public print: one word."""
import json, os, sys
import numpy as np, pandas as pd

TIERS = [("1-20", 0, 20), ("21-50", 20, 50), ("51-100", 50, 100)]


def table(s, m, minute):
    s = s[s.date >= "2024-07-01"].copy(); s["at"] = pd.DatetimeIndex(s.date) + pd.Timedelta(minutes=minute)
    s = s.merge(m, on=["stock", "date"], how="left", validate="one_to_one"); s = s[s.touch30.notna()]
    s["quiet"] = (s.touch30 == 1) & ~(pd.DatetimeIndex(s.first_10) <= s["at"]); s["q"] = pd.DatetimeIndex(s.date).to_period("Q").astype(str)
    out = {}
    for v in ("V1", "V4"):
        d = s[s[v].notna()].copy(); d["place"] = d.groupby(["date", "own"])[v].rank() / d.groupby(["date", "own"])[v].transform("size")
        d = d[d.fresh.astype(bool)].sort_values(["date", "place", "stock"], ascending=[True, False, True], kind="stable"); d["n"] = d.groupby("date").cumcount()
        f = lambda x: {"names": int(len(x)), "touch30": float(x.touch30.mean()), "named_before_10": float(x.quiet.mean()), "any30": float(x.any30.mean()), "under_60M": float((x.mcap < 60e6).mean())} if len(x) else {"names": 0}
        o = {"days": int(d.date.nunique()), "all_fresh": f(d), "tiers": {}, "quarters": {}, "under_60M": {"all_fresh": f(d[d.mcap < 60e6])}}
        for name, a, b in TIERS:
            x = d[(d.n >= a) & (d.n < b)]; o["tiers"][name] = f(x); o["under_60M"][name] = f(x[x.mcap < 60e6])
            o["tiers"][name]["times_all_fresh"] = o["tiers"][name]["touch30"] / o["all_fresh"]["touch30"]; o["tiers"][name]["stays"] = bool(o["tiers"][name]["times_all_fresh"] >= 2)
            o["quarters"][name] = {q: float(g.touch30.mean() / d[d.q == q].touch30.mean()) for q, g in x.groupby("q")}
        out[v] = o
    return out


def main(get, out):
    r = {}
    for kind, minute in (("day", 9 * 60 + 25), ("night", 20 * 60 + 40)):
        s = pd.read_parquet(get("a111_rounds_v2/round_2/parts/%s_scores.parquet" % kind), columns=["stock", "date", "own", "fresh", "touch30", "any30", "first_10", "V1", "V4"])
        m = pd.read_parquet(get("a111_rounds_v2/round_2/parts/%s_all_rows.parquet" % kind), columns=["stock", "date", "mcap"])
        r[kind] = table(s, m, minute)
    json.dump(r, open(out, "w"), indent=1)


if __name__ == "__main__":
    from huggingface_hub import HfApi, hf_hub_download
    REPO, F, t = "Kemo2026/microcap-research-archive", "list_tiers_v1/result.json", os.environ["HF_TOKEN"]
    api = HfApi(token=t)
    if api.file_exists(REPO, F, repo_type="dataset"):
        sys.exit("done before")
    main(lambda p: hf_hub_download(REPO, p, repo_type="dataset", token=t), "/tmp/result.json")
    api.upload_file(path_or_fileobj="/tmp/result.json", path_in_repo=F, repo_id=REPO, repo_type="dataset"); print("STORED")
