"""The sample: stock-evenings of the stored rows, drawn by kind. Research only."""
import numpy as np, pandas as pd
from load import read, S1, REC

KINDS = {"plain": 130, "rs1": 60, "rs20": 60, "forward": 40, "new": 60, "renamed": 60, "notrade": 60, "stale": 40, "last": 60, "hot": 60, "abroad": 40}


def spine(box):
    s = read(box, "feature_gate_v1/spine.parquet", cols=["stock", "date", "close", "mcap", "unit", "sess", "sid", "runner_c20", "trd20", "hist_n"]); s["row"] = np.arange(len(s)); return s


def draw(box, s, say, seed=1229):
    r = np.random.default_rng(seed); s = s[(s["date"] <= pd.Timestamp("2025-05-30")) & (s["mcap"] < 3e8)].copy()
    X = read(box, S1 + "splits.parquet", when="eff", start="2023-06-01"); own = s[["stock", "sid"]].drop_duplicates()
    X = X.merge(own, on="sid"); X = X[(X["split_ratio"] > 0) & (abs(np.log(X["split_ratio"])) > np.log(1.05))]
    cal = np.sort(s["date"].unique()); i = pd.Series(np.arange(len(cal)), index=cal); s["i"] = s["date"].map(i)
    def after(e, lo, hi):
        e = e.assign(i0=np.searchsorted(cal, e["eff"].to_numpy())); m = s[["row", "stock", "i"]].merge(e[["stock", "i0"]].drop_duplicates(), on="stock"); d = m["i"] - m["i0"]; return set(m.loc[(d >= lo) & (d <= hi), "row"])
    rev, fwd = X[X["split_ratio"] < 1], X[X["split_ratio"] > 1]
    sec = read(box, S1 + "securities.parquet"); s = s.merge(sec[["stock_id", "first_date", "last_date"]].rename(columns={"stock_id": "stock"}), on="stock", how="left")
    g = s.sort_values(["stock", "date"]); sy = read(box, S1 + "universe_daily.parquet", cols=["stock_id", "symbol", "date", "is_dup"], stock=s["stock"].unique(), when="date", start="2023-12-15"); sy = sy[~sy["is_dup"].astype(bool)].sort_values(["stock_id", "date"]); ch = sy[(sy["stock_id"] == sy["stock_id"].shift()) & (sy["symbol"] != sy["symbol"].shift())][["stock_id", "date"]].rename(columns={"date": "eff", "stock_id": "stock"})
    F = read(box, REC + "filings.parquet", cols=["stock_id", "form", "available_at"], when="available_at", start="2022-06-01", stock=s["stock"].unique()); newest = F.sort_values("available_at"); q = pd.merge_asof(s[["row", "stock", "date"]].sort_values("date"), newest[["stock_id", "available_at"]].rename(columns={"stock_id": "stock"}), left_on="date", right_on="available_at", by="stock")
    abroad = set(F.loc[F["form"].isin(["20-F", "6-K"]), "stock_id"])
    age = (s["date"] - s["first_date"]).dt.days; left = (s["last_date"] - s["date"]).dt.days
    pools = {"plain": set(s.loc[s["mcap"] < 6e7, "row"]), "rs1": after(rev, 0, 1), "rs20": after(rev, 2, 30), "forward": after(fwd, 0, 60), "new": set(s.loc[age.between(0, 90), "row"]), "renamed": after(ch, 0, 30), "notrade": set(s.loc[s["trd20"] <= 18, "row"]),
             "stale": set(q.loc[(q["date"] - q["available_at"]).dt.days > 60, "row"]), "last": set(s.loc[left.between(0, 21) & (s["last_date"] < pd.Timestamp("2025-06-20")), "row"]), "hot": set(s.loc[(s["runner_c20"] >= 1) & (s["mcap"] < 6e7), "row"]), "abroad": set(s.loc[s["stock"].isin(abroad), "row"])}
    out = []
    for k, n in KINDS.items():
        p = np.array(sorted(pools[k])); say("pool " + k, len(p)); out += [(int(x), k) for x in r.choice(p, min(n, len(p)), replace=False)]
    d = pd.DataFrame(out, columns=["row", "kind"]).drop_duplicates("row"); return d.merge(s.drop(columns=["i"]), on="row")
