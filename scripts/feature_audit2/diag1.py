"""Step 3: questions on whole tables, one count each: what fires a flag, what a number is made of. Inputs only, to 30 May 2025."""
import re
import numpy as np, pandas as pd, pyarrow.parquet as pq
from load import read, S1, S2, REC
from card1 import CARD, calendar

D = lambda k: pd.Timedelta(days=k)


def table(box, card=(), new=()):
    s = read(box, "feature_gate_v1/spine.parquet", cols=["stock", "date", "close", "mcap", "sid"]); s["row"] = np.arange(len(s)); c = pd.concat([pq.read_table(box.get("feature_gate_v1/card/%s.parquet" % q), columns=["row"] + list(card)).to_pandas() for q in CARD]); s = s.merge(c, on="row", how="left")
    if new:
        s = s.merge(pq.read_table(box.get("feature_wave1_v1/wave1.parquet"), columns=["row"] + list(new)).to_pandas(), on="row", how="left", suffixes=("", "_new"))
    s = s[s["date"] <= pd.Timestamp("2025-05-30")].reset_index(drop=True); s["u"] = s["mcap"] < 6e7; return s


def main(box, say):
    J = {}; a = table(box, ["g80_g7", "g80_g4", "g80_g3", "off90", "off365", "deficiency_open", "distress365", "s84_e2", "lock_days_to_end", "lock_stated", "lock_near", "lock_ended30", "t3_float_under_20m", "si_float", "turn5_float", "t9_revenue_under_1m", "acc_age", "cash_quarters", "fa_self", "fa_mates", "supply_open", "rs3y", "late365"], ["ev_halt_pending", "news_halts20", "thr_on_list", "thr_run", "buyin_clock", "deficiency_open", "pt_rs120", "rs20", "up_halts20", "up_halts5", "halt_up_first_age"])
    ids = sorted(set(a["stock"])); n = lambda what, *v: say(what, [int(x) for x in v]); cal = calendar(box); nxt = {x: y for x, y in zip(cal[:-1], cal[1:])}; a["next"] = a["date"].map(nxt)
    X = read(box, S1 + "splits.parquet", when="eff", start="2021-01-01"); X = X.merge(a[["stock", "sid"]].drop_duplicates(), on="sid"); X["rev"] = X["split_ratio"] < 1 / 1.2; key = set(zip(X["stock"], X["eff"])); rkey = set(zip(X.loc[X["rev"], "stock"], X.loc[X["rev"], "eff"]))
    eve = np.array([(x, y) in key for x, y in zip(a["stock"], a["next"])]); a["eve"] = eve; n("evenings before a split", eve.sum())
    for f in ("ev_halt_pending", "g80_g7", "g80_g4"):
        m = a[f] == 1; n("flag on and split next session " + f, m.sum(), (m & eve).sum(), (eve & (a[f] == 0)).sum())
    # halts: codes, and the share that belongs to splits
    H = read(box, REC + "halts.parquet", cols=["stock_id", "available_at", "halt_date", "halt_time", "reason_code", "resume_time"], stock=ids, when="available_at", start="2023-11-01"); H["d"] = pd.to_datetime(H["halt_date"], errors="coerce"); code = H["reason_code"].isin(["T1", "T2", "T3", "T12", "H10", "H11", "D"]); h = H[code].copy(); h["sp"] = [any((s, d + D(k)) in key for k in range(0, 5)) for s, d in zip(h["stock_id"], h["d"])]
    for c, g in h.groupby("reason_code"):
        n("halt code " + ("" if re.match(r"[a-z]", c) else "x") + re.sub(r"\W", "", c) + " all and within four days before a split", len(g), g["sp"].sum(), g["stock_id"].nunique())
    m = a["news_halts20"] > 0; r20 = a["rs20"] == 1; n("news halts in 20 sessions and a reverse split in 20", m.sum(), (m & r20).sum())
    # what a deficiency notice is
    E = read(box, S2 + "events.parquet", cols=["stock_id", "type", "family", "reliability", "available_at", "sentence", "accessions", "event_id", "sources", "route", "amount", "ts_quality"], stock=ids, when="available_at", start="2022-06-01"); F = read(box, REC + "filings.parquet", cols=["stock_id", "form", "available_at", "items", "accession"], stock=ids, when="available_at", start="2020-12-01"); it = dict(zip(F["accession"].astype(str).str.replace("-", ""), F["items"].astype(str)))
    dn = E[(E["type"] == "deficiency_notice") & (E["available_at"] >= pd.Timestamp("2023-01-01"))].copy(); dn["items"] = [" ".join(it.get(x, "") for x in re.findall(r"\d{18}", str(s).replace("-", ""))) for s in dn["accessions"]]; has = lambda k: dn["items"].str.contains(k, regex=False)
    merger = has("2.01") | has("5.01"); word = dn["sentence"].astype(str).str.lower(); buy = word.str.contains(r"merger|effective time|withdraw|voluntar|transfer"); bid = word.str.contains(r"minimum bid|\$1\.00|bid price"); late = word.str.contains(r"10-q|10-k|periodic|timely"); eq = word.str.contains(r"stockholders.? equity|shareholders.? equity|market value|publicly held")
    n("deficiency notices all high merger items merger words bid late equity none of these", len(dn), (dn["reliability"] == "High").sum(), merger.sum(), buy.sum(), bid.sum(), late.sum(), eq.sum(), (~(merger | buy | bid | late | eq)).sum()); n("deficiency notices with item three and one", has("3.01").sum()); J["deficiency"] = dn.sample(40, random_state=1)[["stock_id", "sentence", "items", "reliability", "route", "sources"]].astype(str).values.tolist()
    rg = E[E["type"] == "regained_compliance"]; n("regained compliance events", len(rg)); L = read(box, S2 + "listing_fields.parquet", stock=ids, when="public_time"); n("listing fields rows with a deadline bid rows bid with a deadline", len(L), L["deadline"].notna().sum(), (L["rule"] == "bid price").sum(), ((L["rule"] == "bid price") & L["deadline"].notna()).sum())
    # how long a notice stays open without a cure
    mg = set(dn.loc[merger, "stock_id"]); m = a["deficiency_open"] == 1; n("evenings with a deficiency open and of stocks whose notice was a merger paper", m.sum(), (m & a["stock"].isin(mg)).sum()); m2 = a["deficiency_open_new"] == 1; n("the same in the new build and both", m2.sum(), (m & m2).sum())
    # share sales: papers against deals
    SALE = ["offering_priced", "offering_closed", "registered_direct", "private_placement", "convertible", "warrant_inducement"]; s = E[E["type"].isin(SALE) & E["reliability"].isin(["High", "Medium"])].sort_values(["stock_id", "available_at"]); s["new"] = (s["stock_id"] != s["stock_id"].shift()) | (s["available_at"] - s["available_at"].shift() > D(7)); n("share sale events deals of a week amounts known", len(s), s["new"].sum(), s["amount"].notna().sum())
    s["items"] = [" ".join(it.get(x, "") for x in re.findall(r"\d{18}", str(q).replace("-", ""))) for q in s["accessions"]]; J["sales"] = s.groupby("type").apply(lambda g: g.sample(min(6, len(g)), random_state=2)[["type", "stock_id", "sentence", "items", "amount"]].astype(str).values.tolist(), include_groups=False).to_dict() if False else s.sample(40, random_state=2)[["type", "stock_id", "sentence", "items", "amount"]].astype(str).values.tolist()
    g = F[F["form"].isin(["424B5", "424B4", "424B1"])]; n("prospectus papers of a sale and their stocks", len(g), g["stock_id"].nunique()); g = g[["stock_id", "available_at"]].sort_values("available_at"); z = pd.merge_asof(a.assign(cut=a["date"] + pd.Timedelta(minutes=1240)).sort_values("cut"), g.rename(columns={"available_at": "p"}), left_on="cut", right_on="p", left_by="stock", right_by="stock_id"); fresh = (z["cut"] - z["p"]) <= D(90); k = z["off90"].notna()
    n("evenings with a sale prospectus in 90 days and no share sale counted", (fresh & k).sum(), (fresh & k & (z["off90"] == 0)).sum()); n("evenings with a share sale counted and no sale prospectus in 90 days", (k & (z["off90"] > 0)).sum(), (k & (z["off90"] > 0) & ~fresh).sum())
    # going concern
    for t in ("going_concern", "default", "forbearance", "bankruptcy", "auditor_change", "restatement"):
        n("distress events " + t, (E["type"] == t).sum(), E.loc[E["type"] == t, "stock_id"].nunique())
    n("evenings under 60M and distress on", a["u"].sum(), (a["u"] & (a["distress365"] == 1)).sum())
    # lock-ups
    ip = read(box, REC + "ipo.parquet", cols=["evidence_id", "stock_id", "public_time", "available_at"], stock=ids, when="available_at").merge(read(box, REC + "ipo_text.parquet", ["evidence_id", "cover", "lockup"]), on="evidence_id"); w = ip["cover"].astype(str).str.contains("initial public offering", case=False); sec = read(box, S1 + "securities.parquet", ["stock_id", "first_date"], stock=ids); ip = ip.merge(sec, on="stock_id", how="left"); gap = (ip["public_time"].dt.normalize() - ip["first_date"]).dt.days
    n("prospectuses and with the words and within ten days of the first listed day and later than thirty days and more than ten before", len(ip), w.sum(), (w & gap.between(-10, 10)).sum(), (w & (gap > 30)).sum(), (w & (gap < -10)).sum()); late = set(ip.loc[w & (gap > 30), "stock_id"]); early = set(ip.loc[w & gap.between(-10, 10), "stock_id"]); m = a["lock_days_to_end"].notna(); n("evenings with a lock end and of stocks with a later prospectus", m.sum(), (m & a["stock"].isin(late)).sum(), a["lock_near"].notna().sum(), (a["lock_near"] == 1).sum(), (a["lock_ended30"] == 1).sum())
    fresh_ = a.merge(sec, left_on="stock", right_on="stock_id", how="left"); young = (fresh_["date"] - fresh_["first_date"]).dt.days.between(0, 180); n("evenings of stocks listed under 180 days and with any lock value", young.sum(), (young & fresh_["lock_near"].notna()).sum()); say("prospectuses of 2023 on whose stock was not new", int((w & (gap > 30)).sum())); J["lock"] = [[str(x) for x in r] for r in ip[w].assign(gap=gap).sample(25, random_state=3)[["stock_id", "public_time", "gap", "lockup"]].assign(lockup=lambda d: d["lockup"].astype(str).str[:500]).values]
    # float: how often it is only a floor
    fl = read(box, "v11c/stage5/scores_daily.parquet", cols=["stock_id", "date", "float", "float_basis", "shares", "insider_pct", "holders_pct", "ttm_revenue", "cik"], when="date", start="2024-01-02", end="2025-05-30"); b = a.merge(fl, left_on=["stock", "date"], right_on=["stock_id", "date"], how="left"); e = b["float_basis"] == "estimated"; at = e & (abs(b["float"] / b["shares"] - .1) < 1e-6); full = e & (b["float"] >= .999 * b["shares"]); n("evenings with an estimated float and at the floor of a tenth and equal to all shares", e.sum(), at.sum(), full.sum()); n("the same under 60M", (e & b["u"]).sum(), (at & b["u"]).sum(), (full & b["u"]).sum()); n("cover page and none and doubtful", (b["float_basis"] == "cover-page estimate").sum(), b["float_basis"].astype(str).str.startswith("shares").sum(), b["float_basis"].astype(str).str.startswith("unknown").sum())
    v = b["t3_float_under_20m"]; n("float trait known and one", v.notna().sum(), (v == 1).sum(), (v.notna() & ~(e | (b["float_basis"] == "cover-page estimate"))).sum())
    # currency of the revenue
    ff = read(box, S1 + "fin_facts.parquet", cols=["cik", "unit", "field", "usable_from"], when="usable_from", start="2023-01-01"); ff = ff[ff["field"].isin(["revenue", "cash"])]; for_ = ff[ff["unit"] != "USD"]; u = set(for_["cik"]) - set(ff.loc[ff["unit"] == "USD", "cik"]); mixed = set(for_["cik"]) & set(ff.loc[ff["unit"] == "USD", "cik"]); t = b["t9_revenue_under_1m"]; n("revenue trait known and one and in a foreign currency only and in two currencies", t.notna().sum(), (t == 1).sum(), (t.notna() & b["cik"].isin(u)).sum(), (t.notna() & b["cik"].isin(mixed)).sum()); neg = b["ttm_revenue"] <= 0; n("revenue zero or below among ones", (neg & (t == 1)).sum())
    # threshold list
    W = read(box, REC + "threshold.parquet", cols=["stock_id", "event_time", "available_at", "list"], when="available_at", start="2023-09-01"); days = np.sort(W["event_time"].dt.normalize().unique()); W = W[W["stock_id"].isin(ids)]; on = set(zip(W["stock_id"], W["event_time"].dt.normalize())); pos = np.searchsorted(cal, a["date"].to_numpy("datetime64[ns]")); y = pd.DatetimeIndex(cal[pos - 1]); mine = np.array([(p, q) in on for p, q in zip(a["stock"], y)]); f = a["thr_on_list"] == 1; n("threshold flag stored mine both", f.sum(), mine.sum(), (f & mine).sum()); run = np.zeros(len(a)); todo = np.flatnonzero(mine)
    for i in todo:
        k = 0; j = pos[i] - 1; st = a["stock"].iat[i]
        while (st, pd.Timestamp(cal[j])) in on:
            k += 1; j -= 1
        run[i] = k
    n("run length same where on", (run[mine & f.to_numpy()] == a.loc[mine & f.to_numpy(), "thr_run"]).sum(), (mine & f.to_numpy()).sum()); c = a["buyin_clock"].notna(); q = pd.Series(run)[c.to_numpy()].to_numpy(); r_ = a.loc[c, "buyin_clock"].to_numpy(); n("buy in clock known and equal to eight less the run and equal to thirteen less the run", c.sum(), (r_ == np.maximum(8 - q, 0)).sum(), (r_ == np.maximum(13 - q, 0)).sum()); say("longest run", int(run.max()))
    J["buyin"] = pd.DataFrame({"run": q, "clock": r_}).value_counts().reset_index().head(30).values.tolist()
    # agents
    own = F[~F["form"].str.match(r"^(3|4|5|144|EFFECT|UPLOAD|CORRESP|SC 13|SCHEDULE 13|25|CERT)")]; n("evenings the company files for itself", (a["fa_self"] == 1).sum(), a["fa_self"].notna().sum()); n("evenings with more than two hundred mates", (a["fa_mates"] > 200).sum(), (a["fa_mates"] > 50).sum())
    n("rs count over one split", (a["rs3y"] > 0).sum()); box.put("diag1.json", J)
