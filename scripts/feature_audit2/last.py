"""Step 7: the pump trait of two years, release days, ages, spikes that were followed by a sale, and what a missing part does in the counts."""
import numpy as np, pandas as pd, pyarrow.parquet as pq
import bars as B, card1, sample
from diag2 import guard
from diag1 import table, D
from load import read, S1, S2, REC
nan = np.nan


def main(box, say):
    J = {}; n = lambda what, *v: say(what, [int(x) for x in v]); s = sample.spine(box); rows = sample.draw(box, s, lambda *a: None); ids = sorted(set(rows["stock"])); c, w = card1.stored(box, rows["row"].tolist()); cal = card1.calendar(box)
    U = read(box, S1 + "universe_daily.parquet", ["stock_id", "sid", "date", "is_dup"], stock=ids, when="date"); U = U[~U["is_dup"].astype(bool)]; P = read(box, S1 + "prices_daily.parquet", ["sid", "date", "o", "h", "l", "c", "v", "n", "dv", "raw_c"], stock=sorted(set(U["sid"])), key="sid", when="date", start="2021-06-01"); X = read(box, S1 + "splits.parquet", stock=sorted(set(U["sid"])), key="sid", when="eff").merge(U[["stock_id", "sid"]].drop_duplicates(), on="sid"); R = read(box, REC + "releases.parquet", ["stock_id", "form", "available_at"], stock=ids, when="available_at", start="2023-11-01"); R = R[R["form"].isin(["8-K", "8-K/A", "6-K", "6-K/A"])]; E = read(box, S2 + "events.parquet", ["stock_id", "type", "available_at"], stock=ids, when="available_at", start="2021-06-01"); sec = read(box, S1 + "securities.parquet", ["stock_id", "first_date"], stock=ids).set_index("stock_id")["first_date"]
    g = {k: dict(tuple(v.groupby("sid" if k == "P" else "stock_id"))) for k, v in dict(U=U, P=P, X=X, R=R, E=E).items()}; none = X.iloc[:0]; t = {k: [0] * 5 for k in ("t10_prior_pump_or_rs", "t6_releases_3days20", "pt_ipo_age", "pt_raise_into_spike")}; off = []; ex = []
    for r in rows.itertuples():
        u = g["U"].get(r.stock)
        if u is None:
            continue
        x = g["X"].get(r.stock, none); q = B.chain(u, pd.concat([g["P"][k] for k in sorted(set(u["sid"])) if k in g["P"]]), x, r.date); tr = q["tr"] & (q["d"] >= np.datetime64("2022-06-01")); h, l, cl, v, d, usd = (q[k][tr] for k in ("h", "l", "c", "v", "d", "usd")); N = len(cl); night = np.datetime64(r.date); sess = cal[cal <= night]; o = {}; two = sess[-504] if len(sess) >= 504 else sess[0]; hit = False
        for i in range(20, N):
            if h[i] >= 2 * cl[i - 20] and h[i] >= h[max(0, i - 9):i + 1].max() and v[i] >= 5 * v[max(0, i - 20):i].mean():
                z = [j for j in range(i + 1, min(N, i + 21)) if l[j] <= .5 * h[i]]
                if z and d[z[0]] >= two:
                    hit = True; break
        rs = x.loc[x["split_ratio"] < 1 / 1.2, "eff"].to_numpy("datetime64[ns]"); o["t10_prior_pump_or_rs"] = float(hit or bool(((rs > night - np.timedelta64(365, "D")) & (rs <= night)).any())); k = g["R"].get(r.stock); cut = r.date + pd.Timedelta(minutes=1240); o["t6_releases_3days20"] = float(k is not None and k.loc[(k["available_at"] <= cut) & (k["available_at"] > pd.Timestamp(sess[-21]) + pd.Timedelta(minutes=1240)), "available_at"].dt.normalize().nunique() >= 3)
        fd = sec.get(r.stock); o["pt_ipo_age"] = 500. if fd < pd.Timestamp("2017-01-01") else float(min(((cal > np.datetime64(fd)) & (cal <= night)).sum(), 500)); up = h[1:] / cl[:-1] - 1; run = [i + 1 for i in np.flatnonzero((up >= .3 - 1e-6) & (usd[1:] >= 5e4)) if (sess > d[i + 1]).sum() >= 5]; e = g["E"].get(r.stock); so = []
        for i in run[-3:]:
            a = d[i]; b = cal[np.searchsorted(cal, a) + 5] + np.timedelta64(1240, "m"); so.append(e is not None and bool((e["type"].isin(["offering_announced", "offering_priced", "registered_direct", "private_placement", "convertible", "warrant_inducement"]) & (e["available_at"] > pd.Timestamp(a)) & (e["available_at"] <= pd.Timestamp(b))).any()))
        o["pt_raise_into_spike"] = float(np.mean(so)) if so else nan
        for k, m in o.items():
            T = c if k in c.columns else w
            if r.row not in T.index:
                continue
            f = float(T.loc[r.row, k]); q_ = t[k]; q_[0] += 1; a, b = np.isnan(f), np.isnan(m); j = 1 if (a and b) or card1.near(f, m, 1e-3) else 2 if a else 3 if b else 4; q_[j] += 1
            if k == "pt_ipo_age" and j == 4:
                off.append(abs(f - m))
            if j == 4 and len(ex) < 60 and k != "pt_ipo_age":
                ex.append([k, r.stock, str(r.date.date()), r.kind, f, m])
    for k, v in t.items():
        n("last " + k, *v)
    n("ipo age differences and those over five sessions", len(off), sum(x > 5 for x in off)); J["ex"] = ex
    a = table(box, ["t3_float_under_20m", "fa_mates", "t9_revenue_under_1m"], ["c_squeeze_setup", "c_tiny_sparks_nosale", "c_deadline_sub1", "deadline_days", "deficiency_open", "pt_ipo_small", "pt_checklist_count", "rs_days_to", "ftd_shares", "ftd_change", "h83_h13", "filer_agent_ring", "rel_theme_ran", "ev_fda_date", "ann_report_days", "ev_conference", "c_split_tomorrow", "ev_halt_pending", "md_half_tomorrow", "ten_cent_left", "no_grace"])
    n("combination zero while the float is unknown squeeze and tiny", ((a["c_squeeze_setup"] == 0) & a["t3_float_under_20m"].isna()).sum(), ((a["c_tiny_sparks_nosale"] == 0) & a["t3_float_under_20m"].isna()).sum()); n("deadline mark zero while a notice is open without a day", ((a["c_deadline_sub1"] == 0) & (a["deficiency_open"] == 1) & a["deadline_days"].isna()).sum())
    for k in ("ev_fda_date", "ann_report_days", "ev_conference", "rs_days_to", "c_split_tomorrow", "ev_halt_pending", "md_half_tomorrow", "ten_cent_left", "c_squeeze_setup"):
        v = a[k]; m = v.notna() if k in ("ev_fda_date", "ann_report_days", "rs_days_to", "ten_cent_left") else v == 1; n("rare " + k + " evenings stocks", m.sum(), a.loc[m, "stock"].nunique())
    n("no grace one", (a["no_grace"] == 1).sum(), a["no_grace"].notna().sum()); box.put("last.json", J)
