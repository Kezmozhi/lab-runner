"""Rebuild, as far as free sources allow, three daily snapshots the lab recorded as lost (one-off, 14 Dec 2026). Research only, not trading
advice. Every file goes to a SEPARATE archive folder with a `source` column; the original snapshot folders are never written.

  options  full_real/alpaca/option_contracts_rebuilt/<D>.parquet   source = rebuilt_contracts_list_plus_daily_bars
           Alpaca's /v2/options/contracts has no as-of date and open interest exists only as of the last session. The contract LIST of a
           past day D is rebuilt as: every contract of the full snapshots of 9-11 Dec (still listed) plus every contract that expired
           between the first rebuilt day and today (status=inactive, expiration_date_gte/lte), kept when expiration_date >= D.
           close_price / close_price_date = the last daily option bar (indicative feed) on or before D. open_interest = null (lost for good).
           listed_evidence: original_snapshot (in that day's thin original file), bar_by_day (a bar on or before D, so it was listed),
           unconfirmed (no bar by D: listed by D or only later; weekly expiries are listed a few weeks ahead).
  assets   full_real/alpaca/assets_rebuilt/<D>.parquet               source = rebuilt_bracket_plus_daily_bars
           /v2/assets has no as-of date. Each asset (by id) is taken from the original snapshots just before (P) and after (N) D: a field
           equal in P and N is kept; a field that differs is set to null and named in uncertain_fields, except status, which a daily SIP
           bar on D settles to active. Assets only in N (listed between) or only in P (dropped between) are kept with bracket = n_only / p_only.
  borrow   full_real/borrow_rebuilt/<D>.parquet                      source = rebuilt_iborrowdesk_daily
           Interactive Brokers' usa.txt is a live snapshot with no history. iBorrowDesk (free) keeps a daily open/high/low/last of the same
           feed per ticker; for the lab's stocks (the five-minute layer of Nov and Dec 2026) each session's open_* (the pre-open slot)
           and fee/rebate/available (the day's last value, the late slot) are written. Checked: KELYA 17 Nov matches the lab's own file.
usage: python3 -I rebuild_snapshots.py <lab code dir> <out dir> [--parts options,assets,borrow] [--dry]
"""
import os, sys, io, json, time, numbers, argparse, datetime as dt, zoneinfo

import numpy as np
import pandas as pd

NY = zoneinfo.ZoneInfo("America/New_York")
OC_DAYS = ["2026-11-20", "2026-11-23", "2026-11-24", "2026-11-25", "2026-11-27", "2026-11-30", "2026-12-01", "2026-12-02", "2026-12-03",
           "2026-12-04", "2026-12-07", "2026-12-08"]
FULL_SNAPS = ["2026-12-09", "2026-12-10", "2026-12-11"]
AS_DAYS = ["2026-11-19", "2026-11-20", "2026-11-30", "2026-12-08"]
BR_FROM, BR_TO = "2026-11-17", "2026-12-11"
OUT_OC = "full_real/alpaca/option_contracts_rebuilt"
OUT_AS = "full_real/alpaca/assets_rebuilt"
OUT_BR = "full_real/borrow_rebuilt"
PER_COMMIT = 12
WATCH = ["status", "tradable", "shortable", "easy_to_borrow", "borrow_status", "marginable", "fractionable", "exchange", "class", "name",
         "attributes", "maintenance_margin_requirement", "margin_requirement_long", "margin_requirement_short"]

README_OC = """# Option contracts, rebuilt days (research only, not trading advice)
Written once by lab-runner scripts/rebuild_snapshots.py (14 Dec 2026). NOT an original snapshot: the originals are in ../options_contracts/.
Days: {days}. Method (source = rebuilt_contracts_list_plus_daily_bars): the contracts of the full snapshots of 9-11 Dec plus every contract
that expired from 20 Nov to the run day (status=inactive), kept when expiration_date >= the day; close_price is the last daily option bar
(indicative feed) on or before the day. Limits: open_interest is null (Alpaca serves only the current open interest; no free history);
a contract listed after the day cannot be told from one listed but untraded by then (listed_evidence = unconfirmed); contracts delisted
before 9 Dec without expiring (rare: adjustments) are missing; fields other than close are those of the later listing.
"""
README_AS = """# Alpaca asset list, rebuilt days (research only, not trading advice)
Written once by lab-runner scripts/rebuild_snapshots.py (14 Dec 2026). NOT an original snapshot: the originals are in ../assets/.
Days: {days}. Method (source = rebuilt_bracket_plus_daily_bars): every asset of the original snapshots just before (prev_snapshot) and after
(next_snapshot) the day; a field equal in both is kept, a field that differs is null and named in uncertain_fields, except status, which a
daily SIP bar on the day sets to active (status_evidence = bar). bracket = both / n_only (listed between) / p_only (gone between).
Limits: a change that happened and reverted between the two snapshots is invisible; easy_to_borrow, shortable and margin fields that
changed in the bracket stay unknown.
"""
README_BR = """# Interactive Brokers borrow, rebuilt days (research only, not trading advice)
Written once by lab-runner scripts/rebuild_snapshots.py (14 Dec 2026). NOT the lab's own file series (that is data/borrow/ in the lab repo).
Sessions {frm} to {to}, the lab's stocks (five-minute layer, Nov and Dec 2026). Method (source = rebuilt_iborrowdesk_daily): iBorrowDesk's free
daily record of the same IBKR feed: open_fee_rate / open_rebate_rate / open_available = the first value of the day (stands for the
pre-open slot; often null), fee_rate / rebate_rate / available = the day's last value (stands for the late slot), plus high/low.
Limits: not the exact slot times of the lab's collector; symbols iBorrowDesk does not know are absent (listed in the run summary);
one spot check (KELYA 17 Nov) matched the lab's own file to the digit.
"""


def log(*a):
    print(*a, flush=True)


def pq(df):
    b = io.BytesIO()
    df.to_parquet(b, index=False, compression="zstd")
    return b.getvalue()


def strcols(df):
    """object columns: booleans stay boolean, numbers numeric, the rest string (nulls kept)"""
    for c in df.columns:
        if df[c].dtype == object:
            v = df[c].dropna()
            if len(v) and all(isinstance(x, (bool, np.bool_)) for x in v):
                df[c] = df[c].astype("boolean")
            elif len(v) and all(isinstance(x, numbers.Number) and not isinstance(x, (bool, np.bool_)) for x in v):
                df[c] = pd.to_numeric(df[c], errors="coerce")
            else:
                df[c] = df[c].astype("string")
    return df


def ny_date(t):
    return pd.to_datetime(t, utc=True).dt.tz_convert(NY).dt.strftime("%Y-%m-%d")


class Batcher:
    """files collected and uploaded PER_COMMIT at a time (the archive's commit limit is shared by every lab job)"""

    def __init__(self, arch, msg):
        self.arch, self.msg, self.pend, self.done = arch, msg, [], []

    def add(self, path, data):
        self.pend.append((path, data))
        if len(self.pend) >= PER_COMMIT:
            self.flush()

    def flush(self):
        if self.pend:
            self.arch.put_many(self.pend, self.msg)
            self.done += [p for p, _ in self.pend]
            self.pend = []


# ---------------------------------------------------------------- option contracts
def oc_rebuild_day(day, contracts, last_close, first_bar, original_syms):
    """contracts: all fields (one row per symbol); last_close: {(symbol) -> DataFrame of (date, close)} handled by caller as a frame"""
    C = contracts[contracts.expiration_date.astype(str) >= day].copy()
    lc = last_close[last_close.date <= day].sort_values("date").drop_duplicates("symbol", keep="last").set_index("symbol")
    C["close_price"] = C.symbol.map(lc.c).astype("float64")
    C["close_price_date"] = C.symbol.map(lc.date).astype("string")
    C["open_interest"] = float("nan")
    C["open_interest_date"] = pd.Series([pd.NA] * len(C), index=C.index, dtype="string")
    fb = C.symbol.map(first_bar)
    ev = pd.Series("unconfirmed", index=C.index, dtype="string")
    ev[(fb.astype("string").fillna("9999-99-99") <= day).astype(bool)] = "bar_by_day"
    ev[C.symbol.isin(original_syms)] = "original_snapshot"
    C["listed_evidence"] = ev
    C["current_status"] = C["status"].astype("string")
    C["status"] = "active"
    C["rebuilt_day"] = day
    C["source"] = "rebuilt_contracts_list_plus_daily_bars"
    return C.sort_values(["underlying_symbol", "expiration_date", "type", "strike_price"]).reset_index(drop=True)


def do_options(AC, cl, arch, batch, dry):
    have = arch.ls("full_real/alpaca/options_contracts")
    unders = set()
    act = []
    for d in FULL_SNAPS:
        X = arch.read_parquet("full_real/alpaca/options_contracts/%s.parquet" % d)
        unders |= set(X.underlying_symbol.astype(str))
        act.append(X)
    for f in have:
        if f.startswith("has_options_") and "2026-11-20" <= f[12:22] <= FULL_SNAPS[-1]:
            H = arch.read_parquet("full_real/alpaca/options_contracts/" + f)
            unders |= set(H[H.has_options.astype(bool)].symbol.astype(str))
    unders = sorted(unders)
    A = pd.concat(act, ignore_index=True).sort_values("snapshot_utc").drop_duplicates("symbol", keep="last")
    log("options: %d underlyings, %d listed contracts in the 9-11 Dec snapshots" % (len(unders), len(A)))
    # contracts expired since the first rebuilt day
    rows, unknown = [], []
    lte = dt.date.today().isoformat()
    for i in range(0, len(unders), 25):
        grp = unders[i:i + 25]
        for _ in range(10):
            try:
                for j in cl.pages(AC.TRADE + "/v2/options/contracts", {"underlying_symbols": ",".join(grp), "status": "inactive",
                                                                       "expiration_date_gte": OC_DAYS[0], "expiration_date_lte": lte, "limit": 10000}):
                    rows += j.get("option_contracts") or []
                break
            except AC.HttpError as e:
                msg = str(e)
                if e.status != 422 or "invalid underlying symbols:" not in msg:
                    raise
                tail = msg.split("invalid underlying symbols:")[1]
                toks = tail.split('"')[0].strip().split(",")
                if '"' not in tail:
                    toks = toks[:-1]
                bad = set(t.strip() for t in toks if t.strip())
                if not bad:
                    raise
                unknown += sorted(bad)
                grp = [x for x in grp if x not in bad]
                if not grp:
                    break
    E = pd.DataFrame(rows)
    log("options: %d contracts expired %s..%s (%d underlyings unknown to Alpaca)" % (len(E), OC_DAYS[0], lte, len(unknown)))
    keep = [c for c in A.columns if c not in ("snapshot_utc",)]
    if len(E):
        for c in ("open_interest", "close_price", "strike_price", "size", "multiplier"):
            if c in E:
                E[c] = pd.to_numeric(E[c], errors="coerce")
        E = strcols(E)
        E = E[[c for c in keep if c in E.columns]]
    C = pd.concat([A[keep], E], ignore_index=True).drop_duplicates("symbol", keep="first")
    C = C[C.expiration_date.astype(str) >= OC_DAYS[0]].reset_index(drop=True)
    C = strcols(C)
    # daily bars from three weeks before the first day to the day after the last (indicative feed; the newest session is refused)
    syms = sorted(C.symbol.astype(str))
    start = (pd.Timestamp(OC_DAYS[0]) - pd.Timedelta(days=21)).strftime("%Y-%m-%d")
    end = (pd.Timestamp(FULL_SNAPS[0]) - pd.Timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    brs = []
    for i in range(0, len(syms), 100):
        for j in cl.pages(AC.DATA + "/v1beta1/options/bars", {"symbols": ",".join(syms[i:i + 100]), "timeframe": "1Day", "start": start,
                                                              "end": end, "limit": 10000}):
            for s, lst in (j.get("bars") or {}).items():
                brs += [(s, b["t"], b["c"]) for b in lst]
        if i % 5000 == 0:
            log("  bars: %d of %d contracts asked, %d bars, %d requests" % (i + 100, len(syms), len(brs), cl.lim.n))
    B = pd.DataFrame(brs, columns=["symbol", "t", "c"])
    B["date"] = ny_date(B.t) if len(B) else pd.Series(dtype="string")
    first_bar = B.groupby("symbol").date.min().to_dict() if len(B) else {}
    out = {"underlyings": len(unders), "contracts_pool": len(C), "bars": len(B), "unknown_underlyings": unknown, "days": {}}
    for day in OC_DAYS:
        orig = set()
        if "%s.parquet" % day in have:
            orig = set(arch.read_parquet("full_real/alpaca/options_contracts/%s.parquet" % day, columns=["symbol"]).symbol.astype(str))
        R = oc_rebuild_day(day, C, B[["symbol", "date", "c"]], first_bar, orig)
        batch.add("%s/%s.parquet" % (OUT_OC, day), pq(R))
        out["days"][day] = {"rows": len(R), "with_close": int(R.close_price.notna().sum()),
                            "close_on_day": int((R.close_price_date == day).sum()),
                            "evidence": R.listed_evidence.value_counts().to_dict(), "original_rows": len(orig)}
        log("options %s: %s" % (day, out["days"][day]))
    batch.add(OUT_OC + "/README.md", README_OC.format(days=", ".join(OC_DAYS)))
    return out


# ---------------------------------------------------------------- assets
def as_rebuild_day(day, P, N, pdate, ndate, bar_syms):
    P = P.drop_duplicates("id").set_index("id")
    N = N.drop_duplicates("id").set_index("id")
    cols = [c for c in N.columns if c != "snapshot_utc"]
    rows = []
    for i in P.index.union(N.index):
        inp, inn = i in P.index, i in N.index
        if inp and inn:
            p, n = P.loc[i], N.loc[i]
            r = {c: p.get(c) for c in cols}
            unc = []
            for c in cols:
                a, b = p.get(c), n.get(c)
                if not ((pd.isna(a) and pd.isna(b)) or str(a) == str(b)):
                    r[c] = None
                    unc.append(c)
            br = "both"
        else:
            src = P.loc[i] if inp else N.loc[i]
            r = {c: src.get(c) for c in cols}
            unc = ["status"]
            r["status"] = None
            br = "p_only" if inp else "n_only"
        r["id"] = i
        sym = str(r.get("symbol") or (N.loc[i, "symbol"] if inn else P.loc[i, "symbol"]))
        r["symbol"] = sym
        ev = "bracket"
        if sym in bar_syms:
            ev = "bar"
            if r.get("status") is None or "status" in unc:
                r["status"] = "active"
                unc = [u for u in unc if u != "status"]
        elif "status" in unc:
            ev = "none"
        r["uncertain_fields"] = ",".join(unc)
        r["status_evidence"] = ev
        r["bracket"] = br
        rows.append(r)
    R = pd.DataFrame(rows)
    R["prev_snapshot"], R["next_snapshot"], R["rebuilt_day"] = pdate, ndate, day
    R["source"] = "rebuilt_bracket_plus_daily_bars"
    R = strcols(R)
    return R.sort_values(["symbol", "status"]).reset_index(drop=True)


def do_assets(AC, cl, arch, batch, dry):
    have = sorted(f[:10] for f in arch.ls("full_real/alpaca/assets") if f[:4].isdigit() and f.endswith(".parquet"))
    out = {}
    for day in AS_DAYS:
        if day in have:
            out[day] = "original exists, skipped"
            continue
        p = [d for d in have if d < day][-1]
        n = [d for d in have if d > day][0]
        P = arch.read_parquet("full_real/alpaca/assets/%s.parquet" % p)
        N = arch.read_parquet("full_real/alpaca/assets/%s.parquet" % n)
        syms = sorted(set(P[P.status.astype(str) == "active"].symbol.astype(str)) | set(N[N.status.astype(str) == "active"].symbol.astype(str)))
        nxt = (pd.Timestamp(day) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        bar_syms = set()
        for i in range(0, len(syms), 200):
            grp = syms[i:i + 200]
            for _ in range(10):
                try:
                    for j in cl.pages(AC.DATA + "/v2/stocks/bars", {"symbols": ",".join(grp), "timeframe": "1Day", "start": day, "end": nxt,
                                                                    "feed": "sip", "adjustment": "raw", "limit": 10000}):
                        for s, lst in (j.get("bars") or {}).items():
                            if any(str(b.get("t", ""))[:10] == day for b in lst):
                                bar_syms.add(s)
                    break
                except AC.HttpError as e:          # a symbol the data API refuses: ask the rest one by one
                    if e.status not in (400, 422) or len(grp) == 1:
                        if len(grp) == 1:
                            break
                        raise
                    for s in grp:
                        try:
                            j = cl.get(AC.DATA + "/v2/stocks/bars", {"symbols": s, "timeframe": "1Day", "start": day, "end": nxt, "feed": "sip"})
                            if (j.get("bars") or {}).get(s):
                                bar_syms.add(s)
                        except AC.HttpError:
                            pass
                    break
        R = as_rebuild_day(day, P, N, p, n, bar_syms)
        batch.add("%s/%s.parquet" % (OUT_AS, day), pq(R))
        out[day] = {"rows": len(R), "prev": p, "next": n, "with_bar": len(bar_syms), "bar_set_sha": __import__("hashlib").sha1(",".join(sorted(bar_syms)).encode()).hexdigest()[:12], "bracket": R.bracket.value_counts().to_dict(),
                    "rows_with_uncertain_fields": int((R.uncertain_fields != "").sum()), "status_null": int(R.status.isna().sum()),
                    "active": int((R.status == "active").sum())}
        log("assets %s: %s" % (day, out[day]))
    batch.add(OUT_AS + "/README.md", README_AS.format(days=", ".join(AS_DAYS)))
    return out


# ---------------------------------------------------------------- borrow
def ibd_rows(sym, j, days):
    out = []
    for r in j.get("daily") or []:
        if r.get("date") in days:
            out.append({"symbol": sym, "date": r["date"], "open_fee_rate": r.get("open_fee"), "open_rebate_rate": r.get("open_rebate"),
                        "open_available": r.get("open_available"), "fee_rate": r.get("fee"), "rebate_rate": r.get("rebate"),
                        "available": r.get("available"), "high_fee_rate": r.get("high_fee"), "low_fee_rate": r.get("low_fee"),
                        "high_available": r.get("high_available"), "low_available": r.get("low_available")})
    return out


def do_borrow(AC, cl, arch, batch, dry, gap=1.5, max_min=200):
    raise SystemExit("borrow part removed 14 Dec 2026: iBorrowDesk's /api/ endpoints are its web app's internal interface; programmatic use is its paid keyed API")
    import requests
    syms = set()
    for m in ("2026-11", "2026-12"):
        syms |= set(AC.month_symbols(arch, m))
    syms = sorted(s for s in syms if s and s.replace(".", "").isalnum())
    days = set(s["date"] for s in AC.sessions(cl, BR_FROM, BR_TO))
    log("borrow: %d lab stocks, %d sessions %s..%s" % (len(syms), len(days), BR_FROM, BR_TO))
    ses = requests.Session()
    ses.headers.update({"User-Agent": "research-client/1.0", "Accept": "application/json"})
    # (14 Dec, run 49313572942) the site stopped answering the runner after about 100 quick requests: adaptive spacing, back-off and retry
    # of the same stock, and a stop only after 10 stocks in a row fail through the whole back-off
    rows, missing, failed, codes, consec = [], [], [], {}, 0
    t0, read_n = time.time(), len(syms)
    for k, s in enumerate(syms):
        if time.time() - t0 > max_min * 60:
            log("borrow: time limit, %d of %d stocks read" % (k, len(syms)))
            read_n = k
            break
        ok = False
        for att in range(5):
            time.sleep(gap)
            try:
                r = ses.get("https://www.iborrowdesk.com/api/ticker/" + s.replace(".", " "), timeout=40)
                code = r.status_code
            except Exception as e:
                r, code = None, type(e).__name__
            codes[str(code)] = codes.get(str(code), 0) + 1
            if code == 200:
                try:
                    rows += ibd_rows(s, r.json(), days)
                    ok = True
                except ValueError:
                    pass
                gap = max(1.5, gap * 0.95)
                break
            if code == 404:
                missing.append(s)
                ok = True
                break
            gap = min(20.0, gap * 2)
            wait = 60 * (att + 1)
            log("  borrow: %s answered %s, waiting %d s, spacing now %.1f s" % (s, code, wait, gap))
            time.sleep(wait)
        if ok:
            consec = 0
        else:
            failed.append(s)
            consec += 1
            if consec >= 10:
                log("borrow: 10 stocks in a row failed through the back-off, stopping at %d of %d" % (k + 1, len(syms)))
                read_n = k + 1
                break
        if k % 250 == 0:
            log("  borrow: %d of %d stocks, %d rows, %d unknown, %d failed, codes %s" % (k + 1, len(syms), len(rows), len(missing), len(failed), codes))
    B = pd.DataFrame(rows)
    out = {"stocks": len(syms), "stocks_read": read_n, "http_codes": codes, "rows": len(B), "unknown_to_iborrowdesk": len(missing), "failed": len(failed), "days": {}}
    if len(B):
        for c in B.columns[2:]:
            B[c] = pd.to_numeric(B[c], errors="coerce")
        B["source"] = "rebuilt_iborrowdesk_daily"
        B = strcols(B)
        for d, g in B.groupby("date"):
            batch.add("%s/%s.parquet" % (OUT_BR, d), pq(g.sort_values("symbol").reset_index(drop=True)))
            out["days"][d] = {"rows": len(g), "with_open": int(g.open_fee_rate.notna().sum()), "with_last": int(g.fee_rate.notna().sum())}
        batch.add(OUT_BR + "/README.md", README_BR.format(frm=BR_FROM, to=BR_TO))
    out["unknown_sample"], out["failed_sample"] = missing[:40], failed[:40]
    log("borrow: %s" % json.dumps({k: v for k, v in out.items() if k != "days"}))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("lab")
    ap.add_argument("out")
    ap.add_argument("--parts", default="options,assets")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args(argv)
    sys.path.insert(0, os.path.join(a.lab, "code", "collect", "alpaca"))
    import alp_common as AC
    os.makedirs(a.out, exist_ok=True)
    arch = AC.Archive(dry=a.dry)
    cl = AC.Client(AC.Limiter(100, 80))
    summary = {"started_utc": AC.now_utc().isoformat()}
    for part, fn, msg in (("options", do_options, "Rebuilt option contracts (separate folder)"),
                          ("assets", do_assets, "Rebuilt Alpaca asset lists (separate folder)"),
                          ("borrow", do_borrow, "Rebuilt IBKR borrow from iBorrowDesk (separate folder)")):
        if part not in a.parts.split(","):
            continue
        b = Batcher(arch, msg)
        try:
            summary[part] = fn(AC, cl, arch, b, a.dry)
        except Exception as e:
            summary[part] = {"error": "%s: %s" % (type(e).__name__, str(e)[:300])}
            log("%s FAILED: %s" % (part, summary[part]["error"]))
        b.flush()
        summary[part + "_files"] = b.done
        json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1, default=str)
    summary["ended_utc"] = AC.now_utc().isoformat()
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1, default=str)
    log(json.dumps(summary, default=str)[:6000])
    bad = [p for p in a.parts.split(",") if isinstance(summary.get(p), dict) and "error" in summary[p]]
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
