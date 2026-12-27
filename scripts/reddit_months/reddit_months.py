"""Reading texts of the lab's Reddit archive, month by month (New York days). For READING only: no model is trained on it, nothing of it enters a ranking,
no outcome or price is read (the market value of a stock is used only to know whether it is under $300M that month).
A discussion is taken when its post or one of its comments names a micro or nano cap of the lab that month:
  a post about one (in its title or with a $, or any post naming one in a small-stock forum): post and every comment;
  otherwise (a comment names one, or a long post in passing): the post, those comments and the two before and after each.
Left out: AutoModerator, deleted items, empty texts; the second copy of a text of 60 characters or more is counted (xN), not repeated.
Accounts are codes; links, user names, addresses and numbers of telephones are masked. The public print holds a month and counts.
usage: python3 reddit_months.py --first YYYY-MM --last YYYY-MM --out FOLDER [--local DIR]"""
import argparse, collections, hashlib, json, os, re, sys, time
import numpy as np, pandas as pd

REPO = "Kemo2026/microcap-research-archive"
META, TEXTS, UNI = "stage1/records/reddit.parquet", "sandbox_backup_2026-11-10/lab/s1/records/reddit_text.parquet", "stage1/universe_daily.parquet"
CAP, PART = 3e8, 75000
STOP = set("""A I AI ALL AM AN AND ANY API APR APY ARE AS AT ATH ATM AUG BE BIG BUY BY CAN CEO CFO COO CTO CPI DAY DCA DD DEC DM DO DTE EDIT EOD EPS ER ET ETA
ETF EU EV EVER EVERY FAQ FDA FEB FED FOMC FOMO FOR FREE FUD FY FYI GAIN GDP GET GO GOOD GREAT HAS HE HOD HOLD HOPE HUGE HOT IMO IN IPO IRA IRS IS IT ITM IV JAN
JUL JUN JUST LFG LLC LMAO LOD LOL LOVE LOW MACD MAR MAY ME MOASS MOON MY NAV NDA NEW NEXT NFA NICE NO NOT NOV NOW NSFW NYSE OCT OF OG OK ON ONE OPEN OR OTC OTM OUT
PDT PE PLAY PM PMI POST PR PT PUT REAL RED RH ROI RS RSI RUN SAFE SEC SEE SELL SEP SHE SO SP STAY STOP SURE TA TD TF THE TLDR TO TOP TRUE TV UK UP US USA USD VERY
VWAP WAY WE WHEN WHO WHY WIN WSB WTF YES YOLO YOU YOUR YTD TP TE RR RIP LONG SHORT CASH GLOBAL PUMP DUMP LIVE FUND LAND PLUS LIFE CARE LINK PC CIA NYC DYOR MSS NC MF TIL III AZ AP VS AKA MB HERE HIT HOUR MOVE GAME BOOM PARA
AC CA CT DC FL GA IL LA MA MD MI MN MO MS NB ND NE NH NM NV OH PA RI SC SD TN TX UT VA WA WI WV WY EST PST CST UTC ID IP HR IQ ML LLM GPU CPU SSD RAM USB EM ED IE EG FX KPI
MRI CT NIH CDC DOJ FBI NSA EPA DOE DOD NASA UN NATO WW GG WP LMK IDK IMHO TBH SMH BRO BTC ETH SOL XRP HODL DRS FTD SI FF BB HL HH LL LH PB PS PP PO""".split())
SMALL_SUBS = set("""pennystocks 10xPennyStocks RobinHoodPennyStocks Shortsqueeze SmallCapStocks Biotechplays UraniumSqueeze Wallstreetbetsnew SqueezePlays biotech_stocks""".split())
cash_re, bare_re = re.compile(r"\$([A-Za-z]{1,5})\b"), re.compile(r"\b([A-Z]{2,5})\b")


word_re = re.compile(r"[A-Za-z]{2,5}")


def plain_words(texts, sym):
    """symbols that people also write as an ordinary word (small letters at least as often as capitals): they count only with a $"""
    n = collections.Counter(w for t in texts for w in word_re.findall(t)); low = collections.Counter()
    for w, k in n.items():
        if w != w.upper():
            low[w.upper()] += k
    return {s for s in sym if low[s] >= max(3, n[s])}


def named(text, sym, words=frozenset()):
    return {x.upper() for x in cash_re.findall(text) if x.upper() not in ("LINK", "SOL", "BTC", "ETH")} & sym | ({x for x in bare_re.findall(text) if x not in STOP and x not in words} & sym)


def clean(s):
    s = re.sub(r"https?://\S+|www\.\S+", "[link]", s or "")
    s = re.sub(r"[\w.+-]+@[\w-]+\.[\w.]+", "[mail]", s)
    s = re.sub(r"(?<![\w/])/?u/[\w-]+", "[user]", s)
    s = re.sub(r"(?<!\w)@[A-Za-z_]\w{2,}", "[user]", s)
    s = re.sub(r"(?<![\d.$])\+?\d{1,3}[ -]?\(?\d{3}\)?[ -]\d{3}[ -]\d{4}\b", "[phone]", s)
    return re.sub(r"\s+", " ", s).strip()


def who(a):
    return hashlib.sha256(("reddit:" + str(a)).encode()).hexdigest()[:7]


def table_old(get, first, last):
    """the joined table (to 25 Oct 2026): id, kind, sub, author, link, t (New York), text"""
    lo, hi = pd.Timestamp(first + "-01"), pd.Timestamp(last + "-01") + pd.offsets.MonthBegin(1)
    M = pd.read_parquet(get(META), columns=["evidence_id", "public_time", "kind", "subreddit", "author", "id", "link_id"],
                        filters=[("public_time", ">=", lo), ("public_time", "<", hi)]).drop_duplicates("evidence_id")
    if not len(M):
        return pd.DataFrame(columns=["id", "kind", "sub", "author", "link", "t", "text"])
    import pyarrow.parquet as pq
    import pyarrow as pa, pyarrow.compute as pc
    want, got = pa.array(M.evidence_id.astype(str)), []
    for b in pq.ParquetFile(get(TEXTS)).iter_batches(200000, columns=["evidence_id", "text"]):
        b = pa.Table.from_batches([b]); b = b.filter(pc.is_in(b["evidence_id"].cast(pa.string()), value_set=want))
        if b.num_rows:
            got.append(b)
    T = pa.concat_tables(got).to_pandas().drop_duplicates("evidence_id")
    M = M.merge(T, on="evidence_id", how="left")
    return pd.DataFrame({"id": M.id.astype(str), "kind": M.kind, "sub": M.subreddit, "author": M.author, "link": M.link_id, "t": M.public_time, "text": M.text})


def table_new(files, get, first, last):
    """the daily folders and the fills after 25 Oct 2026"""
    F = []
    for f in files:
        if last < "2026-10" or not re.search(r"full_real/(updates/(daily_[\w-]+|reddit_backfill_\w+)/reddit(_extra)?/(posts|comments)\.parquet|reddit_raw/gapfill_(26oct_6nov|26oct_6nov_b|thin_1209)/.*\.parquet)$", f):
            continue
        d = pd.read_parquet(get(f))
        if "id" not in d or "created_utc" not in d or not len(d):
            continue
        k = re.search(r"/(posts|comments)[_./]", f)
        if "kind" not in d:
            d["kind"] = k.group(1)[:-1]
        if "subreddit" not in d:
            d["subreddit"] = re.search(r"/(?:posts|comments)_([A-Za-z0-9_]+?)(?:_\d{4}-\d{2}-\d{2})?/", f).group(1)
        body = d["text"] if "text" in d else d["selftext"] if "selftext" in d else d["body"]
        title = d["title"].fillna("").astype(str) + "\n" if "title" in d else ""
        F.append(pd.DataFrame({"id": d.id.astype(str), "kind": d.kind, "sub": d.subreddit, "author": d.author, "link": d["link_id"] if "link_id" in d else None,
                               "t": pd.to_datetime(pd.to_numeric(d.created_utc), unit="s", utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None),
                               "text": title + body.fillna("").astype(str)}))
    if not F:
        return pd.DataFrame(columns=["id", "kind", "sub", "author", "link", "t", "text"])
    return pd.concat(F, ignore_index=True)


def says_something(b, n):
    """short form (months blown up by a few hyped stocks): a comment stays when it has 90 characters, or names one of our stocks beside at least 4 more words, or
    holds a number with a unit, a price or a time beside at least 3 more words"""
    w = len(b.split())
    return len(b) >= 90 or (bool(n) and w >= 5) or (w >= 4 and bool(re.search(r"[$%]|\d", b)))


TALK = re.compile(r"low[- ]float|small[- ]?caps?\b|micro[- ]?caps?\b|nano[- ]?caps?\b|penny stocks?|pennies|pre[- ]?market|gappers?\b|gap(?:ped|s)? up|reverse split|offerings?\b|dilut|\bhalt|short squeeze|\bfloat\b|runners?\b|pump and dump|level 2|hotkeys?|stop[- ]loss|scanner", re.I)


def talk_threads(R, hit):
    """the extra pages: discussions that name none of our stocks but speak of trading them (three different words of TALK), or stand in a small-stock forum"""
    out = set()
    for th, g in R[~R.thread.isin(hit)].groupby("thread", sort=False):
        w = {x.lower() for b in g.body for x in TALK.findall(b)}
        if len(w) >= 3 or (g["sub"].iloc[0] in SMALL_SUBS and sum(map(len, g.body)) >= 200):
            out.add(th)
    return out


def month_texts(R, sym, short=False, extra=False):
    """R: one month's items. Returns the discussions as texts, the counts"""
    R = R[R.author.fillna("").astype(str).str.lower() != "automoderator"].copy()
    n0 = len(R)
    R["body"] = [clean(x) for x in R.text.fillna("").astype(str)]
    R = R[~R.body.isin(["", "[deleted]", "[removed]"])]
    raw = R.text.fillna("").astype(str); words = plain_words(raw, sym)
    R["nm"] = [named(x, sym, words) for x in raw]
    R["about"] = [k == "post" and bool(n) and (s in SMALL_SUBS or bool(named(x.split("\n")[0], sym, words)) or bool({y.upper() for y in cash_re.findall(x)} & n))
                  for k, n, s, x in zip(R.kind, R.nm, R["sub"], raw)]
    R["thread"] = np.where(R.kind == "post", R.id, R.link.fillna("").astype(str).str.replace("t3_", "", regex=False))
    R = R.sort_values(["t", "id"], kind="stable")
    copies = collections.Counter(x for x in R.body if len(x) >= 60); skipped = 0
    seen, out, per, taken = set(), [], collections.Counter(), 0

    def line(r, head):
        b = r.body
        if len(b) >= 60 and copies[b] > 1:
            if b in seen:
                return None
            seen.add(b); b += " (x%d)" % copies[b]
        if short and len(b) > 2500:
            b = b[:2500] + " [cut]"
        w = r.t.strftime("%d %H:%M")
        return ("### %s r/%s id%s by %s: %s" % (w, r.sub, r.id, who(r.author), b)) if head else "- %s %s: %s" % (w, who(r.author), b)

    hit = set(R.thread[[bool(x) for x in R.nm]])
    if extra:
        hit = talk_threads(R, hit)
    for th, g in sorted(R[R.thread.isin(hit)].groupby("thread", sort=False), key=lambda z: z[1].t.iloc[0]):
        p, c = g[g.kind == "post"], g[g.kind != "post"]
        whole = extra or (len(p) and bool(p.about.iloc[0]))
        if not whole:
            on = np.flatnonzero([bool(x) for x in c.nm]); keep = sorted({j for i in on for j in range(max(0, i - 2), min(len(c), i + 3))}); c = c.iloc[keep]
        if short:
            c = c[[says_something(b, n) for b, n in zip(c.body, c.nm)]]
            if len(p) and not len(c) and len(p.body.iloc[0]) < 200:
                skipped += 1; continue
        L = [line(r, True) for r in p.itertuples()] or ["### (post of an earlier month) r/%s id%s" % (g["sub"].iloc[0], th)]
        L += [line(r, False) for r in c.itertuples()]
        L = [x for x in L if x]
        if L:
            out.append("\n".join(L)); taken += len(L)
            for s in set().union(*g.nm):
                per[s] += 1
    return out, {"items": int(n0), "with_text": int(len(R)), "discussions": len(out), "lines_taken": int(taken), "characters": int(sum(map(len, out))),
                 "stocks_named": len(per), "short_form": bool(short), "discussions_left_out_as_short": skipped, "ordinary_words": sorted(words), "most_named": per.most_common(40), "copied_texts": int(sum(v > 1 for v in copies.values()))}


def parts(texts):
    P, cur, n = [], [], 0
    for t in texts:
        for ln in t.split("\n"):
            b = ln.encode()
            for i in range(0, len(b), PART - 10):
                x = b[i:i + PART - 10].decode("utf-8", "ignore")
                if n + len(x.encode()) + 1 > PART:
                    P.append("\n".join(cur)); cur, n = [], 0
                cur.append(x); n += len(x.encode()) + 1
    return P + (["\n".join(cur)] if cur else [])


def symbols(get, months):
    import pyarrow.parquet as pq
    f = get(UNI); cols = set(pq.ParquetFile(f).schema_arrow.names)
    U = pd.read_parquet(f, columns=[c for c in ("symbol", "date", "member", "mcap") if c in cols])
    U["date"] = pd.to_datetime(U.date); U = U[U.symbol.notna()]
    if "member" in U:
        U = U[U.member == "in"]
    if "mcap" in U:
        U = U[U.mcap < CAP]
    U["m"] = U.date.dt.strftime("%Y-%m"); have = sorted(U.m.unique()); S = {}
    G = {m: set(g.astype(str).str.upper()) for m, g in U.groupby("m").symbol}
    for m in months:
        S[m] = G[max([h for h in have if h <= m] or have[:1])]
    return S, sorted(cols)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--first", required=True); ap.add_argument("--last", required=True); ap.add_argument("--out", required=True); ap.add_argument("--local"); ap.add_argument("--short", action="store_true"); ap.add_argument("--extra", action="store_true")
    a = ap.parse_args(argv)
    ms = [str(x) for x in pd.period_range(a.first, a.last, freq="M")]
    if a.local:
        get = lambda f: os.path.join(a.local, f)
        files = [os.path.relpath(os.path.join(d, f), a.local) for d, _, n in os.walk(a.local) for f in n]
    else:
        from huggingface_hub import HfApi, hf_hub_download
        tok = os.environ["HF_TOKEN"]
        get = lambda f: hf_hub_download(REPO, f, repo_type="dataset", token=tok)
        files = HfApi(token=tok).list_repo_files(REPO, repo_type="dataset")
    S, cols = symbols(get, ms)
    R = pd.concat([x for x in (table_old(get, a.first, a.last), table_new(files, get, a.first, a.last)) if len(x)], ignore_index=True)
    R = R.drop_duplicates(["kind", "id"]).reset_index(drop=True)
    R["m"] = R.t.dt.strftime("%Y-%m")
    for m in reversed(ms):
        g = R[R.m == m]
        if not len(g):
            print(m, "no items", flush=True); continue
        t, c = month_texts(g.drop(columns="m"), S[m], a.short, a.extra); P = parts(t); d = os.path.join(a.out, m); os.makedirs(d, exist_ok=True)
        c.update(month=m, parts=len(P), symbols=len(S[m]), days=int(g.t.dt.date.nunique()), subs={str(k): int(v) for k, v in g["sub"].value_counts().items()}, universe_columns=cols)
        for i, x in enumerate(P):
            open(os.path.join(d, "part_%02d.txt" % i), "w").write(x)
        json.dump(c, open(os.path.join(d, "counts.json"), "w"), indent=1)
        print(m, "items", c["items"], "discussions", c["discussions"], "parts", len(P), flush=True)


if __name__ == "__main__":
    main()
