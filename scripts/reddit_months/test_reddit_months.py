import os, sys, json, tempfile
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reddit_months as M


def test_whole():
    d = tempfile.mkdtemp(); mk = lambda f: os.makedirs(os.path.dirname(os.path.join(d, f)), exist_ok=True) or os.path.join(d, f)
    pd.DataFrame({"symbol": ["ABCD", "BIGG", "GONE"], "date": pd.to_datetime(["2026-10-02"] * 3), "member": ["in", "in", "out"], "mcap": [5e7, 9e9, 1e7]}).to_parquet(mk(M.UNI))
    t = pd.Timestamp("2026-10-05 08:00")
    A = [("post", "p1", "alice", None, "ABCD to run\nsee https://x.y/z u/bob_1 mail a@b.co"), ("comment", "c1", "bob", "t3_p1", "yes"), ("comment", "c2", "AutoModerator", "t3_p1", "rules"),
         ("post", "p2", "carl", None, "BIGG and GONE"), ("comment", "c3", "dan", "t3_p2", "nothing here"),
         ("post", "p3", "eve", None, "Daily lounge")] + [("comment", "k%d" % i, "u%d" % i, "t3_p3", "ABCD moving" if i == 50 else "word %d" % i) for i in range(100)]
    pd.DataFrame([{"evidence_id": "R:%s:%s" % (k[0], i), "public_time": t + pd.Timedelta(minutes=n), "kind": k, "subreddit": "s", "author": a, "id": i, "link_id": l} for n, (k, i, a, l, _) in enumerate(A)]).to_parquet(mk(M.META))
    pd.DataFrame([{"evidence_id": "R:%s:%s" % (k[0], i), "text": x} for k, i, a, l, x in A]).to_parquet(mk(M.TEXTS))
    s = int(pd.Timestamp("2026-11-03 13:00", tz="UTC").timestamp()); long = "the same advert again and again about $abcd, buy it now before it is too late"
    pd.DataFrame({"kind": "post", "id": ["n1", "n2"], "created_utc": [s, s + 60], "subreddit": "x", "author": ["f", "g"], "title": ["", ""], "text": [long, long], "link_id": None}).to_parquet(mk("full_real/updates/daily_2026-11-03/reddit/posts.parquet"))
    o = tempfile.mkdtemp(); M.main(["--first", "2026-10", "--last", "2026-11", "--out", o, "--local", d])
    x = open(o + "/2026-10/part_00.txt").read(); c = json.load(open(o + "/2026-10/counts.json"))
    assert "alice" not in x and "bob" not in x and "x.y" not in x and "a@b.co" not in x and M.who("alice") in x
    assert "BIGG" not in x and "rules" not in x and "- 05 08:01 %s: yes" % M.who("bob") in x
    assert [w in x for w in ("word 47", "word 48", "word 49", "word 51", "word 52", "word 53")] == [False, True, True, True, True, False]
    assert c["discussions"] == 2 and c["days"] == 1
    y = open(o + "/2026-11/part_00.txt").read(); assert y.count("same advert") == 1 and "(x2)" in y and "03 08:00" in y


def test_short():
    t = pd.Timestamp("2026-10-05 08:00"); D = pd.DataFrame([dict(id=i, kind=k, sub="pennystocks", author="a", link=l, t=t, text=x) for i, k, l, x in
        [("p", "post", None, "ABCD run\n" + "y " * 1500), ("a", "comment", "t3_p", "lol"), ("b", "comment", "t3_p", "sold half at 3.10 today"), ("q", "post", None, "ABCD\n")]])
    x, c = M.month_texts(D, {"ABCD"}, True); assert len(x) == 1 and "lol" not in x[0] and "3.10" in x[0] and "[cut]" in x[0] and c["discussions_left_out_as_short"] == 1
    assert len(M.month_texts(D, {"ABCD"})[0]) == 2


def test_extra():
    t = pd.Timestamp("2026-10-05 08:00"); D = pd.DataFrame([dict(id=i, kind=k, sub=u, author="a", link=l, t=t, text=x) for i, k, u, l, x in
        [("p", "post", "Daytrading", None, "Which broker for low float runners?"), ("a", "comment", "Daytrading", "t3_p", "mind the premarket halts"), ("q", "post", "Daytrading", None, "ABCD low float premarket halt"),
         ("r", "post", "stocks", None, "what a nice day"), ("s", "post", "pennystocks", None, "how I began " * 20)]])
    x, _ = M.month_texts(D, {"ABCD"}, False, True); j = "\n".join(x); assert len(x) == 2 and "Which broker" in j and "mind the" in j and "how I began" in j and "ABCD" not in j


def test_words():
    w = M.plain_words(["the edge is near", "an edge", "edge", "EDGE", "RETO RETO", "NEAR"], {"EDGE", "RETO", "NEAR"})
    assert w == {"EDGE"} and M.named("EDGE RETO PC $PC $EDGE", {"EDGE", "RETO", "PC"}, w) == {"EDGE", "RETO", "PC"} and M.named("EDGE PC", {"EDGE", "PC"}, w) == set()


def test_parts():
    P = M.parts(["é" * 60000, "b" * 40000, "c"]); assert all(len(p.encode()) <= M.PART for p in P) and "".join(P).replace("\n", "").count("é") == 60000


if __name__ == "__main__":
    test_whole(); test_short(); test_extra(); test_words(); test_parts(); print("ok")
