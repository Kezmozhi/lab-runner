"""made-up numbers only"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, run as W, unknown as N
D = pd.DataFrame({"lmcap": np.log([2e5, 5e6]), "ldv20": np.log1p([1e3, 1e4]), "lshares": [1., 2.], "turnover": [.1, .2], "mcap_known": np.float32([1, 1]), "lpx": [3., 4.]})
B, x = N.blank(D, W); assert x.tolist() == [True, False] and B.loc[0, ["lmcap", "lshares", "turnover"]].isna().all() and B.mcap_known.tolist() == [0, 1] and B.lpx.equals(D.lpx) and B.loc[1].equals(D.loc[1])
assert D.mcap_known.tolist() == [1, 1]
assert N.differs([1., np.nan, 1., 0.], [1.00001, np.nan, np.nan, 1e-9]).tolist() == [False, False, True, False] and N.differs([1.], [1.001]).all()
wf = os.environ.get("WFEAT")
if wf:                                                       # with the lab's own builder: the undone layer gives the same inputs, the old turnover does not
    sys.path.insert(0, wf); import wfeat
    r = np.random.default_rng(1); s = pd.bdate_range("2023-01-02", periods=420); raw = np.exp(np.cumsum(r.normal(0, .05, 420))); vol = r.integers(1e3, 9e5, 420).astype(float); f = .05
    P = pd.DataFrame({"sid": "A", "date": s, "o": raw / f, "h": raw * 1.1 / f, "l": raw * .9 / f, "c": raw / f, "v": vol * f, "n": 5, "dv": raw * vol, "raw_c": raw})
    a, b, c = (N.night(z, s[-1], wfeat) for z in (P.copy(), N.undone(P, pd.Series({"A": f})), N.one_more(P)))
    F = [k for k in wfeat.FEAT if k in a and k not in N.FROM_TABLE]
    assert len(F) >= 32 and not any(N.differs(a[k].astype("float32"), b[k].astype("float32")).any() for k in F) and N.differs(a.v, b.v).all(), [k for k in F if N.differs(a[k], b[k]).any()]
q = pd.DataFrame({c: [1.3, 2.6] for c in "ohlc"}); z = N.no_ties(q); assert np.allclose(z.c, q.c) and (z.h > q.h).all()
print("ok")
