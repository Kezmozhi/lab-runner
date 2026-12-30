"""made-up numbers only"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, run as W
# 1,000 shares of 2 dollars traded, 100,000 shares outstanding: 1% whatever split comes later
assert np.allclose(W.turnover(np.log1p([2000.0]), np.log([200000.0])), 0.01)
x = W.turnover([np.log1p(5.0), np.nan, 3.0], [np.nan, 2.0, 1.0]); assert np.isnan(x[:2]).all() and np.isfinite(x[2])
s = pd.bdate_range("2025-05-26", periods=20); p = {"C": np.ones((20, 2)), "sess": s, "last_s": np.array([19, 19]), "LAST": 19}
q = W.blank_after(p); assert s[4] == W.DEV_END and np.isfinite(q["C"][:10]).all() and np.isnan(q["C"][10:]).all() and (q["last_s"] == 19).all()
x = W.impossible(np.log([2e5, 1e6, 1e6, np.nan]), np.log1p([1e3, 4e6, 6e6, 9e9])); assert x.tolist() == [True, False, True, False]
print("ok")
