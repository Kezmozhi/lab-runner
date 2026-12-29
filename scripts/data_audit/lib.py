"""Small helpers of the data audit: sections that cannot stop the run, periods, counting by month."""
import traceback, numpy as np, pandas as pd, pyarrow.parquet as pq


class Rep:
    def __init__(self):
        self.d = {}

    def sec(self, name, fn):
        try:
            self.d[name] = fn()
        except Exception as e:
            tb = traceback.extract_tb(e.__traceback__)[-1]
            self.d[name] = {"FAULT": type(e).__name__ + " " + str(e)[:300], "line": tb.lineno}
            print("FAULT section", name.replace(" ", "_"), type(e).__name__, tb.lineno)


def read(path, cols=None, cat=()):
    t = pq.read_table(path, columns=cols, read_dictionary=[c for c in cat if cols is None or c in cols])
    return t.to_pandas()


def ymi(s):
    s = pd.to_datetime(s)
    return (s.dt.year * 100 + s.dt.month).astype("Int64")


def period(s):
    """older, exam (June 2022 to September 2023), dev, seen (second half of 2025), y2026"""
    k = ymi(s).astype("float")
    return pd.Series(np.select([k < 202206, k < 202310, k < 202507, k < 202601, k >= 202601], ["1 older to May 2022", "2 exam Jun 2022 to Sep 2023", "3 Oct 2023 to Jun 2025", "4 Jul to Dec 2025", "5 year 2026"], "0 no date"), index=s.index)


def cnt(s, top=None):
    v = s.value_counts(dropna=False)
    if top:
        v = v.head(top)
    return {str(k): int(x) for k, x in v.items()}


def tab(df, a, b):
    """rows by a and b as nested counts"""
    g = df.groupby([a, b], observed=True, dropna=False).size()
    out = {}
    for (x, y), n in g.items():
        out.setdefault(str(x), {})[str(y)] = int(n)
    return out


def q(s, qs=(0.01, 0.1, 0.5, 0.9, 0.99)):
    s = pd.to_numeric(s, errors="coerce").dropna()
    return {"n": int(len(s)), **{str(k): (float(s.quantile(k)) if len(s) else None) for k in qs}}
