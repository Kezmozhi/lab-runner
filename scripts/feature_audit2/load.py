"""The raw frames of a set of stocks, cut at the last day. Research only."""
import numpy as np, pandas as pd, pyarrow.parquet as pq, pyarrow.compute as pc
S1, S2, REC = "v11r/stage1/", "v11r/stage2/", "v11r/stage1/records/"
END = pd.Timestamp("2025-06-30 23:59:59")


def names(box, p):
    return pq.ParquetFile(box.get(p)).schema_arrow


def read(box, p, cols=None, stock=None, key="stock_id", when=None, start=None, end=END):
    """named columns of the rows of the given stocks, with `when` in [start, end]"""
    path = box.get(p); sch = pq.ParquetFile(path).schema_arrow; f = []
    if when is not None:
        f.append((when, "<=", pd.Timestamp(end)))
        if start is not None:
            f.append((when, ">=", pd.Timestamp(start)))
    if stock is not None:
        f.append((key, "in", list(stock)))
    d = pq.read_table(path, columns=cols, filters=f or None).to_pandas()
    for c in d.columns:
        if str(sch.field(c).type).startswith("timestamp"):
            d[c] = pd.to_datetime(d[c], errors="coerce").astype("datetime64[ns]") if not str(sch.field(c).type).startswith("timestamp[us") else pd.to_datetime(d[c].astype("datetime64[us]"), errors="coerce").where(lambda s: (s > pd.Timestamp("1990-01-01")) & (s < pd.Timestamp("2050-01-01"))).astype("datetime64[ns]")
        elif "string" in str(sch.field(c).type):
            d[c] = d[c].astype(object)
    return d
