"""(21 Dec 2026) chronos.py reads the daily intake's price chunks (the merged/top-up files end 19 Nov 2026). Offline: the chunk reader and the
file pick are taken from chronos.py's source and run on a fake chunk. Run: python3 kaggle/model-chronos/test_chronos_chunks.py"""
import ast, json, os, tempfile
import pandas as pd

SRC = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "chronos.py")).read()
tree = ast.parse(SRC)
fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "chunk_frame")
ns = {"pd": pd}
exec(compile(ast.Module([fn], []), "chronos.py", "exec"), ns)
pick = next(n for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "CHUNKS")

rows_split = [["AAA", "2026-12-17", 1, 2.0, 0.5, 1.5, 1000, 10, 1.2], ["AAA", "2026-12-18", 1.5, 2.5, 1.0, 2.0, 2000, 12, 1.8]]
rows_raw = [["AAA", "2026-12-17", 9, 9, 9, 9, 1, 1, 9]]
p = os.path.join(tempfile.mkdtemp(), "chunk_20261218.parquet")
pd.DataFrame({"adj": ["raw", "split"], "rows": [json.dumps(rows_raw), json.dumps(rows_split)], "end": ["20261218"] * 2}).to_parquet(p, index=False)
d = ns["chunk_frame"](p)
assert list(d.columns) == ["symbol", "date", "volume", "high", "low", "close"], d.columns
assert len(d) == 2 and d.volume.tolist() == [1000, 2000] and d.high.tolist() == [2.0, 2.5], d     # split-adjusted rows only
FILES = ["full_real/updates/daily_2026-12-18/prices/chunk_20261218.parquet", "full_real/updates/daily_2026-12-10_r2/prices/chunk_20261210.parquet",
         "full_real/updates/daily_2026-12-18/news/news.parquet", "full_real/prices_topup/2026-11-19.parquet"]
ns2 = {"FILES": FILES}
exec(compile(ast.Module([pick], []), "chronos.py", "exec"), ns2)
assert ns2["CHUNKS"] == sorted(FILES[:2]), ns2["CHUNKS"]
print("ok")
