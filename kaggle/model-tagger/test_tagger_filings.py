"""(21 Dec 2026) the tagger's filings loader reads the daily intake's exhibits too (the archive file ends Oct 2026). Offline: the helpers are
taken from tagger.py's source (the module itself starts the Kaggle run on import). Run: python3 kaggle/model-tagger/test_tagger_filings.py"""
import ast, os, re
import pandas as pd

SRC = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "tagger.py")).read()
fns = [n for n in ast.parse(SRC).body if isinstance(n, ast.FunctionDef) and n.name in ("filing_files", "cik_text", "filing_rows", "in_universe")]
ns = {"pd": pd, "re": re}
exec(compile(ast.Module(fns, []), "tagger.py", "exec"), ns)

FILES = ["full_real/sec/exhibits.parquet", "full_real/updates/daily_2026-12-18/sec/exhibits.parquet",
         "full_real/updates/daily_2026-11-20_r2/sec/exhibits.parquet", "full_real/updates/daily_2026-12-18/sec/filings.parquet", "full_real/news/news.parquet"]
assert ns["filing_files"](FILES) == ["full_real/sec/exhibits.parquet", "full_real/updates/daily_2026-11-20_r2/sec/exhibits.parquet",
                                     "full_real/updates/daily_2026-12-18/sec/exhibits.parquet"]
assert [ns["cik_text"](c) for c in (1234, 1234.0, "0001234", None, "x")] == ["cik:1234"] * 3 + ["", ""]
long = "Company announces a registered direct offering of common stock priced at the market under Nasdaq rules."
d = pd.DataFrame({"cik": [1234.0, "0005678", 9], "accession": ["a1", "a2", "a3"], "form": ["8-K"] * 3,
                  "accepted_et": ["2026-12-17 16:05:00", "2026-12-18 08:00:00", "2026-12-18 09:00:00"], "file": ["ex99.htm"] * 3,
                  "headline": ["Offering", "Deal", ""], "text": [long, long, "(error: HTTP 404)" + "x" * 80]})
rows = ns["filing_rows"](d)
assert [r["ticker"] for r in rows] == ["cik:1234", "cik:5678"] and rows[0]["date"] == "2026-12-17", rows     # the error row is dropped
U = ({"ABC"}, {1234})
assert ns["in_universe"](rows[0], U) and not ns["in_universe"](rows[1], U)
print("ok")
