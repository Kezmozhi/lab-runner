"""Formats only: columns, types, row numbers and the span of dates of the files that the second program reads."""
import pyarrow.parquet as pq, pyarrow.compute as pc

FILES = ["a113_v1/run/scores_to_30_June_2025.parquet", "a111_rounds_v2/round_2/parts/night_all_rows.parquet", "a111_rounds_v2/round_2/parts/day_all_rows.parquet", "a111_rounds_v2/round_2/parts/night_scores.parquet",
         "v11r/stage1/prices_daily.parquet", "v11r/stage1/universe_daily.parquet", "v11r/stage1/splits.parquet", "v11r/stage1/ids_daily.parquet", "v11r/stage1/securities.parquet", "v11r/stage1/ticker_map.parquet", "v11r/stage1/price_fixes.parquet",
         "v11r/stage1/fin_facts.parquet", "v11r/stage1/fin_quarterly.parquet", "v11r/stage1/issue_names.parquet", "v11/stage1/universe_daily.parquet", "a72/inputs_w/w_night_main.parquet", "full_real/intraday5m/2024-10.parquet", "full_real/intraday5m_fill/2024-10.parquet"]


def main(box):
    out = {}
    names = box.api.list_repo_files("Kemo2026/microcap-research-archive", repo_type="dataset")
    out["fill_files"] = sorted(x for x in names if x.startswith("full_real/intraday5m_fill/") and "/202" in x and "2026" not in x)
    out["full_real_folders"] = sorted({"/".join(x.split("/")[:2]) for x in names if x.startswith("full_real/")})
    for p in FILES:
        if p not in names:
            out[p] = "not there"; continue
        f = pq.ParquetFile(box.get(p)); d = {"rows": f.metadata.num_rows, "columns": {n.name: str(n.type) for n in f.schema_arrow}}
        meta = f.schema_arrow.metadata or {}
        for c in ("date", "ts", "eff", "filed", "line", "why", "member", "sec_type", "form"):
            if c in d["columns"]:
                x = pq.read_table("/tmp/box/" + p, columns=[c])[c]
                if c in ("line", "why", "member", "sec_type"):
                    d["values_" + c] = {str(v["values"]): v["counts"] for v in pc.value_counts(x).to_pylist()}
                elif c != "form":
                    d["span_" + c] = [str(pc.min(x)), str(pc.max(x))]
        out[p] = d
        if "prices" not in p:
            box.drop(p)
    box.put("probe.json", out)
