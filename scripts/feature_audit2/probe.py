"""Formats, spans and counts of the files the audit reads."""
import numpy as np, pandas as pd, pyarrow.parquet as pq, pyarrow.compute as pc
FILES = ["v11r/stage1/records/short_interest.parquet", "v11r/stage1/records/form144.parquet", "v11r/stage1/fin_facts.parquet", "v11r/stage1/fin_quarterly.parquet", "v11c/stage5/scores_daily.parquet", "v11c/stage4_panel/rows.parquet", "v11c/stage4_panel/series_breaks.parquet", "v11c/stage4_panel/chains.parquet",
         "sandbox_backup_2026-11-10/v11c_local/lab/s4/daily_features.parquet", "feature_gate_v1/card/2024Q1.parquet", "feature_gate_v1/spine.parquet", "feature_wave1_v1/wave1.parquet", "full_real/finra_si_all/si_202406a.parquet", "v11r/stage1/price_fixes.parquet",
         "full_real/intraday5m/2024-10.parquet", "v11r/stage2/insider_buys.parquet", "v11r/stage2/variable_price.parquet", "v11r/stage2/reverse_splits.parquet", "v11r/stage1/records/ipo.parquet", "feature_wave1_v1/sec/headers_000.parquet", "feature_wave1_v1/texts.parquet", "full_real/sec_company/companies.parquet", "a111_rounds_v2/round_2/parts/night_all_rows.parquet"]
CODES = ("type", "family", "form", "kind", "field", "concept", "unit", "float_basis", "line", "sec_type", "stockSplitFlag", "revisionFlag", "version", "ocf_how", "reliability", "list", "marketClassCode", "ts_quality")


def main(box, say):
    out = {}
    for p in FILES:
        try:
            q = box.get(p); f = pq.ParquetFile(q); d = {"rows": f.metadata.num_rows, "columns": {n.name: str(n.type) for n in f.schema_arrow}}
            for c in CODES:
                if c in d["columns"]:
                    x = pq.read_table(q, columns=[c])[c]; v = pc.value_counts(x).to_pylist(); d["values_" + c] = sorted(([str(a["values"]), a["counts"]] for a in v), key=lambda z: -z[1])[:25]
            for c in ("date", "available_at", "usable_from", "end", "night", "settlement_date", "settlementDate", "ts"):
                if c in d["columns"]:
                    x = pq.read_table(q, columns=[c])[c]; d["span_" + c] = [str(pc.min(x)), str(pc.max(x)), x.null_count]
            if f.metadata.num_rows and "wave1" not in p:
                d["first"] = {k: str(v)[:80] for k, v in f.read_row_group(0).slice(0, 1).to_pylist()[0].items()}
            out[p] = d; say("read", 1)
        except Exception as e:
            out[p] = type(e).__name__ + str(e)[:200]; say("not read", 1)
    e = pq.read_table(box.get("v11r/stage2/events.parquet"), columns=["type", "family", "reliability", "stage", "ts_quality"], filters=[("available_at", ">=", pd.Timestamp("2023-01-01")), ("available_at", "<=", pd.Timestamp("2025-06-30"))]).to_pandas()
    out["events"] = {"|".join(map(str, k)): int(v) for k, v in e.groupby(["family", "type", "reliability"], dropna=False).size().items()}
    out["events_stage"] = {"|".join(map(str, k)): int(v) for k, v in e.groupby(["type", "stage"], dropna=False).size().items()}
    names = box.api.list_repo_files("Kemo2026/microcap-research-archive", repo_type="dataset")
    out["feature_folders"] = [x for x in names if x.startswith(("feature_gate_v1/", "feature_wave1_v1/", "a115_v1/", "new_model/night_card_v1"))][:300]
    out["sec_time"] = [x for x in names if x.startswith(("full_real/sec_time", "full_real/share_counts", "full_real/stated_counts"))][:80]
    box.put("probe.json", out)
