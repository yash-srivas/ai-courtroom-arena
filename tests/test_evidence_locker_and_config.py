"""Tests for Evidence Locker validation, separation of metrics, and config parity."""

import json
import re
from src import pipeline
from ui import results_locker


def test_configs_demo_yaml_matches_courtroom_constants():
    """Verify configs/demo.yaml exactly matches constants in courtroom.py."""
    cfg = pipeline.load_config("configs/demo.yaml")
    txt = open("courtroom.py", encoding="utf-8").read()

    assert cfg["retrieval"]["dense_model"] in txt
    assert cfg["retrieval"]["reranker_model"] in txt
    assert cfg["nli"]["model"] in txt
    assert cfg["generator"]["model"] in txt
    assert cfg["qa_reader"]["model"] in txt

    assert f"top_k={cfg['retrieval']['bm25_pool_k']}" in txt
    assert f"top_k={cfg['retrieval']['rrf_pool_k']}" in txt
    assert f"rrf_k={cfg['retrieval']['rrf_k']}" in txt
    assert f"threshold={cfg['nli']['threshold']}" in txt
    assert f"max_new_tokens={cfg['generator']['max_new_tokens']}" in txt
    assert f"sample_size={cfg['corpus']['squad_sample_size']}, seed={cfg['corpus']['seed']}" in txt


def test_evidence_locker_scans_real_runs_and_rejects_partial(tmp_path):
    """Verify Evidence Locker loads real runs, rejects partial files, and handles empty dir."""
    # Empty dir -> "No results found. Run the evaluation notebook first."
    valid_empty, invalid_empty = results_locker.scan_results([str(tmp_path)])
    assert valid_empty == []
    html_empty = results_locker.render_locker_html(None, valid_empty, invalid_empty)
    assert "No results found. Run the evaluation notebook first." in html_empty

    # Partial file without sibling metadata -> rejected
    p_dir = tmp_path / "partial_run"
    p_dir.mkdir()
    (p_dir / "kpis.json").write_text(json.dumps({"scifact": {}}), encoding="utf-8")
    v_p, inv_p = results_locker.scan_results([str(p_dir)])
    assert v_p == []
    assert len(inv_p) == 1
    assert inv_p[0]["status"] == "partial"

    # Real repo runs: v6 and v7 are kept separate, v3 is rejected as partial
    cfg = pipeline.load_config()
    valid, invalid = results_locker.scan_results(cfg["ui"]["results_dirs"])
    paths = [r["path"] for r in valid]
    assert any("kaggle_outputs_v6" in p for p in paths)
    assert any("kaggle_outputs_v7" in p for p in paths)
    assert any("kaggle_outputs_v3" in x["path"] for x in invalid)

    # Check KPI rows keep Recall@5 and Hit Rate@5 separate and flag n < 30 as small sample
    v7 = next(r for r in valid if "kaggle_outputs_v7" in r["path"])
    rows = results_locker.build_kpi_rows(v7)
    metric_names = [r[0] for r in rows]
    assert "Document Recall@5 (SciFact)" in metric_names
    assert "Hit Rate@5 (SciFact, secondary)" in metric_names
    ground_row = next(r for r in rows if r[0].startswith("Grounding"))
    assert "small sample" in ground_row[4]
    assert "UNCLEAR" in ground_row[5]

    # Missing key -> "not in file"
    v7_missing = {**v7, "data": {**v7["data"], "speed": {}}}
    rows_m = results_locker.build_kpi_rows(v7_missing)
    speed_row = next(r for r in rows_m if r[0].startswith("Generation speed"))
    assert speed_row[2] == "not in file"
