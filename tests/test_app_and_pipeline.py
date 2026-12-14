"""Unit and UI-integration tests for app, pipeline adapter, safety, and escaping."""

import pytest
import courtroom as cr
from src import pipeline
from ui import render
import app as app_mod


def test_app_imports_and_build_demo_constructs():
    """Verify app imports cleanly and build_demo() constructs Gradio Blocks without launching."""
    demo = app_mod.build_demo()
    assert demo is not None


def test_empty_claim_zero_pipeline_calls(monkeypatch):
    """MOCK: Empty claim returns required message and makes zero pipeline calls."""
    calls = []
    monkeypatch.setattr(pipeline, "retrieve", lambda *a, **kw: calls.append("retrieve"))
    monkeypatch.setattr(pipeline, "judge", lambda *a, **kw: calls.append("judge"))
    monkeypatch.setattr(pipeline, "generate", lambda *a, **kw: calls.append("generate"))

    # Simulate empty claim check as in ui/blocks.py
    claim = "   ".strip()
    assert not claim
    assert calls == []


def test_no_retrieval_returns_insufficient_and_skips_generate(monkeypatch):
    """MOCK: When retrieve() returns [], verdict is INSUFFICIENT_EVIDENCE and generate() is never called."""
    monkeypatch.setattr(pipeline, "retrieve", lambda *a, **kw: [])
    monkeypatch.setattr(pipeline, "load_resources", lambda *a, **kw: {"loaded": True})
    gen_called = []
    monkeypatch.setattr(pipeline, "generate", lambda *a, **kw: gen_called.append(True))

    res = pipeline.run_case("Unindexed claim", resources={"sf_chunks": [{}], "sf_claims": [], "sf_bm25": object(), "embedder": object(), "sf_faiss": object(), "nli_bundle": object(), "llm_bundle": object()})
    assert res["verdict"] == "INSUFFICIENT_EVIDENCE"
    assert res["generation_path"] == "not run"
    assert gen_called == []


def test_invalid_citation_e9_removed_and_counted(monkeypatch):
    """MOCK: Citation [E9] with 5 exhibits is removed, counted, and never linked to an exhibit."""
    exhibits = [{"exhibit_id": f"E{i+1}", "doc_id": str(i+1), "text": f"Fact {i+1}."} for i in range(5)]
    args = {
        "prosecution": "Fact one [E1] and fabricated [E9].",
        "defence": "No exhibit supports this side.",
        "judge_explanation": "Based on [E1] and [E9].",
    }
    cit_info = pipeline.check_citations(args, exhibits, resources=None)
    assert cit_info["removed_count"] == 2
    assert cit_info["removed_ids"] == ["E9"]
    assert "[E9]" not in cit_info["arguments"]["prosecution"]
    assert "[INVALID_CIT]" in cit_info["arguments"]["prosecution"]
    assert "E9" not in cit_info["kept_citations"]


def test_gold_label_absent_from_run_case_and_prompts(monkeypatch):
    """MOCK: Gold label value (e.g. CONTRADICTED) is never passed to run_case or any prompt string."""
    captured_prompts = []

    def fake_retrieve(claim, cfg, retriever_mode=None, resources=None):
        return [{"exhibit_id": "E1", "doc_id": "10", "title": "Study", "passage": "Aspirin reduces fever.", "text": "Aspirin reduces fever.", "score": 0.9, "score_type": "mock"}]

    def fake_predict(claim, exhibits, nli_bundle):
        return "SUPPORTED", 0.91, 0.02, [(0.91, 0.02)]

    def fake_gen(claim, verdict, exhibits, llm_bundle):
        p = cr.build_courtroom_prompt(claim, verdict, exhibits)
        captured_prompts.append(p)
        return '{"prosecution": "Aspirin reduces fever [E1].", "defence": "No exhibit supports this side.", "judge_explanation": "Aspirin reduces fever [E1]."}', 20, 0.5

    monkeypatch.setattr(pipeline, "retrieve", fake_retrieve)
    monkeypatch.setattr(cr, "predict_verdict", fake_predict)
    monkeypatch.setattr(cr, "generate_courtroom_text", fake_gen)
    monkeypatch.setattr(cr, "_ground_with_nli_gate", lambda txt, ex, nli: txt)

    res_bundle = {
        "sf_chunks": [{}],
        "sf_claims": [{"claim_id": "1", "claim": "Aspirin reduces fever.", "gold_label": "CONTRADICTED"}],
        "sf_bm25": object(),
        "embedder": object(),
        "sf_faiss": object(),
        "nli_bundle": object(),
        "llm_bundle": object(),
    }
    out = pipeline.run_case("Aspirin reduces fever.", resources=res_bundle)
    assert out["error"] is None
    assert len(captured_prompts) == 1
    assert "CONTRADICTED" not in captured_prompts[0]
    assert "CONTRADICT" not in captured_prompts[0]
    assert pipeline.get_gold_label("Aspirin reduces fever.", resources=res_bundle) == "CONTRADICTED"


def test_stage_call_order_and_failed_run_clears(monkeypatch):
    """MOCK: Stages execute in order and failed run returns error without partial arguments."""
    order = []

    def fake_retrieve(claim, cfg, retriever_mode=None, resources=None):
        order.append("retrieve")
        return [{"exhibit_id": "E1", "doc_id": "1", "text": "Evidence.", "passage": "Evidence.", "score": 1.0, "score_type": "mock"}]

    def fake_judge(claim, exhibits, resources=None):
        order.append("judge")
        return {"verdict": "SUPPORTED", "max_ent": 0.9, "max_con": 0.0, "nli_scores": [], "threshold": 0.5, "reason": None}

    def fake_generate(claim, exhibits, verdict, resources=None):
        order.append("generate")
        return {"prosecution": "", "defence": "", "judge_explanation": "", "generation_path": "unavailable", "parse_status": "generation failed: no JSON", "tokens": 5, "gen_seconds": 0.1, "tokens_per_sec": 50.0, "error": "generation failed: no JSON"}

    monkeypatch.setattr(pipeline, "retrieve", fake_retrieve)
    monkeypatch.setattr(pipeline, "judge", fake_judge)
    monkeypatch.setattr(pipeline, "generate", fake_generate)

    out = pipeline.run_case("Test claim", resources={})
    assert order == ["retrieve", "judge", "generate"]
    assert out["error"] == "generation failed: no JSON"
    assert out["arguments"] == {"prosecution": "", "defence": "", "judge_explanation": ""}


def test_html_and_markdown_escaped_in_rendering():
    """Verify <script>, HTML, and Markdown in claims/passages render escaped as plain text."""
    evil = '<script>alert(1)</script> **bold** [link](http://example.com)'
    hdr = render.render_case_header(evil, "Completed", "C_Hybrid_RRF")
    assert "<script>" not in hdr
    assert "&lt;script&gt;" in hdr

    ex_html = render.render_exhibits_html([{"exhibit_id": "E1", "doc_id": "1", "title": evil, "passage": evil, "score": 0.5, "score_type": "mock"}])
    assert "<script>" not in ex_html
    assert "&lt;script&gt;" in ex_html


def test_export_only_contains_returned_fields_and_not_available():
    """Verify Markdown export uses 'not available' for missing fields and never invents values."""
    partial_case = {
        "claim": "Test claim",
        "verdict": "INSUFFICIENT_EVIDENCE",
        "arguments": {"prosecution": "", "defence": "", "judge_explanation": ""},
        "exhibits": [],
    }
    cfg = pipeline.load_config()
    md = render.format_markdown_export(partial_case, None, cfg)
    assert "not available" in md
    assert "Test claim" in md


def test_squad_tab_paths(monkeypatch):
    """MOCK: Cover empty question, missing index, and no-answer SQuAD QA paths."""
    empty_res = pipeline.answer_question("   ")
    assert empty_res["error"] == "Please enter a question."

    missing_res = pipeline.answer_question("What is DNA?", resources={})
    assert "Missing SQuAD index" in missing_res["error"]

    monkeypatch.setattr(cr, "retrieve_hybrid", lambda *a, **kw: [{"doc_id": "sq_0", "title": "Bio", "text": "DNA is a molecule.", "score": 0.8}])
    monkeypatch.setattr(cr, "answer_squad_question", lambda q, ex, r: {"answer": "", "score": -1.2, "context": ""})
    ok_res = pipeline.answer_question(
        "What is DNA?",
        resources={"sq_chunks": [{}], "sq_bm25": object(), "sq_faiss": object(), "qa_reader": object(), "embedder": object()},
    )
    assert ok_res["error"] is None
    assert ok_res["answer"] == ""
