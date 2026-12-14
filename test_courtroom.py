import pytest
import courtroom as cr


def test_stable_scifact_chunk_ids():
    """Verify SciFact chunking produces deterministic chunk IDs and prepends titles."""
    fake_corpus = [{"doc_id": 101, "title": "Aspirin Study", "abstract": ["Sentence one.", "Sentence two."]}]
    c1 = cr.build_scifact_chunks(fake_corpus)
    c2 = cr.build_scifact_chunks(fake_corpus)
    assert c1 == c2
    assert [x["chunk_id"] for x in c1] == ["sf_101_0", "sf_101_1"]
    assert c1[0]["text"] == "Aspirin Study. Sentence one."


def test_different_claims_retrieve_different_passages():
    """MOCK: Verify RRF ranks distinct passages highest for different queries."""
    passages = [
        {"chunk_id": "sf_1_0", "doc_id": "1", "title": "Heart", "text": "Aspirin reduces heart attack risk."},
        {"chunk_id": "sf_2_0", "doc_id": "2", "title": "Sleep", "text": "Sleep deprivation impairs memory."},
    ]
    # MOCK: simple lexical overlap scorer standing in for BM25/dense in local CPU-only test
    def mock_retrieve(query):
        q_toks = set(cr.tokenize_simple(query))
        bm25_fake = sorted(passages, key=lambda p: len(q_toks & set(cr.tokenize_simple(p["text"]))), reverse=True)
        dense_fake = list(bm25_fake)
        return cr.reciprocal_rank_fusion(bm25_fake, dense_fake, top_k=2)

    hits_a = mock_retrieve("aspirin heart")
    hits_b = mock_retrieve("sleep memory")
    assert hits_a[0]["chunk_id"] == "sf_1_0"
    assert hits_b[0]["chunk_id"] == "sf_2_0"


def test_gold_label_never_in_prompt():
    """Ensure gold label strings are never injected into the LLM prompt."""
    exhibits = [{"doc_id": "1", "text": "Vitamin D supports bone health."}]
    prompt = cr.build_courtroom_prompt("Vitamin D helps bones.", "INSUFFICIENT_EVIDENCE", exhibits)
    assert "GOLD_SECRET_LABEL" not in prompt
    assert "SUPPORTED" not in prompt
    assert "CONTRADICTED" not in prompt


def test_citation_checker_flags_invalid_ids():
    """Ensure citations outside valid exhibit IDs are flagged and replaced."""
    text = "Evidence [E1] supports this, while [E9] is fabricated."
    cleaned, invalid = cr.check_citations(text, {"E1", "E2"})
    assert "[E1]" in cleaned
    assert "[E9]" not in cleaned
    assert "[INVALID_CIT]" in cleaned
    assert invalid == ["E9"]


def test_squad_f1_and_em_known_example():
    """Verify normalized SQuAD F1 and EM on known reference strings."""
    assert cr.compute_em("The quick brown fox!", "quick brown fox") == 1.0
    assert cr.compute_f1("the cat sat", "cat sat on mat") == pytest.approx(2 * (2 / 2) * (2 / 4) / (1 + 0.5))
    assert cr.max_metric_over_golds("42", ["forty two", "42"], cr.compute_f1) == 1.0


def test_malformed_json_handled_explicitly():
    """Ensure malformed LLM output returns an explicit error instead of a fake template."""
    parsed, err = cr.parse_courtroom_json("Here is my answer without JSON.")
    assert parsed is None
    assert err.startswith("generation failed")
    parsed2, err2 = cr.parse_courtroom_json('{"prosecution": "ok", "defence": ""}')
    assert parsed2 is None
    assert "missing required" in err2


def test_empty_retrieval_handled():
    """Ensure empty exhibit lists are handled cleanly in verdict, courtroom, and QA."""
    # MOCK: empty dict passed for nli_bundle/llm_bundle because empty retrieval returns before model calls
    verdict, ent, con, scores = cr.predict_verdict("Some claim", [], nli_bundle={})
    assert verdict == "INSUFFICIENT_EVIDENCE" and ent == 0.0 and con == 0.0 and scores == []
    res = cr.run_courtroom_case("Some claim", [], nli_bundle={}, llm_bundle={})
    assert res["error"] == "No evidence exhibits retrieved."
    qa_res = cr.answer_squad_question("What?", [], qa_reader=None)
    assert qa_res["answer"] == "" and qa_res["score"] == 0.0


@pytest.mark.skip(reason="runs in Colab/Kaggle only (requires downloading pretrained models)")
def test_full_model_pipeline_cloud_only():
    """Integration test for NLI + Qwen + SQuAD reader in Colab/Kaggle."""
    assert False
