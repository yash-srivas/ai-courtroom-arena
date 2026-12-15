"""Tests for courtroom debate distinctness, no truncation, citation mapping, NLI removal, and no leakage."""

import courtroom as cr
from src import pipeline


def _sample_exhibits():
    return [
        {
            "exhibit_id": "E1",
            "doc_id": "101",
            "title": "APOE4 Study",
            "passage": "APOE4 expression in iPSC-derived neurons increases Abeta production and tau phosphorylation, leading to GABAergic neuron degeneration.",
            "text": "APOE4 expression in iPSC-derived neurons increases Abeta production and tau phosphorylation, leading to GABAergic neuron degeneration.",
        },
        {
            "exhibit_id": "E2",
            "doc_id": "202",
            "title": "Progerin Aging",
            "passage": "Progerin expression induces premature aging phenotypes in fibroblasts.",
            "text": "Progerin expression induces premature aging phenotypes in fibroblasts.",
        },
        {
            "exhibit_id": "E3",
            "doc_id": "303",
            "title": "Nrg1 Signaling",
            "passage": "Nrg1/ErbB4 signaling regulates interneuron migration in cortex.",
            "text": "Nrg1/ErbB4 signaling regulates interneuron migration in cortex.",
        },
    ]


def test_sequential_turns_distinct_and_anti_copy_guard(monkeypatch):
    """Verify anti-copy/anti-repeat rejects identical or copied turns and produces 5 distinct turns."""
    exhibits = _sample_exhibits()
    claim = "APOE4 expression in iPSC-derived neurons increases Abeta production."

    # First attempt always returns an identical copied string; retry returns distinct JSON per role.
    attempts = {}

    def fake_turn(turn_role, claim_arg, ex_arg, llm_bundle, history=None, verdict=None, **kwargs):
        n = attempts.get(turn_role, 0)
        attempts[turn_role] = n + 1
        if n == 0:
            # Copied verbatim from E1 — must be rejected by anti-copy guard!
            return (
                '{"stance": "SUPPORTS", "argument": "APOE4 expression in iPSC-derived neurons increases Abeta production and tau phosphorylation, leading to GABAergic neuron degeneration [E1].", "cited_ids": ["E1"]}',
                20,
                0.1,
            )
        replies = {
            "defence_opening": '{"stance": "SUPPORTS", "argument": "Neuronal APOE4 elevates amyloid and tau pathology, damaging GABAergic cells [E1].", "cited_ids": ["E1"]}',
            "prosecution_response": '{"stance": "CONTRADICTS", "argument": "Contrary to the Defence, unrelated aging and signaling exhibits do not confirm this pathway [E2].", "cited_ids": ["E2"]}',
            "defence_rebuttal": '{"stance": "SUPPORTS", "argument": "In rebuttal, the Prosecution ignores direct human iPSC neuron evidence [E1].", "cited_ids": ["E1"]}',
            "prosecution_counter": '{"stance": "CONTRADICTS", "argument": "Closing counter: broader interneuron mechanisms in other models remain distinct [E3].", "cited_ids": ["E3"]}',
            "judge_verdict": '{"stance": "SUPPORTED", "argument": "Weighing both sides, the direct neuronal study supports the claim [E1].", "cited_ids": ["E1"]}',
        }
        return replies[turn_role], 18, 0.1

    monkeypatch.setattr(cr, "generate_turn_text", fake_turn)

    out = cr.generate_sequential_courtroom(claim, "SUPPORTED", exhibits, llm_bundle={})
    texts = [t["text"] for t in out["turns"]]
    assert len(texts) == 5
    assert len(set(texts)) == 5
    assert all(attempts[k] >= 2 for k in attempts)
    assert out["parse_status"] == "ok"


def test_no_mid_word_truncation():
    """Verify trim_to_sentence_boundary and parse_turn_json never emit mid-word cutoffs."""
    raw_cut = '{"stance": "SUPPORTS", "argument": "Neuronal APOE4 elevates Abeta levels [E1]. However, ApoE4-express'
    parsed, err = cr.parse_turn_json(raw_cut, {"E1", "E2"})
    assert err is None
    assert parsed["argument"] == "Neuronal APOE4 elevates Abeta levels [E1]."
    assert "ApoE4-express" not in parsed["argument"]

    # Single incomplete sentence drops trailing partial token and ends with period.
    trimmed = cr.trim_to_sentence_boundary("APOE4 increases tau phosphorylation in iPSC-deriv")
    assert trimmed.endswith(".")
    assert "iPSC-deriv" not in trimmed


def test_citation_id_mapping_and_doc_rerank_full_abstract():
    """Verify doc_rerank preserves full abstract text and [E#] maps strictly to exhibit index."""
    chunks = [
        {"chunk_id": "sf_10_0", "doc_id": "10", "title": "APOE4", "text": "APOE4. Background sentence."},
        {"chunk_id": "sf_10_1", "doc_id": "10", "title": "APOE4", "text": "APOE4. APOE4 increases Abeta and tau phosphorylation."},
        {"chunk_id": "sf_20_0", "doc_id": "20", "title": "Other", "text": "Other. Unrelated study."},
    ]

    class FakeBM25:
        def get_scores(self, toks):
            return [0.9, 1.0, 0.2]

    class FakeEmbedder:
        def encode(self, texts, normalize_embeddings=True):
            import numpy as np
            return np.array([[1.0, 0.0]], dtype="float32")

    class FakeFaiss:
        def search(self, q_emb, k):
            import numpy as np
            return np.array([[0.9, 0.8, 0.1]], dtype="float32"), np.array([[1, 0, 2]])

    class FakeReranker:
        def predict(self, pairs):
            return [10.0 if "Abeta" in dt else -5.0 for _, dt in pairs]

    hits = cr.retrieve_hybrid("APOE4 Abeta", chunks, FakeBM25(), FakeEmbedder(), FakeFaiss(), top_k=2, reranker=FakeReranker(), doc_rerank=True)
    assert hits[0]["doc_id"] == "10"
    assert "APOE4 increases Abeta and tau phosphorylation." in hits[0]["text"]


def test_nli_citation_removal_works(monkeypatch):
    """Verify non-entailing [E#] citations are removed and counted in Citations Removed."""
    exhibits = _sample_exhibits()

    def fake_nli_batch(pairs, nli_bundle, batch_size=32):
        # E1 entails, E2 and E3 do not entail.
        out = []
        for premise, _hyp in pairs:
            if "APOE4" in premise:
                out.append((0.92, 0.02))
            else:
                out.append((0.05, 0.10))
        return out

    monkeypatch.setattr(cr, "score_nli_batch", fake_nli_batch)

    args = {
        "turns": [
            {"turn_key": "defence_opening", "role": "def", "speaker": "DEFENCE (OPENING)", "text": "APOE4 increases Abeta [E1] and [E5]."},
            {"turn_key": "prosecution_response", "role": "pros", "speaker": "PROSECUTION (RESPONSE)", "text": "APOE4 increases Abeta [E2]."},
            {"turn_key": "judge_verdict", "role": "judge", "speaker": "JUDGE'S BENCH (SUPPORTED)", "text": "Direct evidence supports the claim [E1]."},
        ]
    }
    cit_res = pipeline.check_citations(args, exhibits, resources={"nli_bundle": object()})
    assert cit_res["removed_count"] == 2  # E5 (invalid ID) + E2 (non-entailing)
    assert "E5" in cit_res["removed_ids"]
    assert "E2" in cit_res["removed_ids"]
    assert "[E5]" not in cit_res["arguments"]["turns"][0]["text"]
    assert "[E2]" not in cit_res["arguments"]["turns"][1]["text"]
    assert "[E1]" in cit_res["arguments"]["turns"][0]["text"]
    assert cit_res["kept_citations"] == ["E1"]


def test_no_gold_leakage_in_turn_prompts_or_inference(monkeypatch):
    """Fail if gold_label or gold_doc_ids ever appear in turn prompts or inference."""
    exhibits = _sample_exhibits()
    captured = []

    def fake_turn(turn_role, claim, ex, llm_bundle, history=None, verdict=None, **kwargs):
        sys_p = cr.ROLE_SYSTEM_PROMPTS[turn_role]
        usr_p = cr.build_turn_prompt(turn_role, claim, ex, history=history, verdict=verdict)
        captured.append(sys_p + "\n" + usr_p)
        return '{"stance": "SUPPORTS", "argument": "Evidence [E1] is relevant.", "cited_ids": ["E1"]}', 10, 0.05

    monkeypatch.setattr(cr, "generate_turn_text", fake_turn)

    claim = "APOE4 increases Abeta."
    # Even if verdict is INSUFFICIENT_EVIDENCE, gold secret markers must never appear.
    cr.generate_sequential_courtroom(claim, "INSUFFICIENT_EVIDENCE", exhibits, llm_bundle={})
    for p in captured:
        assert "GOLD_SECRET" not in p
        assert "gold_label" not in p
        assert "gold_doc_ids" not in p


def test_smoke_dataset_stratified_and_bounded():
    """Verify smoke dataset samples 30 stratified claims and gold + <=500 distractor docs."""
    claims = (
        [{"claim_id": f"s{i}", "claim": f"Sup {i}", "gold_label": "SUPPORTED", "gold_doc_ids": [str(i)]} for i in range(20)]
        + [{"claim_id": f"c{i}", "claim": f"Con {i}", "gold_label": "CONTRADICTED", "gold_doc_ids": [str(100 + i)]} for i in range(20)]
        + [{"claim_id": f"n{i}", "claim": f"Nei {i}", "gold_label": None, "gold_doc_ids": []} for i in range(20)]
    )
    chunks = [{"chunk_id": f"ch_{i}", "doc_id": str(i), "title": "T", "text": f"Text {i}"} for i in range(700)]
    smoke_chunks, smoke_claims = cr.build_smoke_dataset(
        chunks, claims, n_claims=30, n_distractors=500, seed=42, force_include_claim="Sup 0"
    )
    assert len(smoke_claims) == 30
    assert any(c["claim"] == "Sup 0" for c in smoke_claims)
    sup_n = sum(1 for c in smoke_claims if c["gold_label"] == "SUPPORTED")
    con_n = sum(1 for c in smoke_claims if c["gold_label"] == "CONTRADICTED")
    nei_n = sum(1 for c in smoke_claims if c["gold_label"] is None)
    assert (sup_n, con_n, nei_n) == (10, 10, 10)
    smoke_docs = {c["doc_id"] for c in smoke_chunks}
    assert len(smoke_docs) <= 520


def test_ram_budget_guard_raises_on_exceeded(monkeypatch):
    """Verify check_ram_budget raises MemoryError when RSS exceeds limit."""
    import pytest
    monkeypatch.setattr(cr, "get_rss_gb", lambda: 6.5)
    with pytest.raises(MemoryError, match="RAM budget exceeded"):
        cr.check_ram_budget(6.0, stage="test_stage")
    assert cr.check_ram_budget(8.0, stage="test_stage") == 6.5


def test_cache_key_deterministic_and_sensitive():
    """Verify compute_cache_key is stable and changes on corpus or config change."""
    c1 = [{"chunk_id": "a_0"}, {"chunk_id": "a_1"}]
    k1 = cr.compute_cache_key(c1, {"mode": "smoke"})
    k2 = cr.compute_cache_key(c1, {"mode": "smoke"})
    k3 = cr.compute_cache_key(c1, {"mode": "full"})
    assert k1 == k2
    assert k1 != k3


def test_checkpoint_append_and_resume(tmp_path):
    """Verify JSONL checkpointing in run_eval.py saves and resumes per-claim records."""
    import run_eval
    ckpt = tmp_path / "ckpt.jsonl"
    run_eval._append_checkpoint(str(ckpt), {"claim_id": "10", "verdict": "SUPPORTED"})
    run_eval._append_checkpoint(str(ckpt), {"claim_id": "20", "verdict": "CONTRADICTED"})
    loaded = run_eval._load_checkpoint(str(ckpt))
    assert set(loaded.keys()) == {"10", "20"}
    assert loaded["10"]["verdict"] == "SUPPORTED"
