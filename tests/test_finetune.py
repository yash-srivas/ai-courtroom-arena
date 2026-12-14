"""Unit tests for LoRA fine-tuning data builders and adapter loading."""

import json
import sys
import types
import pytest

import courtroom as cr
from src import finetune as ft


def _sample_chunks():
    return [
        {"chunk_id": "sf_1_0", "doc_id": "1", "title": "Vitamin D", "text": "Vitamin D increases calcium absorption."},
        {"chunk_id": "sf_2_0", "doc_id": "2", "title": "Caffeine", "text": "Caffeine does not cure insomnia."},
        {"chunk_id": "sf_3_0", "doc_id": "3", "title": "Sleep", "text": "Sleep supports memory consolidation."},
    ]


def _sample_claims():
    return [
        {"claim_id": "c1", "claim": "Vitamin D helps calcium absorption.", "gold_label": "SUPPORTED", "gold_doc_ids": ["1"]},
        {"claim_id": "c2", "claim": "Caffeine cures insomnia.", "gold_label": "CONTRADICTED", "gold_doc_ids": ["2"]},
        {"claim_id": "c3", "claim": "Unlabeled claim.", "gold_label": None, "gold_doc_ids": []},
    ]


def test_build_nli_training_examples():
    """Verify NLI training pairs map SUPPORTED/CONTRADICTED and add neutral negatives."""
    examples = ft.build_nli_training_examples(_sample_claims(), _sample_chunks(), seed=42)
    labels = {ex["label"] for ex in examples}
    assert {"entailment", "contradiction", "neutral"}.issubset(labels)
    assert all(ex["hypothesis"] != "Unlabeled claim." for ex in examples)
    assert ft.build_nli_training_examples([], _sample_chunks()) == []


def test_build_courtroom_sft_examples():
    """Verify SFT examples produce valid grounded JSON targets with [E1] citations."""
    examples = ft.build_courtroom_sft_examples(_sample_claims(), _sample_chunks(), max_examples=10, seed=42)
    assert len(examples) == 2
    for ex in examples:
        assert "SUPPORTED" not in ex["prompt"] or "Verdict: SUPPORTED" in ex["prompt"]
        parsed = json.loads(ex["completion"])
        assert set(parsed.keys()) == {"prosecution", "defence", "judge_explanation"}
        assert "[E1]" in parsed["judge_explanation"]
        assert (
            parsed["prosecution"] == "No exhibit supports this side."
            or parsed["defence"] == "No exhibit supports this side."
        )


def test_maybe_load_peft_adapter_fallback_and_load(tmp_path, monkeypatch):
    """Verify _maybe_load_peft_adapter skips missing paths and loads existing adapters."""
    sentinel = object()
    assert cr._maybe_load_peft_adapter(sentinel, None) is sentinel
    assert cr._maybe_load_peft_adapter(sentinel, str(tmp_path / "missing")) is sentinel

    adapter_dir = tmp_path / "lora_adapter"
    adapter_dir.mkdir()
    called = {}

    class FakePeftModel:
        @staticmethod
        def from_pretrained(model, path):
            called["model"] = model
            called["path"] = path
            return "wrapped_peft_model"

    fake_peft = types.SimpleNamespace(PeftModel=FakePeftModel)
    monkeypatch.setitem(sys.modules, "peft", fake_peft)

    out = cr._maybe_load_peft_adapter(sentinel, str(adapter_dir))
    assert out == "wrapped_peft_model"
    assert called["model"] is sentinel
    assert called["path"] == str(adapter_dir)


def test_finetune_rejects_empty_examples():
    """Ensure both LoRA trainers fail fast on empty training data."""
    with pytest.raises(ValueError, match="must not be empty"):
        ft.finetune_nli_lora([])
    with pytest.raises(ValueError, match="must not be empty"):
        ft.finetune_llm_lora([])
