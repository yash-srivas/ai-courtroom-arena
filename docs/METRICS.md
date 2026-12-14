# Evaluation Metrics (`METRICS.md`)

## 1. Retrieval Metrics (Top-5)
- **SQuAD Retrieval (`recall_at_5` in `eval_squad_pipeline`):** Paragraph-level hit rate over `n = 200` sampled SQuAD v1.1 validation questions (`seed=42`). Unit = deduplicated paragraph (`chunk_id`). Value = `1.0` if the single `gold_doc_id` is in the top-5 retrieved paragraphs, else `0.0`.
- **SciFact Document Recall@5 (`recall_at_5` in `eval_scifact_retrieval`):**
  - **Unit:** Document (`doc_id` set of top-5 retrieved chunks).
  - **Eligibility / Exclusion:** Computed only on claims with non-empty `gold_doc_ids` (`n = 188`); the `112` validation claims without gold evidence annotations are excluded.
  - **Aggregation:** Per-claim unweighted mean of `|RetrievedDocs_5 ∩ GoldDocs| / |GoldDocs|`.
- **SciFact Hit Rate@5 (`hit_rate_at_5` in `eval_scifact_retrieval`):**
  - **Unit:** Claim (`n = 188` annotated claims). Fraction where `|RetrievedDocs_5 ∩ GoldDocs| >= 1`. Reported separately and **never** called `Recall@5`.

## 2. SQuAD Question Answering Metrics
- **Normalized Exact Match (EM)** and **Token-level F1:** Standard SQuAD v1.1 normalization (lowercase, strip punctuation, remove `a/an/the`, collapse whitespace), taking the max over all gold reference answers (`deepset/roberta-base-squad2` in Runs 3–7; `distilbert-base-cased-distilled-squad` in Run 2).
- **RAG vs. Oracle:** **RAG** runs on top-5 retrieved paragraphs using `[CLS]`-calibrated logit margin; **Oracle** runs directly on the gold paragraph.

## 3. SciFact Verdict Metrics
- **Accuracy, Macro-F1, Per-class Precision/Recall/F1, Confusion Matrix, Abstention Share:** Evaluated on `n = 188` labeled claims (`124` `SUPPORTED`, `64` `CONTRADICTED`); `abstention_rate` is computed over all `300` validation claims.
- **Ablation (`abstain=False`):** Forces binary `SUPPORTED` / `CONTRADICTED`. Note: `macro_f1` in `kpis.json` is `f1_score(..., average="macro")` over classes present in `y_true`/`y_pred`, whereas `report["macro avg"]["f1-score"]` averages over all 3 labels including `INSUFFICIENT_EVIDENCE` (`0.0`).

## 4. Automated NLI Grounding & Hallucination Estimates
*(Automated NLI estimates using `cross-encoder/nli-deberta-v3-base` — the same model family that produces verdicts, not an independent check or human review.)*
- **QA Grounded-Answer Rate (`eval_qa_grounding`):** Denominator = `n = 200` SQuAD questions.
- **Courtroom Grounded-Answer & Hallucination Rates (`eval_courtroom_grounding`, 50 SciFact claims):**
  - Splits `prosecution`, `defence`, `judge_explanation` via `split_sentences`.
  - Excludes sentences containing any of the 7 abstention phrases in `courtroom.py` L512: `"no exhibit"`, `"insufficient"`, `"do not provide"`, `"do not support"`, `"none of the exhibits"`, `"do not specifically"`, `"difficult to determine"`.
  - **Denominator:** `n_sentences` (total non-abstaining sentences across non-error cases).
  - **Grounded:** Has valid `[E#]` AND NLI entailment `>= 0.5` from at least one cited exhibit.
  - **Hallucinated:** NLI entailment `< 0.5` from all 5 retrieved exhibits.
  - `human_review_worksheet.csv` has 0 filled human labels (`NOT RUN`).

## 5. Speed Benchmark & Timing Boundary
- **Generation Speed (`benchmark_speed`):** `generated_tokens / generation_seconds` where `generation_seconds` wraps **only** `model.generate(...)` (excludes prompt formatting, tokenization, and `decode`). Batch size 1, 1 warmup run excluded, median of `n = 10` runs on Kaggle `Tesla T4` (`float16`).
- **Retrieval Latency (`median_retrieval_ms`):** Median `retrieve_fn` wall time in ms over the same 10 runs.
