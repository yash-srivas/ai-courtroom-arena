# Problem Statement

## Objective
Design, implement, and evaluate an end-to-end **Domain RAG + LLM Assistant** (**AI Courtroom Arena**) that grounds answers and structured reasoning in real scientific and reading-comprehension evidence, while meeting Course N1 KPI targets.

## Core Tasks
1. **Scientific Claim Verification & Courtroom Reasoning (`SciFact`)**:
   - Given a scientific claim, retrieve the top-5 most relevant abstract sentences (`[E1]`..`[E5]`) from the SciFact corpus.
   - Predict a verdict (`SUPPORTED`, `CONTRADICTED`, or `INSUFFICIENT_EVIDENCE` via confidence abstention) using a pretrained NLI cross-encoder.
   - Generate a structured JSON response (`prosecution`, `defence`, `judge_explanation`) using a small instruction-tuned LLM (`Qwen/Qwen2.5-1.5B-Instruct`) conditioned *only* on the retrieved exhibits and decided verdict—never on gold labels.
2. **Open-Domain Extractive Question Answering (`SQuAD v1.1`)**:
   - Retrieve the top-5 paragraphs from the SQuAD v1.1 validation corpus and extract the highest-confidence answer span using a pretrained extractive reader (`distilbert-base-cased-distilled-squad`).

## Target KPIs
| KPI | Target | Status |
|---|---|---|
| Answer F1 (SQuAD v1.1) | >= 80% | NOT RUN |
| Recall@5 (SQuAD & SciFact) | >= 90% | NOT RUN |
| Grounded-answer rate | >= 90% | NOT RUN |
| Hallucination rate | <= 10% | NOT RUN |
| Generation speed | >= 20 tokens/s | NOT RUN |

> **Scope Note:** All heavy model runs are executed in Google Colab or Kaggle (free T4 GPU). Until executed, all KPIs are marked `NOT RUN`.
