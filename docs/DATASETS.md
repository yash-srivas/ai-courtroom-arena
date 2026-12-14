# Dataset Provenance (`DATASETS.md`)

| Dataset | Hugging Face ID | Config / Split Used | Role in Project | Licence | Access Date |
|---|---|---|---|---|---|
| **SciFact** | `allenai/scifact` | `corpus` (`train`), `claims` (`validation`) | Scientific evidence corpus (1 abstract sentence + title = 1 chunk) & claim verification | CC BY-NC 2.0 *(verify on HF dataset card)* | 2026-12-12 (code written; downloaded at runtime in Colab/Kaggle) |
| **SQuAD v1.1** | `rajpurkar/squad` | `validation` (deduplicated paragraphs + 200 sampled questions, `seed=42`) | QA paragraph retrieval corpus & Answer F1 / EM benchmark | CC BY-SA 4.0 *(verify on HF dataset card)* | 2026-12-12 (code written; downloaded at runtime in Colab/Kaggle) |

## Important Notes
- **No manual uploads**: Both datasets are loaded automatically inside Colab/Kaggle via `datasets.load_dataset(...)`.
- **No invented abstention labels**: SciFact does not provide a gold `INSUFFICIENT_EVIDENCE` label for the abstention threshold. Claims without annotated evidence (`evidence_doc_id` empty) are excluded from Recall@5 and labeled accuracy, while `INSUFFICIENT_EVIDENCE` predictions come solely from NLI confidence abstention (`max_entail < 0.5` and `max_contra < 0.5`).
