# Technical Report (`REPORT.md`)

## 1. Methodology
**AI Courtroom Arena** is a modular RAG + NLI + LLM pipeline (`courtroom.py`) with a thin adapter (`src/pipeline.py`), Gradio 6 UI (`app.py`, `ui/`), and cloud runner (`N1_Courtroom_Arena.ipynb`).
- **Datasets:**
  - **SciFact (`allenai/scifact`):** `45,952` sentence chunks (`corpus` `train` split) and `300` unique validation claims (grouped from `450` HF rows: `124` `SUPPORTED`, `64` `CONTRADICTED`, `112` without gold evidence annotation).
  - **SQuAD v1.1 (`rajpurkar/squad`):** `2,067` unique validation paragraphs and `200` sampled questions (`seed=42`).
- **Retrieval (Config C):** BM25 (`BM25Okapi`) + Dense (`BAAI/bge-small-en-v1.5` with BGE query prefix, `FAISS IndexFlatIP`), top-80 each merged via weighted RRF (`k=60`, weights `1.0:1.5`) to top-50, reranked by `cross-encoder/ms-marco-MiniLM-L-12-v2` to top-5.
- **Verdict & Grounding Gate:** `cross-encoder/nli-deberta-v3-base` (threshold `0.5`, `abstain=True`). No template fallback exists in `courtroom.py`; malformed JSON returns an explicit error.
- **Extractive QA:** `deepset/roberta-base-squad2` with `[CLS]`-calibrated logit margin.

## 2. Results by Run (Kaggle Tesla T4, `float16`)
*(Runs differ in generator size and retrieval setup; they are not a controlled comparison and are never merged.)*

| Run | Generator & Retrieval | SciFact Recall@5 (`n=188`) | SciFact Hit@5 (`n=188`) | SQuAD Recall@5 / RAG F1 (`n=200`) | Court Grounding / Halluc. (NLI est.) | Speed (`n=10`) |
|---|---|---|---|---|---|---|
| **Run 2** (`kaggle_outputs`) | `Qwen2.5-1.5B`, RRF (`50->5`), `distilbert` QA | `85.8%` | `87.8%` | `95.0%` / `67.3%` | `0.0%` / `82.9%` (`n=70` sent.) | `17.8 tok/s` |
| **Run 4** (`kaggle_outputs_v4`) | `Qwen2.5-1.5B`, `bge-reranker-base`, `roberta-squad2` | `87.0%` | `88.8%` | `79.0%` / `71.1%` | `7.7%` / `91.0%` (`n=78` sent.) | `19.3 tok/s` |
| **Run 5** (`kaggle_outputs_v5`) | `Qwen2.5-1.5B`, `MiniLM-L-6-v2`, `roberta-squad2` | `88.8%` | `91.0%` | `98.5%` / `86.0%` | `50.0%` / `50.0%` (`n=82` sent.) | `19.9 tok/s` |
| **Run 6** (`kaggle_outputs_v6`) | `Qwen2.5-1.5B`, `MiniLM-L-12-v2` (`50->40`), `roberta-squad2` | `89.0%` | `91.0%` | `98.5%` / `86.3%` | `100.0%` / `0.0%` (`n=43` sent.) | `19.3 tok/s` |
| **Run 7** (`kaggle_outputs_v7`) | `Qwen2.5-0.5B`, `MiniLM-L-12-v2` (`80->50`), `roberta-squad2` | **89.4%** | **91.5%** | **98.5%** / **86.3%** | `100.0%` / `0.0%` (`n=3` sent.) | **22.6 tok/s** |

*(Runs 1 and 3 from `docs/EXPERIMENTS.md` have no saved `kpis.json` files in the repository.)*

## 3. Trade-offs & Caveats
1. **Development-set reuse (optimistic):** Runs 1–7 tuned architecture, rerankers, pool sizes, and generator size on the same SciFact validation claims and SQuAD `seed=42` sample.
2. **Speed vs. generation yield (Run 6 vs. Run 7):** `Qwen2.5-0.5B-Instruct` reached `22.6 tok/s` (`n=10`, small sample; `model.generate()` only), but yielded only `n=3` non-abstaining sentences across 50 claims, whereas `Qwen2.5-1.5B-Instruct` yielded `n=43` at `19.3 tok/s`.
3. **Automated NLI grounding & human review:** Grounding uses `nli-deberta-v3-base` (same model family as verdicts). `human_review_worksheet.csv` has 0 filled human labels (`NOT RUN`).
4. **SQuAD reader overlap:** `deepset/roberta-base-squad2` was trained on SQuAD 2.0 (which includes SQuAD 1.1 questions); overlap with the 200 validation questions is **not verified**.
5. **Other NOT RUN items:** LoRA/fine-tuning, no-citation ablation, manual grounding check.
