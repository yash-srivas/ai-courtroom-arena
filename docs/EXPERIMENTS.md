# Experiments & Ablations (`EXPERIMENTS.md`)

All configurations use the **exact same corpus, chunking, and top-k = 5** (measured on Kaggle **Tesla T4**, `float16`).

## 1. Iterative Progression (Run 1 → Run 7)
| Run | Key Changes (Config C) | SciFact Recall@5 (`n=188`) | SQuAD Recall@5 (`n=200`) | SQuAD RAG F1 | Grounded / Halluc. (NLI est.) | Speed (tok/s) |
|---|---|---|---|---|---|---|
| **Run 1** | BM25 + BGE-small RRF (`distilbert` softmax) | 83.3% | 96.0% | 53.4% | 1.8% / 86.5% (`n=163`) | 19.2 |
| **Run 2** | + BGE query prefix + weighted RRF + `[CLS]` margin | 85.8% | 95.0% | 67.3% | 0.0% / 82.9% (`n=70`) | 17.8 |
| **Run 3** | + `ms-marco-MiniLM-L-6-v2` + `roberta-base-squad2` | 89.1% | 97.0% | 85.3% | 0.0% / 48.6% (`n=138`) | 19.0 |
| **Run 4** | Tested `BAAI/bge-reranker-base` (regressed — reverted) | 87.0% | 79.0% | 71.1% | 7.7% / 91.0% (`n=78`) | 19.3 |
| **Run 5** | Reverted to `MiniLM-L-6-v2` (top-40) + `[E#]` strip | 88.8% | **98.5%** | 86.0% | 50.0% / 50.0% (`n=82`) | 19.9 |
| **Run 6** | `MiniLM-L-12-v2` + NLI Gate + `[E1,E4]` fix (`1.5B`) | 89.0% | **98.5%** | **86.3%** | **100.0% / 0.0%** (`n=43`) | 19.3 |
| **Run 7** | `top-80→50` RRF pool + `Qwen2.5-0.5B-Instruct` | **89.4%** (Hit@5: **91.5%**) | **98.5%** | **86.3%** | **100.0% / 0.0%** (`n=3`) | **22.6** |

## 2. Run 7 Per-Retriever Comparison (`A` vs `B` vs `C`)
| Config | Method | SciFact Recall@5 (`n=188`) | SciFact Hit Rate@5 (`n=188`) | SQuAD Recall@5 (`n=200`) | SQuAD RAG F1 |
|---|---|---|---|---|---|
| **A (Baseline)** | `BM25Okapi` | 75.6% | 77.7% | 92.0% | 83.9% |
| **B (Dense)** | `BAAI/bge-small-en-v1.5` (query prefix) + `FAISS IndexFlatIP` | 87.6% | 89.4% | 90.0% | 82.3% |
| **C (Improved)** | Weighted RRF (`1.0:1.5`, top-50) + `MiniLM-L-12-v2` | **89.4%** | **91.5%** | **98.5%** | **86.3%** (Oracle: **92.1%**) |

## 3. SciFact Verdict Abstention Ablation (`n=188` labeled / `300` total, Run 2)
| Setting | Accuracy | Macro-F1 | SUPPORTED F1 | CONTRADICTED F1 | Abstention Share (`300` claims) |
|---|---|---|---|---|---|
| `abstain=True` (threshold `0.5`) | 58.0% | 0.452 | 0.619 | 0.736 | 38.3% |
| `abstain=False` (forced binary) | **73.4%** | **0.732** | **0.755** | 0.709 | 0.0% |

- **Fine-Tuning / LoRA**: **NOT RUN** (see `docs/QUESTIONS.md`).
