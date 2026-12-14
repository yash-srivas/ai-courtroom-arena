# Pass 1 Technical Audit (`docs/AUDIT.md`)

**Audit Date:** 2026-12-13  
**Mode:** Pass 1 (Audit Only — no application code modified)  
**Scope:** Repository files, environment, existing tests, pipeline functions, Kaggle result runs (`kaggle_outputs` through `kaggle_outputs_v7`), metrics, dataset splits, licences, targets, and discrepancies.

---

## 17. HEADLINE CHECK (Verified Against Saved Files)

| Metric | Team Report (`docs/REPORT.md` / `docs/EXPERIMENTS.md`) | Saved File Value | Source File | Match Status |
|---|---|---|---|---|
| **SciFact Document Recall@5** | Run 6: `89.0%` (`n=188`); Run 7: `89.4%` (`n=188`) | Run 6: `0.8904255...` (`89.0%`, `n=188`); Run 7: `0.8944148...` (`89.4%`, `n=188`) | [kpis.json (v6)](file:///d:/KLE/DL/kaggle_outputs_v6/results/kpis.json), [kpis.json (v7)](file:///d:/KLE/DL/kaggle_outputs_v7/results/kpis.json) | **MATCH** |
| **SciFact Hit Rate@5** | Run 6: `91.0%`; Run 7: `91.5%` | Run 6: `0.909574...` (`91.0%`, `n=188`); Run 7: `0.914893...` (`91.5%`, `n=188`) | [kpis.json (v6)](file:///d:/KLE/DL/kaggle_outputs_v6/results/kpis.json), [kpis.json (v7)](file:///d:/KLE/DL/kaggle_outputs_v7/results/kpis.json) | **MATCH** |
| **SQuAD Retrieval (Recall@5)** | Run 6 & 7: `98.5%` (`n=200`) | Run 6 & 7: `0.985` (`98.5%`, `n=200`) | [kpis.json (v6)](file:///d:/KLE/DL/kaggle_outputs_v6/results/kpis.json), [kpis.json (v7)](file:///d:/KLE/DL/kaggle_outputs_v7/results/kpis.json) | **MATCH** |
| **SQuAD Answer F1 (RAG / Oracle)** | Run 6 & 7: RAG `86.3%`, Oracle `92.1%` (`n=200`) | Run 6 & 7: `rag_f1 = 0.862683...` (`86.3%`), `oracle_f1 = 0.920717...` (`92.1%`, `n=200`) | [kpis.json (v6)](file:///d:/KLE/DL/kaggle_outputs_v6/results/kpis.json), [kpis.json (v7)](file:///d:/KLE/DL/kaggle_outputs_v7/results/kpis.json) | **MATCH** |
| **Generation Speed (tokens/s)** | Run 6 (`1.5B`): `19.3 tok/s` (`n=10`); Run 7 (`0.5B`): `22.6 tok/s` (`n=10`) | Run 6: `19.3457...` (`19.3`, `n_runs=10`); Run 7: `22.6283...` (`22.6`, `n_runs=10`) | [kpis.json (v6)](file:///d:/KLE/DL/kaggle_outputs_v6/results/kpis.json), [kpis.json (v7)](file:///d:/KLE/DL/kaggle_outputs_v7/results/kpis.json) | **MATCH** |
| **Courtroom Grounding / Hallucination (NLI est.)** | Run 6: `100.0% / 0.0%` (`n=43`); Run 7: `100.0% / 0.0%` (`n=3`) | Run 6: `grounded_rate=1.0, hallucination_rate=0.0, n_sentences=43, n_claims=50`; Run 7: `1.0 / 0.0, n_sentences=3, n_claims=50` | [kpis.json (v6)](file:///d:/KLE/DL/kaggle_outputs_v6/results/kpis.json), [kpis.json (v7)](file:///d:/KLE/DL/kaggle_outputs_v7/results/kpis.json) | **MATCH** |
| **Run 1 & Run 3 Headlines** | `EXPERIMENTS.md` lists Run 1 & Run 3 rows | **No `kpis.json` or result files exist in repo for Run 1 or Run 3** (`kaggle_outputs_v3` has only `.ipynb`) | [EXPERIMENTS.md](file:///d:/KLE/DL/docs/EXPERIMENTS.md), [kaggle_outputs_v3](file:///d:/KLE/DL/kaggle_outputs_v3/n1-courtroom-arena.ipynb) | **UNVERIFIED (no saved result files)** |
| **Run 2 Abstention Ablation (`macro_f1` & `CONTRADICTED F1`)** | `EXPERIMENTS.md` L26-27: `abstain=True`: Acc `58.0%`, Macro-F1 `0.452`, SUP F1 `0.619`, CON F1 `0.736`, Abstain `38.3%`; `abstain=False`: Acc `73.4%`, Macro-F1 `0.732`, SUP F1 `0.755`, CON F1 `0.709` | `kaggle_outputs/results/kpis.json` (`verdicts` & `verdicts_no_abstain`) matches all values (`0.5798`, `0.4516`, `0.6190`, `0.7361`, `0.3833`; `0.7340`, `0.7321`, `0.7547`, `0.7089`) | [kpis.json (Run 2)](file:///d:/KLE/DL/kaggle_outputs/results/kpis.json) | **MATCH** (note: `macro_f1` in `kpis.json` is `f1_score(..., average="macro")` over classes present; `report["macro avg"]["f1-score"]` is lower when `abstain=False` because 3rd label `INSUFFICIENT_EVIDENCE` has `0.0`) |

**Key Headline Caveat:** `docs/REPORT.md` mixes **Run 6** (`Qwen2.5-1.5B-Instruct`, `n=43` sentences, `19.3 tok/s`) and **Run 7** (`Qwen2.5-0.5B-Instruct`, `n=3` sentences, `22.6 tok/s`, `89.4%` SciFact Recall@5) in one KPI table. No single run achieved both `>= 20 tok/s` and `n=43` grounding sentences.

---

## 1. FILE INVENTORY

| Path | Status | Reason |
|---|---|---|
| [courtroom.py](file:///d:/KLE/DL/courtroom.py) | **used** | Core backend (identical to `kaggle_outputs_v7/courtroom.py`, 29,171 bytes). |
| [app.py](file:///d:/KLE/DL/app.py) | **used (outdated)** | Original 2-tab Gradio UI; calls `retrieve_hybrid(..., reranker=None)` (missing `reranker` arg!). |
| [N1_Courtroom_Arena.ipynb](file:///d:/KLE/DL/N1_Courtroom_Arena.ipynb) | **used (contradictory comment)** | 13-cell (1 MD + 12 code) notebook; Cell 5 comment says `Qwen2.5-1.5B-Instruct` while code loads `Qwen/Qwen2.5-0.5B-Instruct`. |
| [test_courtroom.py](file:///d:/KLE/DL/test_courtroom.py) | **used** | Unit tests (7 pass, 1 cloud-only skip). |
| [requirements.txt](file:///d:/KLE/DL/requirements.txt) | **used (unpinned)** | Lists dependencies; only `datasets==3.6.0` is pinned (`gradio` unpinned). |
| [run_kaggle.py](file:///d:/KLE/DL/run_kaggle.py) | **used** | Kaggle dataset/kernel sync helper. |
| [.env](file:///d:/KLE/DL/.env) | **used (sensitive)** | Environment/credentials file (not read or exposed). |
| [README.md](file:///d:/KLE/DL/README.md) | **contradictory** | References `Qwen2.5-1.5B-Instruct` and "12-cell cloud runner" (code uses `0.5B`, 13 cells total). |
| [docs/PROBLEM_STATEMENT.md](file:///d:/KLE/DL/docs/PROBLEM_STATEMENT.md) | **contradictory** | References `Qwen/Qwen2.5-1.5B-Instruct` and `distilbert-base-cased-distilled-squad`; marks all KPIs `NOT RUN`. |
| [docs/PRESENTATION.md](file:///d:/KLE/DL/docs/PRESENTATION.md) | **contradictory** | References `Qwen2.5-1.5B-Instruct` and `distilbert-base-cased-distilled-squad`. |
| [docs/QUESTIONS.md](file:///d:/KLE/DL/docs/QUESTIONS.md) | **contradictory** | References `distilbert-base-cased-distilled-squad` and `Qwen/Qwen2.5-1.5B-Instruct`. |
| [docs/DATASETS.md](file:///d:/KLE/DL/docs/DATASETS.md) | **used** | Dataset provenance notes (marks HF licences as "verify on HF dataset card"). |
| [docs/DATASET_SURVEY.md](file:///d:/KLE/DL/docs/DATASET_SURVEY.md) | **used** | Dataset selection rationale. |
| [docs/LITERATURE_REVIEW.md](file:///d:/KLE/DL/docs/LITERATURE_REVIEW.md) | **contradictory** | References `distilbert-base-cased-distilled-squad` (replaced by `deepset/roberta-base-squad2` in Run 3+). |
| [docs/METRICS.md](file:///d:/KLE/DL/docs/METRICS.md) | **used (minor omission)** | Documents metrics; lists `"no exhibit"` / `"insufficient"` abstention filter whereas `courtroom.py` filters 7 phrases. |
| [docs/EXPERIMENTS.md](file:///d:/KLE/DL/docs/EXPERIMENTS.md) | **used (partial)** | Documents Runs 1–7; Runs 1 and 3 lack saved `kpis.json` files in the repo. |
| [docs/REPORT.md](file:///d:/KLE/DL/docs/REPORT.md) | **used** | Summarizes Runs 6 & 7. |
| `kaggle_outputs/` | **used (Run 2 archive)** | Contains Run 2 `results/kpis.json`, CSVs, `.faiss`/`.pkl` indexes, `courtroom.py`, `n1-courtroom-arena.log`. |
| `kaggle_outputs_v3/` | **unused / incomplete** | Contains only `n1-courtroom-arena.ipynb`; no `results/`. |
| `kaggle_outputs_v4/` | **used (Run 4 archive)** | Contains Run 4 `results/kpis.json`, CSVs, indexes, `courtroom.py`, log. |
| `kaggle_outputs_v5/` | **used (Run 5 archive)** | Contains Run 5 `results/kpis.json`, CSVs, indexes, `courtroom.py`, log. |
| `kaggle_outputs_v6/` | **used (Run 6 archive)** | Contains Run 6 `results/kpis.json`, CSVs, indexes, `courtroom.py`, log. |
| `kaggle_outputs_v7/` | **used (Run 7 archive)** | Contains Run 7 `results/kpis.json`, CSVs, indexes, `courtroom.py`, log. |
| `kaggle_sync/` | **used** | Kaggle CLI staging copies of `app.py`, `courtroom.py`, `N1_Courtroom_Arena.ipynb`, `requirements.txt`, and metadata JSONs. |
| `__pycache__/`, `.pytest_cache/` | **unused (generated)** | Local Python/pytest caches. |

---

## 2. ENVIRONMENT

- **OS:** Windows (local CPU-only workstation)
- **Python:** `3.14.8`
- **GPU:** None (`torch.cuda.is_available() == False`, `device: none`)
- **Installed packages:**
  - `gradio`: `6.33.0` (repo `requirements.txt` has `gradio` **unpinned**)
  - `torch`: `2.15.0`
  - `transformers`: `5.27.0`
  - `sentence-transformers`: `6.3.0`
  - `faiss-cpu`: `1.16.1`
  - `rank_bm25`: **NOT INSTALLED** (`ModuleNotFoundError: No module named 'rank_bm25'`)
  - `scikit-learn`: `1.9.1`, `numpy`: `2.5.3`, `pandas`: `3.0.6`, `pytest`: `9.2.0`

---

## 3. EXISTING TESTS

- **Command:** `python -m pytest test_courtroom.py -v`
- **Result:** `7 passed, 1 skipped, 13 warnings in 0.03s`
  - Passed: `test_stable_scifact_chunk_ids`, `test_different_claims_retrieve_different_passages` (MOCK), `test_gold_label_never_in_prompt`, `test_citation_checker_flags_invalid_ids`, `test_squad_f1_and_em_known_example`, `test_malformed_json_handled_explicitly`, `test_empty_retrieval_handled` (MOCK).
  - Skipped: `test_full_model_pipeline_cloud_only` (`runs in Colab/Kaggle only (requires downloading pretrained models)`).

---

## 4. FUNCTION MAP

| Component | `courtroom.py` Location | `N1_Courtroom_Arena.ipynb` Cell | Notes |
|---|---|---|---|
| **SciFact loading** | `load_scifact_data` (L90-95), `build_scifact_chunks` (L58-71), `parse_scifact_claims` (L74-87) | Cell 3 (L54) | Loads `allenai/scifact` `corpus` (`train`) & `claims` (`validation`), `trust_remote_code=True`. |
| **SQuAD loading** | `load_squad_data` (L114-118), `build_squad_corpus_and_qa` (L98-111) | Cell 3 (L55) | Loads `rajpurkar/squad` `validation`, deduplicates paragraphs, samples `200` with `seed=42`. |
| **BM25** | `build_bm25_index` (L126-130), `retrieve_bm25` (L158-164) | Cell 4 (L76-77, 83-84), Cell 7 (L130), Cell 9 (L158) | `rank_bm25.BM25Okapi` with `tokenize_simple`. |
| **BGE dense retrieval + prefix** | `build_dense_index` (L133-143), `retrieve_dense` (L167-178) | Cell 4 (L78, 85-86), Cell 7 (L131), Cell 9 (L159) | `BAAI/bge-small-en-v1.5`; query prefix: `"Represent this sentence for searching relevant passages: {query}"`. |
| **FAISS build & load** | `build_dense_index` (L141-143) | Cell 4 (L79-80, 89-90) | `faiss.IndexFlatIP`, saved/loaded via `faiss.write_index` / `faiss.read_index`. |
| **RRF fusion & weights** | `reciprocal_rank_fusion` (L181-191) | Called inside `retrieve_hybrid` | `rrf_k=60`, `weights=(1.0, 1.5)` (BM25, Dense). |
| **Cross-encoder reranker** | `load_reranker` (L194-199), `retrieve_hybrid` (L202-211) | Cell 5 (L102), Cell 6, 7, 9 | `cross-encoder/ms-marco-MiniLM-L-12-v2`; candidate pool `top_k=80` each -> RRF `top_k=50` -> rerank `top_k=5`. |
| **NLI verdict & threshold** | `load_nli_model` (L214-224), `score_nli_pairs` (L227-236), `predict_verdict` (L239-254) | Cell 5 (L101), Cell 6, 8 | `cross-encoder/nli-deberta-v3-base`, `threshold=0.5`, `abstain=True`. |
| **Qwen prompt, gen, JSON parse** | `load_llm` (L294-302), `build_courtroom_prompt` (L257-268), `generate_courtroom_text` (L305-318), `parse_courtroom_json` (L271-283) | Cell 5 (L104), Cell 6, 10, 11 | `Qwen/Qwen2.5-0.5B-Instruct`, `sdpa`, `do_sample=False`, `max_new_tokens=140`, `use_cache=True`. |
| **Template fallback** | **Does NOT exist** | N/A | `parse_courtroom_json` explicitly returns `(None, "generation failed: ...")`. |
| **Citation checker** | `check_citations` (L286-291) | Called in `run_courtroom_case` (L362) | Replaces invalid `[E#]` with `"[INVALID_CIT]"`, returns `sorted(set(invalid))` (unique IDs, not total count). |
| **NLI grounding gate** | `_normalize_citation_tags` (L321-324), `_ground_with_nli_gate` (L327-344) | Called in `run_courtroom_case` (L361) | Per sentence (`split_sentences`), skips 7 abstention phrases, checks `score_nli_pairs` >= `0.5`, attaches `[E{best_i+1}]` if missing/unsupported, drops unentailed sentences. |
| **Gold-label lookup** | `app.py` L20 & L29 (`gold_lookup`) | Cell 6 (L119) | Looked up after prediction; never passed to `build_courtroom_prompt` or `run_courtroom_case`. |
| **SQuAD reader & margin** | `load_qa_reader` (L367-374), `_extract_span` (L377-396), `answer_squad_question` (L399-408) | Cell 5 (L103), Cell 9, 10 | `deepset/roberta-base-squad2`; `[CLS]` margin `float(s_log[s] + e_log[e]) - float(s_log[0] + e_log[0])`, max span `30` tokens; no hard no-answer cutoff. |
| **KPI functions** | `eval_scifact_retrieval` (L447-457), `eval_squad_pipeline` (L460-474), `eval_verdicts` (L477-491), `eval_courtroom_grounding` (L499-525), `eval_qa_grounding` (L528-541), `benchmark_speed` (L544-557), `build_kpi_table` (L569-579) | Cells 7–12 | Compute all evaluation metrics and summary table. |
| **Result export** | `write_csv` (L560-566), `kpis.json` in Cell 12 (L201-202) | Cell 10, 12 | Writes `kpis.json`, `retriever_comparison.csv`, `human_review_worksheet.csv`, `error_analysis_template.csv` to `OUT_DIR`. |
| **Gradio launch** | `app.py` `build_demo` (L17-65) | Cell 12 (L208-211) | `demo.launch(share=True, debug=False)` skipped when `KAGGLE_KERNEL_RUN_TYPE == 'Batch'`. |

---

## 5. STAGE AND CACHE BEHAVIOUR

- **Separate stages:** Yes. `retrieve_hybrid`, `predict_verdict`, `generate_courtroom_text`, `parse_courtroom_json`, `_ground_with_nli_gate`, and `check_citations` are all independent functions in `courtroom.py`. `run_courtroom_case` (L347-364) chains verdict -> generation -> parse -> grounding gate -> citation check, and `app.py` calls `retrieve_hybrid` then `run_courtroom_case`.
- **Caching:** `courtroom.py` does NOT cache models or indexes internally; callers pass `sf_bm25`, `embedder`, `sf_faiss`, `nli_bundle`, `llm_bundle`, etc.
- **Double loading in notebook:** On a cold build (when `cache_ok` is False), Cell 4 calls `cr.build_dense_index(sf_chunks)` (L85) and then `cr.build_dense_index(sq_chunks)` (L86), which instantiates `SentenceTransformer('BAAI/bge-small-en-v1.5')` **twice**. On cached reload (L78), it loads `SentenceTransformer` once.

---

## 6. RESULTS INVENTORY

| Folder / File | Timestamp (File mtime) | Top-Level Keys | Classification | Missing / Notes |
|---|---|---|---|---|
| [kaggle_outputs/results/kpis.json](file:///d:/KLE/DL/kaggle_outputs/results/kpis.json) (Run 2) | `2026-12-12 18:39:14` | `kpis`, `scifact`, `squad`, `verdicts`, `verdicts_no_abstain`, `qa_grounding`, `court_grounding`, `speed` | **partial** (standalone JSON) | JSON lacks `generator_model`, `retrieval_config`, `timestamp`; recoverable from folder's `courtroom.py` & `n1-courtroom-arena.log`. |
| [kaggle_outputs_v3/n1-courtroom-arena.ipynb](file:///d:/KLE/DL/kaggle_outputs_v3/n1-courtroom-arena.ipynb) (Run 3) | `2026-12-13 01:45:18` | N/A (no `results/` folder) | **unclear / missing** | No `kpis.json`, CSVs, or log saved. |
| [kaggle_outputs_v4/results/kpis.json](file:///d:/KLE/DL/kaggle_outputs_v4/results/kpis.json) (Run 4) | `2026-12-12 20:54:59` | Same 8 keys | **partial** (standalone JSON) | Metadata recoverable from folder's `courtroom.py` & log. |
| [kaggle_outputs_v5/results/kpis.json](file:///d:/KLE/DL/kaggle_outputs_v5/results/kpis.json) (Run 5) | `2026-12-12 21:52:22` | Same 8 keys | **partial** (standalone JSON) | Metadata recoverable from folder's `courtroom.py` & log. |
| [kaggle_outputs_v6/results/kpis.json](file:///d:/KLE/DL/kaggle_outputs_v6/results/kpis.json) (Run 6) | `2026-12-12 21:52:22` | Same 8 keys | **partial** (standalone JSON) | Metadata recoverable from folder's `courtroom.py` & log. |
| [kaggle_outputs_v7/results/kpis.json](file:///d:/KLE/DL/kaggle_outputs_v7/results/kpis.json) (Run 7) | `2026-12-12 22:29:11` | Same 8 keys | **partial** (standalone JSON) | Metadata recoverable from folder's `courtroom.py` & log. |

*(Each valid `results/` folder also contains `retriever_comparison.csv`, `human_review_worksheet.csv` [all with 0 filled `human_label` entries], and `error_analysis_template.csv`.)*

---

## 7. PER-RUN FACTS

| Run (Folder) | Generator Model (from folder `courtroom.py`/log) | Retrieval Config (C) | SciFact Recall@5 (`n=188`) | SciFact Hit@5 (`n=188`) | SQuAD Recall@5 / RAG F1 (`n=200`) | Court Grounding / Halluc. (`n_claims=50`) | Speed (`n_runs=10`) | LLM / Template / Format Failure Counts |
|---|---|---|---|---|---|---|---|---|
| **Run 1** | *No files* | *No files* | *Not in files* | *Not in files* | *Not in files* | *Not in files* | *Not in files* | Cannot determine from saved outputs |
| **Run 2** (`kaggle_outputs`) | `Qwen/Qwen2.5-1.5B-Instruct` | BM25+BGE RRF (`50->5`), no reranker | `85.8%` | `87.8%` | `95.0%` / `67.3%` (`distilbert`) | `0.0%` / `82.9%` (`n_sentences=70`) | `17.8 tok/s` | Cannot determine from saved outputs (0 template; no fallback exists) |
| **Run 3** (`kaggle_outputs_v3`) | *No results* | *No results* | *Not in files* | *Not in files* | *Not in files* | *Not in files* | *Not in files* | Cannot determine from saved outputs |
| **Run 4** (`kaggle_outputs_v4`) | `Qwen/Qwen2.5-1.5B-Instruct` | RRF (`50->40`) + `bge-reranker-base` | `87.0%` | `88.8%` | `79.0%` / `71.1%` (`roberta-squad2`) | `7.7%` / `91.0%` (`n_sentences=78`) | `19.3 tok/s` | Cannot determine from saved outputs |
| **Run 5** (`kaggle_outputs_v5`) | `Qwen/Qwen2.5-1.5B-Instruct` | RRF (`50->40`) + `MiniLM-L-6-v2` | `88.8%` | `91.0%` | `98.5%` / `86.0%` (`roberta-squad2`) | `50.0%` / `50.0%` (`n_sentences=82`) | `19.9 tok/s` | Cannot determine from saved outputs |
| **Run 6** (`kaggle_outputs_v6`) | `Qwen/Qwen2.5-1.5B-Instruct` | RRF (`50->40`) + `MiniLM-L-12-v2` | `89.0%` | `91.0%` | `98.5%` / `86.3%` (`roberta-squad2`) | `100.0%` / `0.0%` (`n_sentences=43`) | `19.3 tok/s` | Cannot determine from saved outputs |
| **Run 7** (`kaggle_outputs_v7`) | `Qwen/Qwen2.5-0.5B-Instruct` | RRF (`80->50`) + `MiniLM-L-12-v2` | `89.4%` | `91.5%` | `98.5%` / `86.3%` (`roberta-squad2`) | `100.0%` / `0.0%` (`n_sentences=3`) | `22.6 tok/s` | Cannot determine from saved outputs |

---

## 8. METRIC CODE REVIEW

- **SciFact Retrieval (`eval_scifact_retrieval`, `courtroom.py` L447-457):**
  - **Unit:** Document (`doc_id` set of top-5 retrieved chunks).
  - **Eligibility / Exclusion:** `annotated = [c for c in claims if c["gold_doc_ids"]]` — excludes the `112` claims with empty `gold_doc_ids`.
  - **Denominator:** `n = 188` annotated claims.
  - **Aggregation:** Per-claim unweighted mean (`sum(recalls) / len(recalls)` and `sum(hits) / len(hits)`).
  - **Field names:** `recall_at_5` (`|ret_docs & gold_docs| / |gold_docs|`) and `hit_rate_at_5` (`1.0 if (ret_docs & gold_docs) else 0.0`).
- **SQuAD Retrieval (`eval_squad_pipeline`, `courtroom.py` L460-474):**
  - **Unit:** Paragraph (`chunk_id` / `doc_id`, deduplicated).
  - **Denominator:** `n = 200` sampled questions.
  - **Field name:** `recall_at_5` (`1.0 if item["gold_doc_id"] in ret_ids else 0.0`, which equals Hit Rate@5 since each question has 1 gold paragraph).

---

## 9. SCIFACT SPLIT AND COUNTS

- **Split loaded:** `allenai/scifact`, config `claims`, `split="validation"` (`courtroom.py` L94).
- **450 vs. 300 resolution:** The Hugging Face `allenai/scifact` dataset card lists `validation: 450` examples (`test: 300`). In the HF dataset format, each row is a `(claim, evidence_doc_id)` pair; claims with multiple evidence documents appear on multiple rows. `parse_scifact_claims` (`courtroom.py` L74-87) groups rows by `id`, producing **300 unique validation claims** (confirmed in all Kaggle logs: `SciFact chunks: 45952 | claims: 300`).
- **Label counts (from logs):** `SUPPORTED: 124`, `CONTRADICTED: 64`, `None: 112` (`n_labeled = 188`, `n_total = 300`).
- **No-evidence claims:** The dataset does **not** label the 112 unannotated claims as `INSUFFICIENT_EVIDENCE` (`evidence_label` is empty). `parse_scifact_claims` leaves `gold_label = None`.

---

## 10. SQUAD

- **Answer F1 model:** `deepset/roberta-base-squad2` (Runs 3–7; `distilbert-base-cased-distilled-squad` in Run 2). **Qwen is not involved.**
- **SQuAD retrieval metric:** Fraction of `200` questions whose single `gold_doc_id` paragraph appears in top-5 retrieved paragraphs (`recall_at_5`).
- **Oracle setting:** `eval_squad_pipeline` L468 passes `[chunks_by_id[item["gold_doc_id"]]]` directly to `answer_squad_question` (bypassing retrieval).
- **Split & sampling:** `rajpurkar/squad` (`SQuAD v1.1`), `split="validation"`, `2,067` unique paragraphs, `200` questions sampled via `random.Random(42).sample(qa_items, 200)`.

---

## 11. READER OVERLAP

- Opened `https://huggingface.co/deepset/roberta-base-squad2/raw/main/README.md` (checked 2026-12-13).
- Card states: `Training data: SQuAD 2.0`, `Eval data: SQuAD 2.0`, and reports `squad` `validation` metrics (EM `85.289`, F1 `91.841`), without explicitly specifying whether validation items were excluded from training.
- Because SQuAD 2.0 includes SQuAD 1.1 questions and the exact training-split boundary is not stated in the card, **overlap not verified**; the QA evaluation cannot be claimed clean.

---

## 12. DEVELOPMENT-SET REUSE

- **Documented:** Runs 1–7 all evaluated on the same `allenai/scifact` `validation` split (`n=300` / `n=188`) and `rajpurkar/squad` `validation` `seed=42` (`n=200`). `docs/EXPERIMENTS.md` documents iterative design changes (BGE prefix, weighted RRF, reranker swaps, pool size `50->40->80->50`, QA reader swap, Qwen `1.5B->0.5B`) made in response to those validation scores.

---

## 13. TIMING

- **Measurement boundary (`generate_courtroom_text`, `courtroom.py` L313-318):** `t0 = time.perf_counter()` wraps **only** `model.generate(...)` (excludes prompt construction, `apply_chat_template`, tokenization, and `tok.decode`).
- **Aggregation & hardware:** `benchmark_speed` (L544-557) runs 11 claims, drops index 0 (warmup), and takes `statistics.median` of `10` runs (`n_runs=10`). Recorded hardware in all Kaggle logs: `Tesla T4`, `float16`.

---

## 14. CONFIG CONSTANTS (`courtroom.py`)

- **Dense embedder:** `BAAI/bge-small-en-v1.5` (L133), query prefix `"Represent this sentence for searching relevant passages: "` (L171), `FAISS IndexFlatIP` normalized (L141)
- **BM25:** `BM25Okapi` with `tokenize_simple` (L128)
- **Candidate pools:** BM25 `top_k=80`, Dense `top_k=80` -> RRF `top_k=50` (L204-206) -> Reranker `top_k=5`
- **RRF:** `rrf_k=60`, `weights=(1.0, 1.5)` (L181)
- **Reranker:** `cross-encoder/ms-marco-MiniLM-L-12-v2` (L194)
- **NLI:** `cross-encoder/nli-deberta-v3-base` (L214), `threshold=0.5`, `abstain=True` (L239)
- **Generator:** `Qwen/Qwen2.5-0.5B-Instruct` (L294), `sdpa`, `do_sample=False`, `max_new_tokens=140` (L305)
- **QA Reader:** `deepset/roberta-base-squad2` (L367), `max_length=512`, `max_span=30` (L391)
- **Seed (SQuAD sample):** `42`, `sample_size=200` (L98, L114)

---

## 15. LICENCES AND SOURCES (Checked 2026-12-13)

| Asset | URL Checked | Licence as Stated | Method |
|---|---|---|---|
| **SciFact (HF)** | `https://huggingface.co/api/datasets/allenai/scifact` | `cc-by-nc-2.0` | HF API + raw README |
| **SciFact (GitHub)** | `https://raw.githubusercontent.com/allenai/scifact/master/LICENSE.md` | Claims: **CC BY 4.0**; Abstracts (S2ORC): **ODC-By 1.0**; Code: **Apache 2.0** | GitHub raw `LICENSE.md` |
| **SQuAD v1.1** | `https://huggingface.co/api/datasets/rajpurkar/squad` | `cc-by-sa-4.0` | HF API + raw README |
| **Qwen2.5-0.5B-Instruct** | `https://huggingface.co/api/models/Qwen/Qwen2.5-0.5B-Instruct` | `apache-2.0` | HF API |
| **Qwen2.5-1.5B-Instruct** | `https://huggingface.co/api/models/Qwen/Qwen2.5-1.5B-Instruct` | `apache-2.0` | HF API |
| **BGE-small-en-v1.5** | `https://huggingface.co/api/models/BAAI/bge-small-en-v1.5` | `mit` | HF API |
| **nli-deberta-v3-base** | `https://huggingface.co/api/models/cross-encoder/nli-deberta-v3-base` | `apache-2.0` | HF API |
| **ms-marco-MiniLM-L-12-v2** | `https://huggingface.co/api/models/cross-encoder/ms-marco-MiniLM-L-12-v2` | `apache-2.0` | HF API |
| **roberta-base-squad2** | `https://huggingface.co/api/models/deepset/roberta-base-squad2` | `cc-by-4.0` | HF API + raw README |
| **rank-bm25** | `https://pypi.org/pypi/rank-bm25/json` | `Apache2.0` | PyPI JSON |
| **faiss** | `https://api.github.com/repos/facebookresearch/faiss` | `MIT` (`faiss-cpu` PyPI JSON has `license: None`) | GitHub API |

---

## 16. TARGET SOURCES

All KPI targets appear in internal project files (`courtroom.py` L572-577, `docs/PROBLEM_STATEMENT.md` L17-21, `docs/REPORT.md` L18-23). No external Course N1 brief file exists in the repository; therefore external brief provenance is **UNCLEAR** (open decision).

- `Answer F1 (SQuAD v1.1) >= 80%`: [PROBLEM_STATEMENT.md L17](file:///d:/KLE/DL/docs/PROBLEM_STATEMENT.md#L17), [courtroom.py L572](file:///d:/KLE/DL/courtroom.py#L572)
- `Recall@5 (SQuAD) >= 90%`: [PROBLEM_STATEMENT.md L18](file:///d:/KLE/DL/docs/PROBLEM_STATEMENT.md#L18), [courtroom.py L573](file:///d:/KLE/DL/courtroom.py#L573)
- `Recall@5 (SciFact) >= 90%`: [PROBLEM_STATEMENT.md L18](file:///d:/KLE/DL/docs/PROBLEM_STATEMENT.md#L18), [courtroom.py L574](file:///d:/KLE/DL/courtroom.py#L574)
- `Grounded-answer rate (NLI est.) >= 90%`: [PROBLEM_STATEMENT.md L19](file:///d:/KLE/DL/docs/PROBLEM_STATEMENT.md#L19), [courtroom.py L575](file:///d:/KLE/DL/courtroom.py#L575)
- `Hallucination rate (NLI est.) <= 10%`: [PROBLEM_STATEMENT.md L20](file:///d:/KLE/DL/docs/PROBLEM_STATEMENT.md#L20), [courtroom.py L576](file:///d:/KLE/DL/courtroom.py#L576)
- `Generation speed >= 20 tokens/s`: [PROBLEM_STATEMENT.md L21](file:///d:/KLE/DL/docs/PROBLEM_STATEMENT.md#L21), [courtroom.py L577](file:///d:/KLE/DL/courtroom.py#L577)

---

## 18. DISCREPANCY LIST

1. **`app.py` missing `reranker` argument:** `app.py` L27 & L42 call `cr.retrieve_hybrid(..., top_k=5)` without `reranker`, whereas `N1_Courtroom_Arena.ipynb` uses `reranker=reranker` (`MiniLM-L-12-v2`). **Proposed action:** Pass `reranker` through `build_demo(...)` / `src/pipeline.py` in Pass 2.
2. **Generator model mismatch (`1.5B` vs `0.5B`):** `courtroom.py` L294 and `N1_Courtroom_Arena.ipynb` Cell 5 L104 load `Qwen/Qwen2.5-0.5B-Instruct` (Run 7, `n=3` grounding sentences), while `README.md`, `docs/PROBLEM_STATEMENT.md`, `docs/PRESENTATION.md`, `docs/QUESTIONS.md`, and Cell 5's comment say `Qwen2.5-1.5B-Instruct`. **Proposed action:** Align docs/configs with `courtroom.py` (`0.5B`) and document the Run 6 (`1.5B`) vs Run 7 (`0.5B`) trade-off honestly.
3. **QA reader mismatch in docs:** `docs/PROBLEM_STATEMENT.md`, `docs/PRESENTATION.md`, `docs/QUESTIONS.md`, `docs/LITERATURE_REVIEW.md` name `distilbert-base-cased-distilled-squad`, whereas `courtroom.py` L367 & `N1_Courtroom_Arena.ipynb` Cell 5 L103 use `deepset/roberta-base-squad2`. **Proposed action:** Update docs in Pass 2.
4. **Notebook cell count & Kaggle platform detection:** `README.md` says "12-cell cloud runner" (notebook has 13 cells: 1 MD + 12 code). Kaggle logs print `Detected platform: colab` because `google.colab` is importable in that environment (`detect_platform` L14-16). **Proposed action:** Document in `README.md` / `docs/AUDIT.md` (do not alter `courtroom.py` without approval).
5. **`kpis.json` standalone schema vs Evidence Locker rules:** `kpis.json` files do not embed `generator_model`, `retrieval_config`, or `timestamp`. **Proposed action:** Decide whether Pass 2 Evidence Locker reads metadata from sibling `n1-courtroom-arena.log` / `courtroom.py` or treats `kpis.json` alone as partial.
6. **`docs/METRICS.md` abstention phrase list:** `METRICS.md` L26 lists 2 phrases (`"no exhibit"`, `"insufficient"`), while `courtroom.py` L512 filters 7 phrases. **Proposed action:** Update `docs/METRICS.md` in Pass 2.
7. **Runs 1 & 3 missing result files:** `docs/EXPERIMENTS.md` reports Runs 1 & 3, but no `kpis.json` exists in the repo for them. **Proposed action:** Note as unverified/archived-missing in `docs/REPORT.md`.

---

## 19. TESTABILITY

- **Can run locally (CPU):** `test_courtroom.py` unit/mock tests (7 passed), UI construction (`build_demo()` with mocks/tiny fixtures), Evidence Locker file parsing, HTML/Markdown escaping checks, `configs/demo.yaml` parity tests.
- **Blocked locally (requires GPU/cloud or missing packages):**
  - `rank_bm25` is not installed locally -> **Fastest fix:** `pip install rank_bm25` (or test with mocks locally).
  - Real end-to-end model inference (Qwen, DeBERTa NLI, BGE, RoBERTa QA) and SciFact/SQuAD dataset downloads -> **Fastest fix:** Run in Google Colab or Kaggle T4 GPU runtime.

---

## Pass 2 Verification (2026-12-13)

### WCAG 2.1 Contrast Ratios (`ui/css.py`)
| Pair | Foreground | Background | Ratio | Threshold |
|---|---|---|---|---|
| Body text on deep navy | `#eef1f7` | `#0f1420` | `16.26:1` | PASS (>= 4.5:1) |
| Secondary text on deep navy | `#c5ccd9` | `#0f1420` | `11.40:1` | PASS (>= 4.5:1) |
| Brass headings/rules on deep navy | `#b8925a` | `#0f1420` | `6.39:1` | PASS (>= 4.5:1 & 3:1) |
| Primary button text on brass | `#0f1420` | `#b8925a` | `6.39:1` | PASS (>= 4.5:1) |
| Exhibit text on parchment | `#1a1d24` | `#f4ead2` | `14.09:1` | PASS (>= 4.5:1) |
| Burgundy accent on parchment | `#8b2e2e` | `#f4ead2` | `6.94:1` | PASS (>= 4.5:1) |
| Defence blue accent on parchment | `#2e4a7a` | `#f4ead2` | `7.38:1` | PASS (>= 4.5:1) |
| White badge text on burgundy | `#ffffff` | `#8b2e2e` | `8.31:1` | PASS (>= 4.5:1) |
| White badge text on defence blue | `#ffffff` | `#2e4a7a` | `8.84:1` | PASS (>= 4.5:1) |
| Card text on panel navy | `#eef1f7` | `#182032` | `14.37:1` | PASS (>= 4.5:1) |
| Gold highlight on panel navy | `#f3c677` | `#182032` | `10.19:1` | PASS (>= 4.5:1) |

### Pass 2 Test Results
- **Command:** `python -m pytest test_courtroom.py tests/ -v`
- **Result:** `18 passed, 1 skipped` (`test_full_model_pipeline_cloud_only` skipped locally; requires Colab/Kaggle GPU).
- **Browser UI checks (keyboard order, 390 px width, screenshots):** `NOT RUN` (no GPU/live model session running locally).
- **Requirements pin:** `gradio` -> `gradio==6.33.0` (verified with `app.build_demo()`).
