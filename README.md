# AI Courtroom Arena (Course N1: Domain RAG + LLM Assistant)

An educational Retrieval-Augmented Generation (RAG), NLI fact-checking, and extractive QA application over **NASA Science (Solar System)** (in `N1_Courtroom_Arena.ipynb`) as well as **SciFact** and **SQuAD v1.1**.

> **Disclaimer:** Educational project. Not medical, legal or professional advice.

---

## Launch Steps (Colab & Kaggle)

All model inference runs in **Google Colab** or **Kaggle Notebooks** (GPU T4), never on a CPU-only laptop.

### Google Colab
1. Open Google Colab → **Runtime → Change runtime type → GPU** (e.g., T4).
2. Run the setup cells in `N1_Courtroom_Arena.ipynb` in order:
   - **Cell 1:** Platform check, optional Google Drive mount (`USE_DRIVE`), GPU/RAM check (`env_info`).
   - **Cell 2:** Install `requirements.txt` dependencies.
   - **Cell 3:** Load SciFact (`300` unique validation claims, `45,952` chunks) and SQuAD v1.1 (`2,067` paragraphs, `200` sampled questions, `seed=42`).
   - **Cell 4:** Build or reload cached BM25 and FAISS indexes.
   - **Cell 5:** Load NLI (`cross-encoder/nli-deberta-v3-small`), dense encoder (`sentence-transformers/all-MiniLM-L6-v2`), reranker (`cross-encoder/ms-marco-MiniLM-L-12-v2`), QA reader (`deepset/roberta-base-squad2`), and generator (`Qwen/Qwen2.5-1.5B-Instruct`).
   - **Cells 6–12:** Single example + full evaluation + KPI export.
3. **Launch UI (same session, preferred):** Run **Cell 13** (`build_demo(resources=resources)` + `demo_v2.launch(css=COURTROOM_CSS, share=True)`), which reuses preloaded notebook models/indexes and prints one plain-text fallback case.
4. **Separate process (reloads models):** Restart runtime, `cd` to repo, `pip install -r requirements.txt`, then `python app.py`.
5. **Recovery after disconnect:** Reconnect, rerun setup cells (Cells 1–5), then rerun the launch cell (Cell 13).

### Kaggle *(untested for v2 UI)*
1. Enable **GPU** accelerator and **Internet ON**, attach dataset/repo files, run `N1_Courtroom_Arena.ipynb`.

---

## Tabs
- **The Trial:** Submit a scientific claim (or pick a SciFact validation example), inspect `E1..E5` exhibits, Prosecution/Defence arguments, Judge's Bench verdict (`SUPPORTED` / `CONTRADICTED` / `INSUFFICIENT_EVIDENCE`), separate Dataset Label, and Court Record.
- **Ask a Question:** Separate extractive QA path on SQuAD v1.1 validation paragraphs.
- **Evidence Locker:** Inspect saved evaluation runs (`kaggle_outputs*`), KPI tables, A/B/C comparisons, abstention ablation, and `NOT RUN` items.
- **How the Court Works:** 6-step pipeline walkthrough, SQuAD QA summary, and limitations.

## Privacy & Limitations
- Submitted claims are not logged to disk (`SAVE_DEMO_CASES=false` by default).
- When using `share=True`, submitted text passes through Gradio's temporary hosted link service.
- Corpus is limited to indexed SciFact abstracts and SQuAD v1.1 validation paragraphs; NLI threshold is fixed at `0.5`; human review has not been performed.
