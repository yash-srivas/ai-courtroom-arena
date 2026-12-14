# Open Questions & Uncertainties (`QUESTIONS.md`)

1. **SciFact Recall@5 Interpretation & Target:**
   - **Current reading:** `eval_scifact_retrieval` computes document-level Recall@5 (`89.4%` in Run 7, `n=188`), while Hit Rate@5 is `91.5%` (`n=188`).
   - **Alternative:** If Hit Rate@5 were used instead of document Recall@5, `91.5%` would exceed `90%`; we keep them strictly separate and never call Hit Rate@5 "Recall@5".
   - **Target provenance:** External Course N1 brief is not in the repository, so target statuses are marked `UNCLEAR` in the Evidence Locker until confirmed.

2. **SQuAD Expectations & Reader Overlap:**
   - SQuAD v1.1 (`validation`, 200 questions, `seed=42`) is evaluated with `deepset/roberta-base-squad2` (`86.3%` RAG F1, `92.1%` Oracle F1).
   - Because `deepset/roberta-base-squad2` lists `SQuAD 2.0` as training data without specifying split exclusions, **overlap with SQuAD 1.1 validation is not verified**.

3. **SciFact Licence Conflict & Split Size:**
   - **Split size:** Hugging Face `allenai/scifact` lists `450` validation rows (one row per claim–evidence pair), which `parse_scifact_claims` groups by `id` into `300` unique validation claims (`124` `SUPPORTED`, `64` `CONTRADICTED`, `112` unannotated).
   - **Licence conflict:** HF metadata states `cc-by-nc-2.0`, whereas GitHub `LICENSE.md` states `CC BY 4.0` for claims, `ODC-By 1.0` for S2ORC abstracts, and `Apache 2.0` for code. Both are recorded in `data/SOURCES.csv`.

4. **LoRA / Fine-Tuning & Human Review:**
   - Both are marked `NOT RUN`. Confirm whether pretrained-only models (`Qwen/Qwen2.5-0.5B-Instruct` / `1.5B`) and automated NLI grounding suffice for N1 grading.
