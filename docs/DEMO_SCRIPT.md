# 5-Minute Live Demo Script (`docs/DEMO_SCRIPT.md`)

1. **0:00–0:20 (20 s) — Problem and Objective:**
   Scientific claims need verifiable evidence. **AI Courtroom Arena** retrieves passages as numbered exhibits, weighs them with an NLI model, generates structured arguments, and surfaces the limits of each step.
2. **0:20–0:50 (30 s) — Datasets and Architecture:**
   Open **How the Court Works**. Explain the two separate paths: **SciFact** (`validation`, 300 unique claims / 188 annotated) for claim verification in **The Trial**, and **SQuAD v1.1** (`validation`, 200 sampled questions) for extractive QA in **Ask a Question**.
3. **0:50–2:05 (75 s) — A Claim the Model Handles Well:**
   Open **The Trial**. Select a SciFact example from **Dataset example (SciFact validation)** and click **BRING TO TRIAL**. Point out the live stage progress (`CASE OPENED → EXHIBITS RETRIEVED → EVIDENCE WEIGHED → ARGUMENTS PREPARED → VERDICT DELIVERED`), the parchment exhibits (`E1..E5` with `retrieval score (not a probability)`), the bold `[E#]` citation chips in Prosecution/Defence, and the Judge's Bench verdict stamp. Do **not** highlight the dataset label yet.
4. **2:05–2:45 (40 s) — `INSUFFICIENT_EVIDENCE` Case (only if returned live):**
   If the system returns `INSUFFICIENT_EVIDENCE`, point to the note: *"INSUFFICIENT EVIDENCE means the retrieved passages did not establish the claim either way. It does not mean the claim is false."* Do not script a fake abstention.
5. **2:45–3:10 (25 s) — Court Record & Dataset Label:**
   Point to **Court Record** (right column: retriever, pool sizes, NLI threshold `0.5`, generator, generation path, citations removed, timings). Then point to **Dataset label (separate from model verdict)** below Proceedings, keeping them visibly separate.
6. **3:10–3:45 (35 s) — Ask a Question:**
   Switch to **Ask a Question**. Pick or enter a SQuAD validation question, click **ASK THE ARCHIVE**, and show the `deepset/roberta-base-squad2` span, `[CLS]` logit margin, and retrieved Wikipedia paragraphs.
7. **3:45–4:40 (55 s) — Evidence Locker:**
   Switch to **Evidence Locker**. Point out:
   - Run selector (`kaggle_outputs_v7` vs `kaggle_outputs_v6`, never merged).
   - **Optimistic** development-set reuse banner.
   - **Document Recall@5** (`89.4%`, `n=188`) and **Hit Rate@5** (`91.5%`, secondary, shown separately).
   - **Speed vs. quality trade-off** (`0.5B` at `22.6 tok/s`, `n=10` small sample, but only `n=3` non-abstaining sentences vs `1.5B` at `19.3 tok/s`, `n=43`).
   - **Automated NLI estimate** banner and *"Human review not yet done."*
8. **4:40–5:00 (20 s) — Limitations and Future Work:**
   Small indexed corpus, fixed `0.5` NLI threshold, automated grounding proxy, no human review yet, and LoRA fine-tuning marked `NOT RUN`.

*Backup:* Keep a full-screen recording ready and run a pre-demo check of the Gradio `share=True` link before presenting.
