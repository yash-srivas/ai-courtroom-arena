# Presentation & Demo Guide (`PRESENTATION.md`)

## 1. Plain-English Architecture
```
User Claim / Question
        │
        ▼
[Hybrid Retriever: BM25 + BGE-small FAISS + RRF] ──► Top-5 Exhibits [E1..E5]
        │                                                    │
        ├──► (Tab 1: SciFact Claim)                          ├──► (Tab 2: SQuAD QA)
        │      NLI Cross-Encoder (DeBERTa-v3, thr=0.5)       │      DistilBERT SQuAD Reader
        │      ──► Verdict: SUPPORTED / CONTRADICTED /       │      ──► Best Span Answer
        │                   INSUFFICIENT_EVIDENCE            │
        │      Qwen2.5-1.5B-Instruct (greedy JSON)           │
        │      ──► Prosecution / Defence / Judge             │
        │      Citation Checker + Gold Label (separate)      │
```

## 2. Plain-English Explanation of Every Part
- **Chunking**: We break each scientific abstract into individual sentences with the paper title attached so retrieval is precise.
- **BM25 vs. Dense vs. Hybrid RRF**: BM25 matches exact words; Dense (`bge-small`) matches meaning/synonyms; Hybrid RRF combines both rankings so neither blind spot hurts us.
- **NLI Verdict**: Instead of asking a small LLM to guess truth, a dedicated NLI model checks whether each exhibit entails or contradicts the claim. If confidence is below `0.5`, it abstains (`INSUFFICIENT_EVIDENCE`).
- **Courtroom LLM**: `Qwen2.5-1.5B-Instruct` writes the prosecution, defence, and judge explanation in strict JSON using *only* `[E1]`..`[E5]`. If JSON fails, we show an explicit error—never a fake template.
- **SQuAD QA Tab**: Uses a fast extractive reader (`distilbert-base-cased-distilled-squad`) to pull exact answers from retrieved Wikipedia paragraphs.

## 3. 5-Minute Demo Script
1. **0:00–1:00 (Problem & Architecture)**: Show the diagram above. Explain why we separate retrieval (BM25 + Dense RRF), verdict (NLI), and explanation (Qwen JSON).
2. **1:00–2:30 (Live Tab 1 — Courtroom)**: Pick a SciFact claim in Gradio, click **Run Case**. Point out the disclaimer, `[E1]`..`[E5]` exhibits, NLI verdict, cited arguments, and the **separate** gold label.
3. **2:30–3:30 (Live Tab 2 — Ask a Question)**: Ask a SQuAD validation question and show the extracted answer + retrieved paragraphs.
4. **3:30–4:30 (KPIs & Ablations)**: Show the KPI table (`kpis.json`) and `retriever_comparison.csv` (BM25 vs. Dense vs. Hybrid, plus RAG F1 vs. Oracle F1).
5. **4:30–5:00 (Honest Limitations)**: Mention NLI grounding is automated, LoRA was not run, and valid `[E#]` IDs don't guarantee semantic support.

## 4. Questions My Teacher May Ask (with Simple Answers)
- **Q: Why didn't you use LangChain or LlamaIndex?**
  *A: Plain Python (`courtroom.py`) is shorter, easier to debug, has fewer hidden abstractions, and lets me explain every single line.*
- **Q: Why is there a separate NLI model instead of letting Qwen decide the verdict?**
  *A: A 1.5B LLM can be swayed by phrasing; `nli-deberta-v3-base` is specifically trained on entailment/contradiction and gives us a clean 0.5 abstention threshold.*
- **Q: How do you know errors come from retrieval vs. the QA reader?**
  *A: We measure both **RAG F1** (with retrieved paragraphs) and **Oracle F1** (with the gold paragraph given). The gap between them is the retrieval error.*
- **Q: Are RRF or FAISS scores probabilities?**
  *A: No—they are ranking/similarity scores. Only the NLI softmax outputs are treated as class probabilities.*
- **Q: Did you pass the gold label into the prompt?**
  *A: Never. Gold labels are only looked up after prediction to display side-by-side and compute metrics.*
