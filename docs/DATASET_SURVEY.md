# Dataset Survey

## Chosen Datasets
1. **SciFact (`allenai/scifact`)**:
   - **Role**: Domain corpus (scientific abstracts split into sentence chunks with title prepended) + claim-verification evaluation set (`validation` split).
   - **Why chosen**: Real peer-reviewed biomedical abstracts, explicit document-level evidence annotations (`evidence_doc_id`), and clear `SUPPORT` / `CONTRADICT` labels. Fits the "domain corpus" requirement cleanly without requiring custom scraping.
2. **SQuAD v1.1 (`rajpurkar/squad`)**:
   - **Role**: Extractive QA retrieval corpus (deduplicated Wikipedia paragraphs from `validation`) + 200 sampled questions (`seed=42`) for Answer F1 and Exact Match.
   - **Why chosen**: Directly matches the Course N1 brief ("using SQuAD + a domain corpus") and enables separating retriever errors (Recall@5) from reader errors (Oracle F1 vs. RAG F1).

## Alternatives Considered (and Why Not Chosen)
1. **FEVER (Thorne et al., 2018)**:
   - *Why not chosen*: Large Wikipedia dump (~5.4M articles) is too heavy for a free-tier Colab/Kaggle 1-hour run, and Wikipedia is already covered by SQuAD rather than a specialized domain corpus.
2. **PubMedQA**:
   - *Why not chosen*: Focuses on yes/no/maybe question answering over single abstracts rather than open-corpus claim verification with `SUPPORT`/`CONTRADICT` evidence retrieval across thousands of documents.
