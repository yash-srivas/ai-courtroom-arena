# Literature Review

A plain-English summary of the key methods and benchmarks behind **AI Courtroom Arena**:

1. **BM25 (Robertson & Zaragoza, 2009 — *The Probabilistic Relevance Framework: BM25 and Beyond*)**:
   A classic lexical (keyword-based) ranking function that scores documents by term frequency and inverse document frequency (TF-IDF) with document-length normalization. Fast and strong on exact scientific terminology, but misses synonyms.
2. **BERT (Devlin et al., 2019 — *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*)**:
   Introduced bidirectional masked-language-model pretraining, enabling fine-tuned encoders (such as `distilbert-base-cased-distilled-squad` and DeBERTa) to excel at extractive QA and NLI.
3. **Sentence-BERT (Reimers & Gurevych, 2019 — *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*)**:
   Modifies BERT with siamese/triplet networks to produce fixed-size, semantically meaningful sentence embeddings suitable for fast cosine/inner-product similarity search.
4. **FAISS (Johnson et al., 2019/2021 — *Billion-scale similarity search with GPUs*, verify exact publication year)**:
   A library for efficient dense vector similarity search. We use `IndexFlatIP` over L2-normalized embeddings (equivalent to exact cosine similarity).
5. **DPR (Karpukhin et al., 2020 — *Dense Passage Retrieval for Open-Domain Question Answering*)**:
   Demonstrated that dense dual-encoder retrieval can outperform BM25 on open-domain QA by capturing semantic paraphrases rather than exact word overlap.
6. **RAG (Lewis et al., 2020 — *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*)**:
   Combines a non-parametric retriever (dense/hybrid index) with a parametric generator so outputs are grounded in retrieved passages rather than relying solely on model weights.
7. **SQuAD v1.1 (Rajpurkar et al., 2016 — *SQuAD: 100,000+ Questions for Machine Comprehension of Text*)**:
   Standard extractive reading-comprehension benchmark where answers are contiguous spans in Wikipedia paragraphs, evaluated with Exact Match (EM) and token-level F1.
8. **SciFact (Wadden et al., 2020 — *Fact or Fiction: Verifying Scientific Claims*)**:
   A scientific claim-verification dataset pairing expert-written biomedical claims with scientific paper abstracts and sentence-level rationales (`SUPPORT` / `CONTRADICT`).
9. **NLI-based Fact Checking & Grounding (Thorne et al., 2018 — *FEVER: a large-scale dataset for Fact Extraction and VERification*; verify NLI-specific survey refs)**:
   Natural Language Inference (NLI) models classify whether a premise (retrieved exhibit) *entails*, *contradicts*, or is *neutral* toward a hypothesis (claim or generated sentence). We use `cross-encoder/nli-deberta-v3-base` both for claim verdicts and for automated grounding/hallucination estimation.
