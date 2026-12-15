import os
import re
import time
import yaml
import courtroom as cr

_CACHED_RESOURCES = None


def load_config(path="configs/demo.yaml"):
    """Load demo configuration from YAML."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _build_status(res):
    """Build a safe status dict without exposing absolute paths or secrets."""
    if not res:
        return {
            "loaded": False,
            "error": "The court is not open yet. The models or indexes did not load. See the setup cell.",
            "missing": ["models", "indexes"],
        }
    required = ("sf_chunks", "sf_claims", "sf_bm25", "embedder", "sf_faiss", "nli_bundle", "llm_bundle")
    missing = [k for k in required if res.get(k) is None]
    if missing:
        return {
            "loaded": False,
            "error": "The court is not open yet. The models or indexes did not load. See the setup cell.",
            "missing": missing,
        }
    return {
        "loaded": True,
        "error": None,
        "missing": [],
        "has_reranker": res.get("reranker") is not None,
        "has_squad": all(res.get(k) is not None for k in ("sq_chunks", "sq_bm25", "sq_faiss", "qa_reader")),
    }


def load_resources(resources=None, load_from_disk=False, config=None):
    """Cache preloaded notebook resources or return status; failures are reported, not raised."""
    global _CACHED_RESOURCES
    if resources is not None:
        _CACHED_RESOURCES = dict(resources)
        return _build_status(_CACHED_RESOURCES)
    if _CACHED_RESOURCES is not None:
        return _build_status(_CACHED_RESOURCES)
    if not load_from_disk:
        return _build_status(None)
    cfg = config or load_config()
    try:
        out_dir = "results"
        needed = ["sf_bm25.pkl", "sf.faiss"]
        missing_files = [f"results/{f}" for f in needed if not os.path.exists(os.path.join(out_dir, f))]
        if missing_files:
            return {
                "loaded": False,
                "error": f"Missing cached index files: {', '.join(missing_files)}. Run the setup cell in Colab/Kaggle.",
                "missing": missing_files,
            }
        import faiss
        from sentence_transformers import SentenceTransformer

        sf_chunks, sf_claims = cr.load_scifact_data()
        sf_bm25 = cr.load_pickle(os.path.join(out_dir, "sf_bm25.pkl"))
        embedder = SentenceTransformer(cfg["retrieval"]["dense_model"])
        sf_faiss = faiss.read_index(os.path.join(out_dir, "sf.faiss"))
        reranker = cr.load_reranker(cfg["retrieval"]["reranker_model"])
        nli_bundle = cr.load_nli_model(cfg["nli"]["model"], lora_path=cfg["nli"].get("lora_path"))
        llm_bundle = cr.load_llm(cfg["generator"]["model"], lora_path=cfg["generator"].get("lora_path"))

        sq_chunks, sq_qa, sq_bm25, sq_faiss, qa_reader = None, None, None, None, None
        if os.path.exists(os.path.join(out_dir, "sq_bm25.pkl")) and os.path.exists(os.path.join(out_dir, "sq.faiss")):
            sq_chunks, sq_qa = cr.load_squad_data(
                sample_size=cfg["corpus"]["squad_sample_size"],
                seed=cfg["corpus"]["seed"],
            )
            sq_bm25 = cr.load_pickle(os.path.join(out_dir, "sq_bm25.pkl"))
            sq_faiss = faiss.read_index(os.path.join(out_dir, "sq.faiss"))
            qa_reader = cr.load_qa_reader(cfg["qa_reader"]["model"])

        _CACHED_RESOURCES = {
            "sf_chunks": sf_chunks,
            "sf_claims": sf_claims,
            "sf_bm25": sf_bm25,
            "embedder": embedder,
            "sf_faiss": sf_faiss,
            "reranker": reranker,
            "nli_bundle": nli_bundle,
            "llm_bundle": llm_bundle,
            "sq_chunks": sq_chunks,
            "sq_qa": sq_qa,
            "sq_bm25": sq_bm25,
            "sq_faiss": sq_faiss,
            "qa_reader": qa_reader,
        }
        return _build_status(_CACHED_RESOURCES)
    except Exception as exc:
        return {"loaded": False, "error": f"Resource load failed ({type(exc).__name__}).", "missing": ["models"]}


def get_resources(resources=None):
    """Return provided resources or cached resources."""
    return resources if resources is not None else _CACHED_RESOURCES


def _score_type_label(mode, has_reranker):
    """Return human-readable retrieval score type label."""
    if mode == "A_BM25":
        return "BM25 lexical score (not a probability)"
    if mode == "B_Dense":
        return "FAISS inner-product similarity (not a probability)"
    if has_reranker:
        return "Cross-encoder reranker logit (not a probability)"
    return "Weighted RRF rank score (not a probability)"


def retrieve(claim, config=None, retriever_mode=None, resources=None):
    """Retrieve E1..En exhibits for a claim using courtroom.py retrievers."""
    res = get_resources(resources)
    status = _build_status(res)
    if not status["loaded"]:
        raise RuntimeError(status["error"])
    cfg = config or load_config()
    top_k = int(cfg["retrieval"]["top_k"])
    mode = retriever_mode or cfg["retrieval"]["default_mode"]

    if mode == "A_BM25":
        hits = cr.retrieve_bm25(claim, res["sf_chunks"], res["sf_bm25"], top_k=top_k)
        s_type = _score_type_label(mode, False)
    elif mode == "B_Dense":
        hits = cr.retrieve_dense(claim, res["sf_chunks"], res["embedder"], res["sf_faiss"], top_k=top_k)
        s_type = _score_type_label(mode, False)
    else:
        reranker = res.get("reranker")
        hits = cr.retrieve_hybrid(
            claim, res["sf_chunks"], res["sf_bm25"], res["embedder"], res["sf_faiss"],
            top_k=top_k, reranker=reranker,
        )
        s_type = _score_type_label("C_Hybrid_RRF", reranker is not None)

    exhibits = []
    for i, h in enumerate(hits, start=1):
        exhibits.append({
            "exhibit_id": f"E{i}",
            "doc_id": str(h.get("doc_id", "")),
            "title": str(h.get("title", "")).strip(),
            "passage": str(h.get("text", "")),
            "text": str(h.get("text", "")),
            "score": float(h["score"]) if "score" in h else None,
            "score_type": s_type,
        })
    return exhibits


def judge(claim, exhibits, resources=None):
    """Run NLI verdict prediction on claim and retrieved exhibits."""
    if not exhibits:
        return {
            "verdict": "INSUFFICIENT_EVIDENCE",
            "max_ent": 0.0,
            "max_con": 0.0,
            "nli_scores": [],
            "threshold": 0.5,
            "reason": "No passages were retrieved, so there is nothing to judge.",
        }
    res = get_resources(resources)
    status = _build_status(res)
    if not status["loaded"]:
        raise RuntimeError(status["error"])
    verdict, max_ent, max_con, scores = cr.predict_verdict(claim, exhibits, res["nli_bundle"])
    return {
        "verdict": verdict,
        "max_ent": float(max_ent),
        "max_con": float(max_con),
        "nli_scores": scores,
        "threshold": 0.5,
        "reason": None,
    }


def generate(claim, exhibits, verdict, resources=None):
    """Generate prosecution, defence, and judge_explanation JSON via courtroom.py."""
    res = get_resources(resources)
    status = _build_status(res)
    if not status["loaded"]:
        raise RuntimeError(status["error"])
    raw, n_tok, elapsed = cr.generate_courtroom_text(claim, verdict, exhibits, res["llm_bundle"])
    parsed, err = cr.parse_courtroom_json(raw)
    tps = (n_tok / elapsed) if (elapsed and elapsed > 0 and n_tok is not None) else None
    if err:
        return {
            "prosecution": "",
            "defence": "",
            "judge_explanation": "",
            "generation_path": "unavailable",
            "parse_status": err,
            "tokens": n_tok,
            "gen_seconds": elapsed,
            "tokens_per_sec": tps,
            "error": err,
        }
    return {
        "prosecution": parsed["prosecution"],
        "defence": parsed["defence"],
        "judge_explanation": parsed["judge_explanation"],
        "generation_path": "llm",
        "parse_status": "ok",
        "tokens": n_tok,
        "gen_seconds": elapsed,
        "tokens_per_sec": tps,
        "error": None,
    }


def generate_sequential(claim, exhibits, verdict, resources=None, nli_scores=None):
    """Generate 5-turn sequential courtroom debate (Defence Open -> Pros Resp -> Def Rebuttal -> Pros Counter -> Judge)."""
    res = get_resources(resources)
    status = _build_status(res)
    if not status["loaded"]:
        raise RuntimeError(status["error"])
    out = cr.generate_sequential_courtroom(
        claim,
        verdict,
        exhibits,
        res["llm_bundle"],
        nli_bundle=res.get("nli_bundle"),
        nli_scores=nli_scores,
    )
    return out


def check_citations(arguments, exhibits, resources=None):
    """Apply per-sentence NLI citation validation and ID checks from courtroom.py."""
    res = get_resources(resources)
    nli_bundle = res["nli_bundle"] if res else None
    valid_ids = {f"E{i+1}" for i in range(len(exhibits))}
    cleaned_args = {}
    kept = set()
    removed_ids = list(arguments.get("invalid_citations") or [])
    removed_count = int(arguments.get("removed_count") or 0)

    if isinstance(arguments.get("turns"), list):
        already_validated = bool(arguments.get("nli_validated"))
        cleaned_turns = []
        for turn in arguments["turns"]:
            txt = str(turn.get("text", ""))
            if already_validated:
                cleaned = txt
            else:
                cleaned, bad_ids, rem_n = cr.validate_and_clean_citations(txt, exhibits, nli_bundle=nli_bundle, threshold=0.5)
                removed_count += rem_n
                removed_ids.extend(bad_ids)
            for c in re.findall(r"\[(E\d+)\]", cleaned):
                if c in valid_ids:
                    kept.add(c)
            cleaned_turns.append({**turn, "text": cleaned})

        def _combine_role(role_key):
            parts = [t["text"] for t in cleaned_turns if t.get("role") == role_key and "no exhibit supports" not in t["text"].lower()]
            return " ".join(parts) if parts else "No exhibit supports this side."

        cleaned_args = {
            "turns": cleaned_turns,
            "prosecution": _combine_role("pros"),
            "defence": _combine_role("def"),
            "judge_explanation": cleaned_turns[-1]["text"] if cleaned_turns else "",
        }
    else:
        for role in ("prosecution", "defence", "judge_explanation"):
            txt = str(arguments.get(role, ""))
            if nli_bundle is not None and exhibits:
                txt = cr._ground_with_nli_gate(txt, exhibits, nli_bundle)
            raw_cits = re.findall(r"\[(E\d+)\]", txt)
            removed_count += sum(1 for c in raw_cits if c not in valid_ids)
            cleaned, bad = cr.check_citations(txt, valid_ids)
            cleaned_args[role] = cleaned
            removed_ids.extend(bad)
            for c in re.findall(r"\[(E\d+)\]", cleaned):
                if c in valid_ids:
                    kept.add(c)

    return {
        "arguments": cleaned_args,
        "kept_citations": sorted(kept, key=lambda x: int(x[1:])),
        "removed_ids": sorted(set(removed_ids)),
        "removed_count": removed_count,
    }


def run_case(claim, config=None, retriever_mode=None, resources=None):
    """Run all pipeline stages in courtroom.py order and return a single result dict."""
    t_total_0 = time.perf_counter()
    cfg = config or load_config()

    t_ret_0 = time.perf_counter()
    exhibits = retrieve(claim, cfg, retriever_mode=retriever_mode, resources=resources)
    ret_ms = (time.perf_counter() - t_ret_0) * 1000.0

    verdict_info = judge(claim, exhibits, resources=resources)
    if not exhibits:
        total_ms = (time.perf_counter() - t_total_0) * 1000.0
        return {
            "claim": claim,
            "exhibits": [],
            "verdict": verdict_info["verdict"],
            "max_ent": 0.0,
            "max_con": 0.0,
            "threshold": verdict_info["threshold"],
            "arguments": {"prosecution": "", "defence": "", "judge_explanation": ""},
            "generation_path": "not run",
            "parse_status": "not run",
            "kept_citations": [],
            "removed_ids": [],
            "removed_count": 0,
            "tokens": None,
            "tokens_per_sec": None,
            "retrieval_ms": ret_ms,
            "generation_ms": None,
            "total_ms": total_ms,
            "error": verdict_info["reason"],
        }

    gen_info = generate(claim, exhibits, verdict_info["verdict"], resources=resources)
    if gen_info["error"]:
        total_ms = (time.perf_counter() - t_total_0) * 1000.0
        return {
            "claim": claim,
            "exhibits": exhibits,
            "verdict": verdict_info["verdict"],
            "max_ent": verdict_info["max_ent"],
            "max_con": verdict_info["max_con"],
            "threshold": verdict_info["threshold"],
            "arguments": {"prosecution": "", "defence": "", "judge_explanation": ""},
            "generation_path": gen_info["generation_path"],
            "parse_status": gen_info["parse_status"],
            "kept_citations": [],
            "removed_ids": [],
            "removed_count": 0,
            "tokens": gen_info["tokens"],
            "tokens_per_sec": gen_info["tokens_per_sec"],
            "retrieval_ms": ret_ms,
            "generation_ms": (gen_info["gen_seconds"] * 1000.0) if gen_info["gen_seconds"] else None,
            "total_ms": total_ms,
            "error": gen_info["error"],
        }

    cit_info = check_citations(gen_info, exhibits, resources=resources)
    total_ms = (time.perf_counter() - t_total_0) * 1000.0
    return {
        "claim": claim,
        "exhibits": exhibits,
        "verdict": verdict_info["verdict"],
        "max_ent": verdict_info["max_ent"],
        "max_con": verdict_info["max_con"],
        "threshold": verdict_info["threshold"],
        "arguments": cit_info["arguments"],
        "generation_path": gen_info["generation_path"],
        "parse_status": gen_info["parse_status"],
        "kept_citations": cit_info["kept_citations"],
        "removed_ids": cit_info["removed_ids"],
        "removed_count": cit_info["removed_count"],
        "tokens": gen_info["tokens"],
        "tokens_per_sec": gen_info["tokens_per_sec"],
        "retrieval_ms": ret_ms,
        "generation_ms": (gen_info["gen_seconds"] * 1000.0) if gen_info["gen_seconds"] else None,
        "total_ms": total_ms,
        "error": None,
    }


def get_gold_label(claim_or_id, resources=None):
    """Look up SciFact dataset gold label only after prediction; never passed to prompts."""
    res = get_resources(resources)
    if not res or not res.get("sf_claims"):
        return "not available"
    key = str(claim_or_id).strip()
    for c in res["sf_claims"]:
        if str(c.get("claim_id", "")) == key or str(c.get("claim", "")).strip() == key:
            lbl = c.get("gold_label")
            return lbl if lbl else "not available (unannotated dataset claim)"
    return "not a dataset claim"


def answer_question(question, config=None, resources=None):
    """Call the existing SQuAD retrieval + extractive QA path unchanged."""
    q = str(question or "").strip()
    if not q:
        return {"answer": "", "score": None, "exhibits": [], "error": "Please enter a question."}
    res = get_resources(resources)
    if not res or res.get("sq_chunks") is None or res.get("sq_bm25") is None or res.get("sq_faiss") is None or res.get("qa_reader") is None or res.get("embedder") is None:
        return {"answer": "", "score": None, "exhibits": [], "error": "Missing SQuAD index or QA reader (FileNotFoundError / not loaded)."}
    cfg = config or load_config()
    top_k = int(cfg["retrieval"]["top_k"])
    try:
        exhibits = cr.retrieve_hybrid(
            q, res["sq_chunks"], res["sq_bm25"], res["embedder"], res["sq_faiss"],
            top_k=top_k, reranker=res.get("reranker"),
        )
        ans = cr.answer_squad_question(q, exhibits, res["qa_reader"])
        return {
            "answer": ans.get("answer", ""),
            "score": ans.get("score"),
            "context": ans.get("context", ""),
            "exhibits": exhibits,
            "reader_model": cfg["qa_reader"]["model"],
            "score_type": _score_type_label("C_Hybrid_RRF", res.get("reranker") is not None),
            "error": None,
        }
    except Exception as exc:
        return {"answer": "", "score": None, "exhibits": [], "error": f"QA error ({type(exc).__name__})."}
