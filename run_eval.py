"""Unified CLI for AI Courtroom Arena evaluation: LOCAL-SMOKE (8 GB CPU laptop) and FULL (Colab/Kaggle GPU)."""

import argparse
import gc
import json
import os
import random
import time

# Avoid 30s+ HuggingFace Hub DNS retry stalls when models are already cached locally.
if os.path.exists(os.path.expanduser("~/.cache/huggingface/hub")):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import courtroom as cr
from src import pipeline

APOE4_CLAIM = (
    "APOE4 expression in iPSC-derived neurons increases AlphaBeta production "
    "and tau phosphorylation causing GABA neuron degeneration."
)


def _load_checkpoint(ckpt_path):
    """Load already-completed per-claim records from JSONL checkpoint."""
    done = {}
    if ckpt_path and os.path.exists(ckpt_path):
        with open(ckpt_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                done[str(rec["claim_id"])] = rec
    return done


def _append_checkpoint(ckpt_path, rec):
    """Append one completed claim record to JSONL checkpoint immediately."""
    if not ckpt_path:
        return
    os.makedirs(os.path.dirname(ckpt_path) or ".", exist_ok=True)
    with open(ckpt_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _unload(*objs):
    """Delete model objects and force garbage collection to keep peak RSS low."""
    for obj in objs:
        del obj
    gc.collect()


def main():
    parser = argparse.ArgumentParser(description="AI Courtroom Arena evaluation runner (smoke or full).")
    parser.add_argument(
        "--mode",
        choices=("smoke", "full"),
        default=os.environ.get("COURTROOM_MODE", "smoke").lower(),
        help="smoke = 30 stratified claims + ~500 distractor docs (CPU laptop); full = all 300 SciFact claims.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache-dir", default="results/cache")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--max-ram-gb", type=float, default=6.0, help="Abort cleanly if RSS exceeds this GB limit.")
    parser.add_argument("--llm-model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--debate-limit", type=int, default=None, help="Override number of claims to run 5-turn debate on.")
    args = parser.parse_args()

    t_wall0 = time.perf_counter()
    random.seed(args.seed)
    phys_cores = cr.configure_cpu_threads()
    profiler = cr.StageProfiler()
    peak_rss = cr.check_ram_budget(args.max_ram_gb, "startup")

    is_smoke = args.mode == "smoke"
    debate_limit = args.debate_limit if args.debate_limit is not None else (5 if is_smoke else 50)
    banner = (
        "SMOKE (n=30), not comparable to the full eval"
        if is_smoke
        else "FULL EVALUATION (SciFact validation, n=300)"
    )
    print(f"=== AI COURTROOM ARENA | MODE={args.mode.upper()} | {banner} ===")
    print(f"Physical CPU threads={phys_cores} | RAM limit={args.max_ram_gb:.1f} GB | Initial RSS={peak_rss:.2f} GB", flush=True)

    # 1. Load dataset
    t0 = time.perf_counter()
    all_chunks, all_claims = cr.load_scifact_data()
    if is_smoke:
        chunks, claims = cr.build_smoke_dataset(
            all_chunks, all_claims, n_claims=30, n_distractors=500, seed=args.seed, force_include_claim=APOE4_CLAIM
        )
    else:
        chunks, claims = all_chunks, all_claims
    profiler.record("1_load_data", time.perf_counter() - t0, len(claims))
    peak_rss = max(peak_rss, cr.check_ram_budget(args.max_ram_gb, "load_data"))
    print(f"Dataset ready: {len(chunks)} chunks, {len(claims)} claims | RSS={cr.get_rss_gb():.2f} GB", flush=True)

    # 2. Build/load cached indexes + retrieve for A_BM25, B_Dense, C_Hybrid_RRF
    t0 = time.perf_counter()
    bm25, embedder, faiss_index, cache_key = cr.load_or_build_cached_indexes(
        chunks, cache_dir=args.cache_dir, config_dict={"mode": args.mode, "seed": args.seed}
    )
    profiler.record("2_index_cache", time.perf_counter() - t0, len(chunks))
    peak_rss = max(peak_rss, cr.check_ram_budget(args.max_ram_gb, "index_cache"))

    reranker = cr.load_reranker("cross-encoder/ms-marco-MiniLM-L-12-v2")
    retrievers = {
        "A_BM25": lambda q: cr.retrieve_bm25(q, chunks, bm25, top_k=5),
        "B_Dense": lambda q: cr.retrieve_dense(q, chunks, embedder, faiss_index, top_k=5),
        "C_Hybrid_RRF": lambda q: cr.retrieve_hybrid(q, chunks, bm25, embedder, faiss_index, top_k=5, reranker=reranker),
    }

    cached_by_ret = {}
    ret_metrics = {}
    ret_times = {}
    for name, fn in retrievers.items():
        t_r = time.perf_counter()
        ret_cache = os.path.join(args.cache_dir, f"ret_{args.mode}_{cache_key}_{name}.pkl")
        cached_ex = cr.retrieve_cached_all(claims, fn, cache_path=ret_cache)
        dt = time.perf_counter() - t_r
        ret_times[name] = dt
        cached_by_ret[name] = cached_ex
        profiler.record(f"3_retrieve_{name}", dt, len(claims))

        annotated = [c for c in claims if c.get("gold_doc_ids")]
        recalls = [
            len({str(r["doc_id"]) for r in cached_ex[str(c["claim_id"])]} & set(str(g) for g in c["gold_doc_ids"]))
            / len(set(str(g) for g in c["gold_doc_ids"]))
            for c in annotated
        ]
        ret_metrics[name] = {"recall_at_5": sum(recalls) / max(len(recalls), 1), "n": len(annotated)}

    # Unload retrieval models before loading NLI/LLM to keep peak RSS low
    _unload(reranker, embedder, faiss_index, bm25)
    peak_rss = max(peak_rss, cr.check_ram_budget(args.max_ram_gb, "post_retrieval_unload"))

    # 3. Load NLI and score verdicts (with checkpointing in full mode)
    nli_bundle = cr.load_nli_model("cross-encoder/nli-deberta-v3-small")
    peak_rss = max(peak_rss, cr.check_ram_budget(args.max_ram_gb, "load_nli"))

    verdict_metrics = {}
    cit_metrics = {}
    nli_times = {}
    nli_pair_cache = {}
    for name in ("A_BM25", "B_Dense", "C_Hybrid_RRF"):
        t_n = time.perf_counter()
        v_res = cr.eval_verdicts_cached(claims, cached_by_ret[name], nli_bundle, abstain=True, pair_cache=nli_pair_cache)
        dt = time.perf_counter() - t_n
        nli_times[name] = dt
        profiler.record(f"4_nli_{name}", dt, len(claims))
        verdict_metrics[name] = {k: v for k, v in v_res.items() if k != "per_claim_scores"}
        verdict_metrics[name]["_per_claim"] = v_res["per_claim_scores"]

        # Fast citation precision/recall from NLI-entailed exhibits
        cit_p, cit_r = [], []
        for c in claims:
            if not c.get("gold_doc_ids"):
                continue
            exs = cached_by_ret[name][str(c["claim_id"])]
            _, sc = v_res["per_claim_scores"][str(c["claim_id"])]
            cited_docs = {str(exs[i]["doc_id"]) for i, (ent, con) in enumerate(sc) if ent >= 0.5 or con >= 0.5}
            gold_docs = set(str(g) for g in c["gold_doc_ids"])
            if cited_docs:
                cit_p.append(len(cited_docs & gold_docs) / len(cited_docs))
            cit_r.append(len(cited_docs & gold_docs) / len(gold_docs))
        cit_metrics[name] = {
            "citation_precision": sum(cit_p) / max(len(cit_p), 1),
            "citation_recall": sum(cit_r) / max(len(cit_r), 1),
        }

    # Unload NLI before loading LLM if tight on RAM? On 8GB laptop, 0.5B + NLI together is ~2.2GB;
    # still, we generate debate turns first with precomputed nli_scores, then validate citations!
    # Keep nli_bundle unloaded during LLM generation, then reload or validate!
    apoe4_item = next((c for c in claims if c["claim"] == APOE4_CLAIM), claims[0])
    apoe4_id = str(apoe4_item["claim_id"])
    apoe4_exs = [
        {"exhibit_id": f"E{i+1}", "doc_id": str(h.get("doc_id", "")), "title": str(h.get("title", "")), "passage": str(h.get("text", "")), "text": str(h.get("text", "")), "score": float(h.get("score", 0.0))}
        for i, h in enumerate(cached_by_ret["C_Hybrid_RRF"][apoe4_id])
    ]
    apoe4_pred, apoe4_sc = verdict_metrics["C_Hybrid_RRF"]["_per_claim"][apoe4_id]

    # Pick debate claims (APOE4 + first debate_limit-1 others)
    debate_claims = [apoe4_item] + [c for c in claims if str(c["claim_id"]) != apoe4_id][: max(0, debate_limit - 1)]

    # Unload NLI during LLM generation to minimize peak RSS, then reload NLI for citation validation
    _unload(nli_bundle)
    llm_bundle = cr.load_llm(args.llm_model)
    peak_rss = max(peak_rss, cr.check_ram_budget(args.max_ram_gb, "load_llm"))

    ckpt_path = os.path.join(args.output_dir, "checkpoints", f"debate_{args.mode}_{cache_key}.jsonl")
    done_ckpt = _load_checkpoint(ckpt_path) if not is_smoke else {}

    t_deb0 = time.perf_counter()
    raw_debates = {}
    for c in debate_claims:
        cid = str(c["claim_id"])
        if cid in done_ckpt:
            raw_debates[cid] = done_ckpt[cid]
            continue
        exs = cached_by_ret["C_Hybrid_RRF"][cid]
        pred, sc = verdict_metrics["C_Hybrid_RRF"]["_per_claim"][cid]
        seq = cr.generate_sequential_courtroom(
            c["claim"], pred, exs, llm_bundle, nli_bundle=None, nli_scores=sc,
            max_retries=1 if is_smoke else 2,
            max_new_tokens=72 if is_smoke else 120,
        )
        rec = {"claim_id": cid, "claim": c["claim"], "verdict": pred, "seq": seq}
        raw_debates[cid] = rec
        if not is_smoke:
            _append_checkpoint(ckpt_path, rec)
    t_deb = time.perf_counter() - t_deb0
    profiler.record("5_debate_gen", t_deb, len(debate_claims))
    peak_rss = max(peak_rss, cr.check_ram_budget(args.max_ram_gb, "debate_gen"))

    _unload(llm_bundle)

    # 4. Reload NLI for per-sentence citation validation & removal
    nli_bundle = cr.load_nli_model("cross-encoder/nli-deberta-v3-small")
    t_cit0 = time.perf_counter()
    validated_debates = {}
    for cid, rec in raw_debates.items():
        exs = cached_by_ret["C_Hybrid_RRF"][cid]
        seq = dict(rec["seq"])
        seq["nli_validated"] = False  # force check_citations to run NLI validation now
        cit_res = pipeline.check_citations(seq, exs, resources={"nli_bundle": nli_bundle})
        validated_debates[cid] = {"verdict": rec["verdict"], "seq": seq, "cit": cit_res}
    profiler.record("6_nli_citation_check", time.perf_counter() - t_cit0, len(debate_claims))
    peak_rss = max(peak_rss, cr.check_ram_budget(args.max_ram_gb, "nli_citation_check"))
    _unload(nli_bundle)

    # Print APOE4 output
    apoe4_res = validated_debates[apoe4_id]
    print(f"\n=== APOE4 CLAIM ({banner}) ===")
    print("Claim:", APOE4_CLAIM)
    print("Exhibits (C_Hybrid_RRF):")
    for ex in apoe4_exs:
        print(f"  [{ex['exhibit_id']}] doc_id={ex['doc_id']} score={ex['score']:.4f} | {ex['text'][:120]}...")
    print(
        f"Verdict: {apoe4_res['verdict']} | Generation Path: {apoe4_res['seq']['generation_path']} "
        f"| Parse Status: {apoe4_res['seq']['parse_status']} | Citations Removed: {apoe4_res['cit']['removed_count']} "
        f"| Kept: {apoe4_res['cit']['kept_citations']}"
    )
    for t in apoe4_res["cit"]["arguments"]["turns"]:
        print(f"  [{t['speaker']}]: {t['text']}")

    # Print Profiler & KPI Table
    total_wall = time.perf_counter() - t_wall0
    print(f"\n=== STAGE PROFILER ({banner}) ===")
    print(profiler.format_table())
    print(f"Total Wall Time: {total_wall:.2f}s ({total_wall/60:.2f} min) | Peak RSS: {peak_rss:.2f} GB")

    print(f"\n=== KPI SUMMARY ({banner}) ===")
    summary_out = {}
    for name in ("A_BM25", "B_Dense", "C_Hybrid_RRF"):
        vm = verdict_metrics[name]
        rep = vm["report"]
        tot_r_s = ret_times[name] + nli_times[name]
        row = {
            "recall_at_5": ret_metrics[name]["recall_at_5"],
            "accuracy": vm["accuracy"],
            "macro_f1": vm["macro_f1"],
            "supported_p": rep["SUPPORTED"]["precision"],
            "supported_r": rep["SUPPORTED"]["recall"],
            "supported_f1": rep["SUPPORTED"]["f1-score"],
            "contradicted_p": rep["CONTRADICTED"]["precision"],
            "contradicted_r": rep["CONTRADICTED"]["recall"],
            "contradicted_f1": rep["CONTRADICTED"]["f1-score"],
            "abstention_rate": vm["abstention_rate"],
            "citation_precision": cit_metrics[name]["citation_precision"],
            "citation_recall": cit_metrics[name]["citation_recall"],
            "runtime_s": tot_r_s,
            "per_claim_ms": (tot_r_s * 1000.0) / max(len(claims), 1),
        }
        summary_out[name] = row
        print(
            f"{name:<12} | R@5={row['recall_at_5']*100:5.1f}% | Acc={row['accuracy']*100:5.1f}% | "
            f"MacroF1={row['macro_f1']:.3f} | SUP_F1={row['supported_f1']:.3f} | CON_F1={row['contradicted_f1']:.3f} | "
            f"Abstain={row['abstention_rate']*100:5.1f}% | CitP={row['citation_precision']*100:5.1f}% | "
            f"CitR={row['citation_recall']*100:5.1f}% | {row['runtime_s']:6.2f}s ({row['per_claim_ms']:.1f} ms/claim)"
        )

    os.makedirs(args.output_dir, exist_ok=True)
    out_file = os.path.join(args.output_dir, f"eval_{args.mode}_summary.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump({"label": banner, "mode": args.mode, "seed": args.seed, "peak_rss_gb": peak_rss, "wall_s": total_wall, "retrievers": summary_out}, f, indent=2)
    print(f"\nSaved summary to {out_file}")


if __name__ == "__main__":
    main()
