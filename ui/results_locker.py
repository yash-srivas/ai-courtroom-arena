"""Evidence Locker: scan, validate, and render evaluation result files."""

from datetime import datetime
import json
import os
import re
from ui.render import esc

BANNER_MULTI_RUN = (
    "Runs differ in generator size and retrieval setup. They are not a controlled comparison. "
    "Do not combine them into one configuration."
)
BANNER_REUSE = "Optimistic: design choices were tuned on these same evaluation claims."
BANNER_GROUNDING = (
    "Automated NLI estimate. The same model family produces the verdicts, so this is not an independent check. "
    "Human review not yet done."
)


def _extract_sibling_metadata(run_root):
    """Recover generator, retrieval config, NLI, and hardware from sibling courtroom.py and log."""
    meta = {
        "generator": None,
        "retrieval_config": None,
        "nli_model": None,
        "nli_threshold": None,
        "qa_reader": None,
        "hardware": None,
        "has_sibling_meta": False,
    }
    cp = os.path.join(run_root, "courtroom.py")
    if os.path.exists(cp):
        txt = open(cp, encoding="utf-8", errors="replace").read()
        llm = re.search(r'def load_llm\(model_name="([^"]+)"', txt)
        nli = re.search(r'def load_nli_model\(model_name="([^"]+)"', txt)
        thr = re.search(r'def predict_verdict\([^\)]*threshold=([0-9.]+)', txt)
        qa = re.search(r'def load_qa_reader\(model_name="([^"]+)"', txt)
        rer = re.search(r'def load_reranker\(model_name="([^"]+)"', txt)
        pool = re.search(r'retrieve_bm25\(query, chunks, bm25, top_k=(\d+)\).*?reciprocal_rank_fusion\(bm25_hits, dense_hits, top_k=(\d+)', txt, re.S)
        meta["generator"] = llm.group(1) if llm else None
        meta["nli_model"] = nli.group(1) if nli else None
        meta["nli_threshold"] = thr.group(1) if thr else None
        meta["qa_reader"] = qa.group(1) if qa else None
        rer_name = rer.group(1) if rer else "none"
        pool_str = f"pool {pool.group(1)}->{pool.group(2)}" if pool else "pool 50->5"
        meta["retrieval_config"] = f"BM25 + BGE-small RRF ({pool_str}), reranker={rer_name}"
        meta["has_sibling_meta"] = bool(llm)

    logp = os.path.join(run_root, "n1-courtroom-arena.log")
    if os.path.exists(logp):
        ltxt = open(logp, encoding="utf-8", errors="replace").read()
        env = re.search(r"'gpu_name': '([^']+)', 'dtype': '([^']+)'", ltxt)
        if env:
            meta["hardware"] = f"{env.group(1)} ({env.group(2)})"
        spd = re.search(r"Speed Benchmark: ([^\s]+ [^\s]+) ([^\s]+) ([^\s]+)", ltxt)
        if spd and not meta["generator"]:
            meta["generator"] = spd.group(2)
    return meta


def scan_results(dirs_to_scan):
    """Scan configured directories and classify each run as valid_complete, partial, or unclear."""
    valid_runs = []
    invalid_runs = []

    for d in dirs_to_scan:
        if not os.path.exists(d):
            continue
        candidates = [
            (d, os.path.join(d, "kpis.json")),
            (d, os.path.join(d, "results", "kpis.json")),
        ]
        found_json = False
        for run_root, kp in candidates:
            if not os.path.exists(kp):
                continue
            found_json = True
            rel_kp = kp.replace("\\", "/")
            try:
                data = json.load(open(kp, encoding="utf-8"))
            except Exception as exc:
                invalid_runs.append({"path": rel_kp, "status": "unclear", "reason": f"Invalid JSON ({type(exc).__name__})"})
                continue

            req_keys = ("scifact", "squad", "verdicts", "court_grounding", "speed")
            missing_keys = [k for k in req_keys if k not in data]
            if missing_keys:
                invalid_runs.append({"path": rel_kp, "status": "partial", "reason": f"Missing keys: {', '.join(missing_keys)}"})
                continue

            meta = _extract_sibling_metadata(run_root)
            gen = data.get("generator_model") or meta["generator"]
            ret_cfg = data.get("retrieval_config") or meta["retrieval_config"]
            if not gen or not ret_cfg:
                invalid_runs.append({
                    "path": rel_kp,
                    "status": "partial",
                    "reason": "Missing generator_model or retrieval_config in JSON and sibling files",
                })
                continue

            mtime = os.stat(kp).st_mtime
            ts_str = data.get("timestamp") or f"{datetime.fromtimestamp(mtime).strftime('%Y-%m-%d %H:%M:%S')} (file modified time)"
            valid_runs.append({
                "label": f"{d} ({gen})",
                "dir": d,
                "path": rel_kp,
                "mtime": mtime,
                "timestamp": ts_str,
                "data": data,
                "meta": {
                    "generator": gen,
                    "retrieval_config": ret_cfg,
                    "nli_model": meta["nli_model"] or "cross-encoder/nli-deberta-v3-base",
                    "nli_threshold": meta["nli_threshold"] or "0.5",
                    "qa_reader": meta["qa_reader"] or "unknown",
                    "hardware": meta["hardware"] or "not recorded",
                    "timing_boundary": "model.generate() only (1 warmup excluded, median of 10)",
                },
            })
        if not found_json:
            invalid_runs.append({"path": d.replace("\\", "/"), "status": "partial", "reason": "No kpis.json found in directory"})

    valid_runs.sort(key=lambda r: r["mtime"], reverse=True)
    if valid_runs:
        valid_runs[0]["is_default"] = True
        valid_runs[0]["label"] += " [default]"
    return valid_runs, invalid_runs


def _fmt_pct(val):
    return f"{val * 100:.1f}%" if isinstance(val, (int, float)) else "not in file"


def _fmt_num(val):
    return f"{val:.1f}" if isinstance(val, (int, float)) else "not in file"


def _n_str(n_val):
    if n_val is None:
        return "not in file"
    return f"{n_val} (small sample)" if isinstance(n_val, int) and n_val < 30 else str(n_val)


def build_kpi_rows(run):
    """Build exact 7-column KPI rows for one run (never merging Run 6 and Run 7)."""
    d = run["data"]
    src = run["path"]
    sf_c = (d.get("scifact") or {}).get("C_Hybrid_RRF") or {}
    sq_c = (d.get("squad") or {}).get("C_Hybrid_RRF") or {}
    cg = d.get("court_grounding") or {}
    sp = d.get("speed") or {}
    vd = d.get("verdicts") or {}

    # External Course N1 brief is absent from repo -> target status is UNCLEAR (internal docs cited)
    rows = [
        ("Document Recall@5 (SciFact)", ">= 90% (PROBLEM_STATEMENT.md; brief UNCLEAR)", _fmt_pct(sf_c.get("recall_at_5")), "fraction of gold docs", _n_str(sf_c.get("n")), "UNCLEAR", src),
        ("Hit Rate@5 (SciFact, secondary)", "none", _fmt_pct(sf_c.get("hit_rate_at_5")), "fraction of claims", _n_str(sf_c.get("n")), "UNCLEAR", src),
        ("SQuAD retrieval (Paragraph Recall@5)", ">= 90% (PROBLEM_STATEMENT.md; brief UNCLEAR)", _fmt_pct(sq_c.get("recall_at_5")), "fraction of questions", _n_str(sq_c.get("n")), "UNCLEAR", src),
        ("SQuAD Answer F1", ">= 80% (PROBLEM_STATEMENT.md; brief UNCLEAR)", _fmt_pct(sq_c.get("rag_f1")), "token F1", _n_str(sq_c.get("n")), "UNCLEAR", src),
        ("Grounding (automated NLI estimate)", ">= 90% (PROBLEM_STATEMENT.md; brief UNCLEAR)", _fmt_pct(cg.get("grounded_rate")), "fraction of sentences", _n_str(cg.get("n_sentences")), "UNCLEAR", src),
        ("Hallucination (automated NLI estimate)", "<= 10% (PROBLEM_STATEMENT.md; brief UNCLEAR)", _fmt_pct(cg.get("hallucination_rate")), "fraction of sentences", _n_str(cg.get("n_sentences")), "UNCLEAR", src),
        ("Generation speed (tokens/s)", ">= 20 tok/s (PROBLEM_STATEMENT.md; brief UNCLEAR)", _fmt_num(sp.get("median_tokens_per_sec")), "tokens/s", _n_str(sp.get("n_runs")), "UNCLEAR", src),
        ("Verdict accuracy (SciFact)", "none", _fmt_pct(vd.get("accuracy")), "fraction of labeled claims", _n_str(vd.get("n_labeled")), "UNCLEAR", src),
        ("Verdict macro-F1 (SciFact)", "none", f"{vd['macro_f1']:.3f}" if isinstance(vd.get("macro_f1"), (int, float)) else "not in file", "macro F1", _n_str(vd.get("n_labeled")), "UNCLEAR", src),
    ]
    return rows


def render_locker_html(selected_label, valid_runs, invalid_runs):
    """Render full Evidence Locker HTML for the selected run."""
    if not valid_runs:
        return '<div class="court-record-box"><strong>No results found. Run the evaluation notebook first.</strong></div>'

    run = next((r for r in valid_runs if r["label"] == selected_label), valid_runs[0])
    d = run["data"]
    m = run["meta"]

    banners = [f'<div class="banner-warn">{esc(BANNER_REUSE)}</div>']
    if len(valid_runs) > 1:
        banners.append(f'<div class="banner-warn">{esc(BANNER_MULTI_RUN)}</div>')

    meta_html = (
        '<div class="court-record-box">'
        "<h3>Run Metadata</h3>"
        f"<div><strong>File:</strong> <code>{esc(run['path'])}</code></div>"
        f"<div><strong>Timestamp:</strong> {esc(run['timestamp'])}</div>"
        "<div><strong>Datasets &amp; Splits:</strong> SciFact (<code>allenai/scifact</code> validation, 300 claims / 188 annotated) &amp; SQuAD v1.1 (<code>rajpurkar/squad</code> validation, 200 sampled, seed=42)</div>"
        f"<div><strong>Generator:</strong> {esc(m['generator'])}</div>"
        f"<div><strong>Retrieval Configuration:</strong> {esc(m['retrieval_config'])}</div>"
        f"<div><strong>QA Reader:</strong> {esc(m['qa_reader'])}</div>"
        f"<div><strong>NLI Model &amp; Threshold:</strong> {esc(m['nli_model'])} (thr={esc(m['nli_threshold'])})</div>"
        f"<div><strong>Timing Boundary:</strong> {esc(m['timing_boundary'])}</div>"
        f"<div><strong>Hardware:</strong> {esc(m['hardware'])}</div>"
        "</div>"
    )

    kpi_rows = build_kpi_rows(run)
    kpi_trs = "".join(
        "<tr>" + "".join(f"<td>{esc(col)}</td>" for col in r) + "</tr>"
        for r in kpi_rows
    )
    kpi_html = (
        "<h3>KPI Table</h3>"
        f'<div class="banner-warn">{esc(BANNER_GROUNDING)}</div>'
        '<table class="locker-table">'
        "<thead><tr><th>Metric</th><th>Target</th><th>Measured</th><th>Unit</th><th>n</th><th>Status</th><th>Source file</th></tr></thead>"
        f"<tbody>{kpi_trs}</tbody></table>"
    )

    # Configurations A, B, C
    cfg_trs = []
    for cfg_key, cfg_label in [("A_BM25", "A (BM25)"), ("B_Dense", "B (Dense BGE)"), ("C_Hybrid_RRF", "C (Hybrid RRF + Reranker)")]:
        sf = (d.get("scifact") or {}).get(cfg_key) or {}
        sq = (d.get("squad") or {}).get(cfg_key) or {}
        cfg_trs.append(
            f"<tr><td>{esc(cfg_label)}</td>"
            f"<td>{esc(_fmt_pct(sf.get('recall_at_5')))}</td>"
            f"<td>{esc(_fmt_pct(sf.get('hit_rate_at_5')))}</td>"
            f"<td>{esc(str(sf.get('n', 'not in file')))}</td>"
            f"<td>{esc(_fmt_pct(sq.get('recall_at_5')))}</td>"
            f"<td>{esc(_fmt_pct(sq.get('rag_f1')))}</td>"
            f"<td>{esc(_fmt_pct(sq.get('oracle_f1')))}</td>"
            f"<td>{esc(str(sq.get('n', 'not in file')))}</td></tr>"
        )
    cfg_html = (
        "<h3>Configurations A, B, and C</h3>"
        '<table class="locker-table">'
        "<thead><tr><th>Config</th><th>SciFact Recall@5</th><th>SciFact Hit Rate@5</th><th>SciFact n</th><th>SQuAD Recall@5</th><th>SQuAD RAG F1</th><th>SQuAD Oracle F1</th><th>SQuAD n</th></tr></thead>"
        f"<tbody>{''.join(cfg_trs)}</tbody></table>"
    )

    # Abstention ablation
    ab_html = ""
    if "verdicts" in d and "verdicts_no_abstain" in d:
        v1, v2 = d["verdicts"], d["verdicts_no_abstain"]
        v1_f1 = f"{v1.get('macro_f1', 0):.3f}"
        v2_f1 = f"{v2.get('macro_f1', 0):.3f}"
        v1_n = f"{v1.get('n_labeled')}/{v1.get('n_total')}"
        v2_n = f"{v2.get('n_labeled')}/{v2.get('n_total')}"
        ab_html = (
            "<h3>Abstention Ablation (SciFact Verdicts)</h3>"
            '<table class="locker-table">'
            "<thead><tr><th>Setting</th><th>Accuracy</th><th>Macro-F1</th><th>Abstention Rate</th><th>n_labeled / n_total</th></tr></thead>"
            "<tbody>"
            f"<tr><td>abstain=True (thr=0.5)</td><td>{esc(_fmt_pct(v1.get('accuracy')))}</td><td>{esc(v1_f1)}</td><td>{esc(_fmt_pct(v1.get('abstention_rate')))}</td><td>{esc(v1_n)}</td></tr>"
            f"<tr><td>abstain=False (forced binary)</td><td>{esc(_fmt_pct(v2.get('accuracy')))}</td><td>{esc(v2_f1)}</td><td>{esc(_fmt_pct(v2.get('abstention_rate')))}</td><td>{esc(v2_n)}</td></tr>"
            "</tbody></table>"
        )

    # Derived analysis
    cg = d.get("court_grounding") or {}
    qg = d.get("qa_grounding") or {}
    n_sent = cg.get("n_sentences", 0)
    n_claims = cg.get("n_claims", 50)
    derived_html = (
        "<h3>Derived analysis (not the original reported value)</h3>"
        '<div class="court-record-box">'
        f"<div><strong>Non-abstaining sentence yield:</strong> {esc(str(n_sent))} sentences across {esc(str(n_claims))} claims "
        f"(mean {esc(f'{(n_sent / max(n_claims, 1)):.2f}')} sentences/claim; template outputs = 0 as no template fallback exists).</div>"
        f"<div><strong>QA Grounding (NLI est., separate from courtroom):</strong> {esc(_fmt_pct(qg.get('qa_grounded_rate')))} (n={esc(str(qg.get('n', 'not in file')))}).</div>"
        "</div>"
    )

    # NOT RUN & Rejected/Partial files
    not_run_html = (
        "<h3>NOT RUN List</h3>"
        "<ul>"
        "<li>LoRA or fine-tuning: NOT RUN</li>"
        "<li>No-citation ablation: NOT RUN</li>"
        "<li>Manual grounding check: NOT RUN</li>"
        "<li>Human review (<code>human_review_worksheet.csv</code> has 0 filled human labels): NOT RUN</li>"
        "</ul>"
    )

    invalid_html = ""
    if invalid_runs:
        items = "".join(f"<li><code>{esc(x['path'])}</code> ({esc(x['status'])}): {esc(x['reason'])}</li>" for x in invalid_runs)
        invalid_html = f"<h3>Partial / Unclear Files Excluded</h3><ul>{items}</ul>"

    return "\n".join(banners) + meta_html + kpi_html + cfg_html + ab_html + derived_html + not_run_html + invalid_html
