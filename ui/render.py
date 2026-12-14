"""HTML and Markdown rendering helpers for AI Courtroom Arena (all dynamic text escaped)."""

import base64
import html
import os
import re


def _portrait_uri(name):
    """Load local courtroom image as a base64 data URI for zero-dependency rendering."""
    path = os.path.join(os.path.dirname(__file__), "assets", f"{name}.jpg")
    if not os.path.exists(path):
        return ""
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def get_show_scene_uris():
    """Return full-screen 16:9 scene data URIs for judge, prosecutor, and defence."""
    return {
        "judge": _portrait_uri("scene_judge") or _portrait_uri("judge"),
        "pros": _portrait_uri("scene_prosecutor") or _portrait_uri("prosecutor"),
        "def": _portrait_uri("scene_defence") or _portrait_uri("defence"),
    }


def render_anime_stage_html(verdict=None):
    """Render the anime-style 3-character courtroom stage and visual-novel dialogue box."""
    j_src = _portrait_uri("judge")
    p_src = _portrait_uri("prosecutor")
    d_src = _portrait_uri("defence")
    v_label = esc(verdict or "AWAITING VERDICT")

    j_img = f'<img class="ca-portrait" src="{j_src}" alt="Judge portrait">' if j_src else ""
    p_img = f'<img class="ca-portrait" src="{p_src}" alt="Prosecutor portrait">' if p_src else ""
    d_img = f'<img class="ca-portrait" src="{d_src}" alt="Defence portrait">' if d_src else ""

    return (
        '<div class="ca-stage" id="ca-anime-stage">'
        '<div class="ca-stage-top">'
        '<div class="ca-actor ca-actor-judge" id="ca-actor-judge" style="min-width:210px;">'
        f'{j_img}<div class="ca-actor-name">&#9878; The Judge</div>'
        f'<div style="font-size:0.82rem; color:#f3c677; margin-top:2px;">{v_label}</div>'
        '</div>'
        '</div>'
        '<div class="ca-stage-duel">'
        '<div class="ca-actor ca-actor-pros" id="ca-actor-pros">'
        f'{p_img}<div class="ca-actor-name">Prosecution</div>'
        '</div>'
        '<div class="ca-actor ca-actor-def" id="ca-actor-def">'
        f'{d_img}<div class="ca-actor-name">Defence</div>'
        '</div>'
        '</div>'
        '<div class="ca-vn-box">'
        '<div class="ca-vn-header">'
        '<span class="ca-vn-speaker judge" id="ca-vn-speaker">COURTROOM STAGE</span>'
        '<div class="ca-vn-controls">'
        '<button type="button" class="ca-vn-btn" id="ca-vn-replay">&#9654; Replay</button>'
        '<button type="button" class="ca-vn-btn" id="ca-vn-next">&#9197; Next</button>'
        '<button type="button" class="ca-vn-btn" id="ca-vn-all">&#9193; Show All</button>'
        '<button type="button" class="ca-vn-btn" id="ca-vn-sound">&#128266; Sound: ON</button>'
        '</div>'
        '</div>'
        '<div class="ca-vn-text" id="ca-vn-text">Press <strong>BRING TO TRIAL</strong> to begin the hearing.</div>'
        '</div>'
        '</div>'
    )

STAGES = [
    ("opened", "CASE OPENED"),
    ("retrieved", "EXHIBITS RETRIEVED"),
    ("weighed", "EVIDENCE WEIGHED"),
    ("prepared", "ARGUMENTS PREPARED"),
    ("delivered", "VERDICT DELIVERED"),
]

INSUFFICIENT_MSG = (
    "INSUFFICIENT EVIDENCE means the retrieved passages did not establish the claim either way. "
    "It does not mean the claim is false."
)


def esc(text):
    """Escape HTML special characters so user/model text renders strictly as plain text."""
    return html.escape("" if text is None else str(text), quote=True)


def render_stages(done_keys, failed_key=None):
    """Render the 5-stage case progress bar; ticks only after real function returns."""
    parts = []
    for key, label in STAGES:
        if key == failed_key:
            cls = "stage-step failed"
            prefix = "✗ "
        elif key in done_keys:
            cls = "stage-step done"
            prefix = "✓ "
        else:
            cls = "stage-step"
            prefix = "○ "
        parts.append(f'<span class="{cls}">{prefix}{esc(label)}</span>')
    return '<div class="stage-bar" aria-live="polite">' + " → ".join(parts) + "</div>"


def render_case_header(claim, status_text, config_summary):
    """Render case header with quoted claim, status, and active configuration."""
    return (
        '<div class="court-record-box">'
        f'<div><strong>Claim on Trial:</strong> &ldquo;{esc(claim)}&rdquo;</div>'
        f'<div><strong>Status:</strong> {esc(status_text)} | <strong>Active Config:</strong> {esc(config_summary)}</div>'
        "</div>"
    )


def render_exhibits_html(exhibits, kept_citations=None):
    """Render parchment exhibit cards with ID badge, doc_id, title, score, and citation status."""
    if not exhibits:
        return '<div class="court-record-box">No exhibits retrieved.</div>'
    kept = set(kept_citations or [])
    cards = []
    for ex in exhibits:
        eid = ex.get("exhibit_id", "")
        doc_id = ex.get("doc_id", "")
        title = ex.get("title", "")
        passage = ex.get("passage", ex.get("text", ""))
        score = ex.get("score")
        score_type = ex.get("score_type", "retrieval score (not a probability)")

        cited_html = ""
        if kept_citations is not None:
            if eid in kept:
                cited_html = '<span class="exhibit-cited-pill">cited</span>'
            else:
                cited_html = '<span class="exhibit-uncited-pill">not cited</span>'

        score_html = ""
        if score is not None:
            score_html = f"<span><strong>{esc(f'{score:.4f}')}</strong> ({esc(score_type)})</span>"

        title_html = f"<div><strong>Title:</strong> {esc(title)}</div>" if title else ""
        if len(passage) > 360:
            head = esc(passage[:300]) + "…"
            body_html = f"<p>{head}</p><details><summary>Expand full passage</summary><p>{esc(passage)}</p></details>"
        else:
            body_html = f"<p>{esc(passage)}</p>"

        cards.append(
            '<div class="exhibit-card">'
            '<div class="exhibit-meta">'
            f'<span class="exhibit-badge">{esc(eid)}</span>'
            f'<span>doc_id: <code>{esc(doc_id)}</code></span>'
            f"{cited_html}{score_html}"
            "</div>"
            f"{title_html}{body_html}"
            '<div style="font-size:0.85rem;">Source: source URL not available</div>'
            "</div>"
        )
    return "\n".join(cards)


def _format_citation_chips(text, valid_ids):
    """Escape text and render valid [E#] citations as bold chips (in-page links avoided in Gradio)."""
    # In-page anchor links inside Gradio HTML components are unreliable across Shadow DOM/iframes,
    # so valid [E#] citations are bolded as chips instead. Invalid citations are never linked.
    escaped = esc(text)
    def repl(match):
        cid = match.group(1)
        if cid in valid_ids:
            return f"<strong>[{cid}]</strong>"
        return match.group(0)
    return re.sub(r"\[(E\d+)\]", repl, escaped)


def render_arguments_html(arguments, valid_ids):
    """Render sequential courtroom turns (or Prosecution/Defence cards) with citation chips."""
    turns = arguments.get("turns") if isinstance(arguments, dict) else None
    if isinstance(turns, list) and turns:
        cards = []
        for t in turns:
            if t.get("role") == "judge":
                continue
            is_pros = t.get("role") == "pros"
            card_cls = "arg-card arg-prosecution" if is_pros else "arg-card arg-defence"
            badge_cls = "arg-badge-pros" if is_pros else "arg-badge-def"
            speaker = esc(t.get("speaker") or ("PROSECUTION" if is_pros else "DEFENCE"))
            body = _format_citation_chips(t.get("text", ""), valid_ids)
            cards.append(f'<div class="{card_cls}"><div class="{badge_cls}">{speaker}</div><div>{body}</div></div>')
        return "\n".join(cards)

    pros = _format_citation_chips(arguments.get("prosecution", ""), valid_ids)
    defn = _format_citation_chips(arguments.get("defence", ""), valid_ids)
    return (
        '<div class="arg-card arg-prosecution">'
        '<div class="arg-badge-pros">PROSECUTION</div>'
        f"<div>{pros}</div>"
        "</div>"
        '<div class="arg-card arg-defence">'
        '<div class="arg-badge-def">DEFENCE</div>'
        f"<div>{defn}</div>"
        "</div>"
    )


def render_judges_bench_html(verdict, judge_explanation, valid_ids, custom_note=None):
    """Render Judge's Bench with verdict stamp (text + distinct border style) and explanation."""
    v = str(verdict or "").upper()
    if v == "SUPPORTED":
        stamp_cls = "verdict-stamp verdict-supported"
    elif v == "CONTRADICTED":
        stamp_cls = "verdict-stamp verdict-contradicted"
    else:
        stamp_cls = "verdict-stamp verdict-insufficient"

    note_html = ""
    if v == "INSUFFICIENT_EVIDENCE":
        note_html = f'<p><em>{esc(custom_note or INSUFFICIENT_MSG)}</em></p>'
    elif custom_note:
        note_html = f"<p><em>{esc(custom_note)}</em></p>"

    exp_html = _format_citation_chips(judge_explanation or "", valid_ids)
    return (
        '<div class="judges-bench">'
        '<div style="font-weight:700; color:#b8925a; margin-bottom:6px;">JUDGE&rsquo;S BENCH</div>'
        f'<div class="{stamp_cls}">{esc(v)}</div>'
        f"{note_html}"
        f"<div>{exp_html}</div>"
        "</div>"
    )


def render_dataset_label_html(gold_label):
    """Render dataset label visually separate from the AI verdict."""
    return (
        '<div class="gold-label-box">'
        f"<strong>Dataset label (separate from model verdict):</strong> {esc(gold_label or 'not available')}"
        "</div>"
    )


def _fmt_ms(val):
    return f"{val:.1f} ms" if isinstance(val, (int, float)) else "not available"


def render_court_record_html(cfg, case_result=None, retriever_mode=None, is_rerun=False):
    """Render read-only Court Record panel with config, generation path, citations, and timings."""
    r_cfg = cfg["retrieval"]
    n_cfg = cfg["nli"]
    g_cfg = cfg["generator"]
    c_cfg = cfg["corpus"]

    mode = retriever_mode or r_cfg["default_mode"]
    rerun_tag = " (Re-run)" if is_rerun else ""

    if case_result is None:
        gen_path = "not available"
        cit_removed = "not available"
        parse_status = "not available"
        ret_ms = "not available"
        gen_ms = "not available"
        tot_ms = "not available"
        tps = "not available"
    else:
        gen_path = case_result.get("generation_path") or "not available"
        rc = case_result.get("removed_count")
        if rc is None:
            cit_removed = "not available"
        elif rc > 0:
            cit_removed = f"WARNING: {rc} invalid citation(s) removed ({', '.join(case_result.get('removed_ids', []))})"
        else:
            cit_removed = "0"
        parse_status = case_result.get("parse_status") or "not available"
        ret_ms = _fmt_ms(case_result.get("retrieval_ms"))
        gen_ms = _fmt_ms(case_result.get("generation_ms"))
        tot_ms = _fmt_ms(case_result.get("total_ms"))
        tps_val = case_result.get("tokens_per_sec")
        tps = f"{tps_val:.1f} tok/s ({case_result.get('tokens')} tok)" if isinstance(tps_val, (int, float)) else "not available"

    rows = [
        ("Retriever", f"{mode}{rerun_tag}"),
        ("Candidate Pool", f"BM25 top-{r_cfg['bm25_pool_k']} + Dense top-{r_cfg['dense_pool_k']} → RRF top-{r_cfg['rrf_pool_k']} → top-{r_cfg['top_k']}"),
        ("Reranker", r_cfg["reranker_model"]),
        ("NLI Model & Threshold", f"{n_cfg['model']} (thr={n_cfg['threshold']})"),
        ("Generator", g_cfg["model"]),
        ("Seed", str(c_cfg["seed"])),
        ("Generation Path", gen_path),
        ("Citations Removed", cit_removed),
        ("Parse Status", parse_status),
        ("Retrieval Time", ret_ms),
        ("Generation Time", gen_ms),
        ("Total Time", tot_ms),
        ("Speed (this request)", tps),
    ]
    items = "".join(f"<div><strong>{esc(k)}:</strong> {esc(v)}</div>" for k, v in rows)
    return f'<div class="court-record-box"><h3>Court Record</h3>{items}</div>'


def format_plain_summary(case_result, gold_label):
    """Build copyable plain-text summary using only returned fields."""
    if not case_result:
        return ""
    args = case_result.get("arguments") or {}
    lines = [
        f"Claim: {case_result.get('claim', 'not available')}",
        f"Model Verdict: {case_result.get('verdict', 'not available')}",
        f"Dataset Label (separate): {gold_label or 'not available'}",
        f"Generation Path: {case_result.get('generation_path', 'not available')}",
        f"Parse Status: {case_result.get('parse_status', 'not available')}",
        f"Citations Removed: {case_result.get('removed_count', 'not available')}",
        "",
        f"Prosecution: {args.get('prosecution') or 'not available'}",
        f"Defence: {args.get('defence') or 'not available'}",
        f"Judge Explanation: {args.get('judge_explanation') or 'not available'}",
        "",
        "Exhibits:",
    ]
    for ex in case_result.get("exhibits") or []:
        lines.append(f"- [{ex.get('exhibit_id')}] doc_id={ex.get('doc_id')} | {ex.get('passage')}")
    return "\n".join(lines)


def format_markdown_export(case_result, gold_label, cfg):
    """Build Markdown export containing only returned fields and 'not available' for missing ones."""
    if not case_result:
        return ""
    args = case_result.get("arguments") or {}
    tps_val = case_result.get("tokens_per_sec")
    tps_str = f"{tps_val:.1f} tok/s" if isinstance(tps_val, (int, float)) else "not available"
    lines = [
        "# AI Courtroom Arena — Case Export",
        "",
        f"- **Claim:** {case_result.get('claim', 'not available')}",
        f"- **Model Verdict:** {case_result.get('verdict', 'not available')}",
        f"- **Dataset Label (separate):** {gold_label or 'not available'}",
        f"- **Generator:** {cfg['generator']['model']}",
        f"- **NLI Model & Threshold:** {cfg['nli']['model']} ({cfg['nli']['threshold']})",
        f"- **Generation Path:** {case_result.get('generation_path', 'not available')}",
        f"- **Parse Status:** {case_result.get('parse_status', 'not available')}",
        f"- **Citations Removed:** {case_result.get('removed_count', 'not available')}",
        f"- **Retrieval Time:** {_fmt_ms(case_result.get('retrieval_ms'))}",
        f"- **Generation Time:** {_fmt_ms(case_result.get('generation_ms'))}",
        f"- **Total Time:** {_fmt_ms(case_result.get('total_ms'))}",
        f"- **Speed (this request):** {tps_str}",
        "",
        "## Arguments",
        f"- **Prosecution:** {args.get('prosecution') or 'not available'}",
        f"- **Defence:** {args.get('defence') or 'not available'}",
        f"- **Judge Explanation:** {args.get('judge_explanation') or 'not available'}",
        "",
        "## Exhibits",
    ]
    for ex in case_result.get("exhibits") or []:
        sc = f"{ex['score']:.4f} ({ex.get('score_type', '')})" if ex.get("score") is not None else "not available"
        lines.append(f"- **{ex.get('exhibit_id')}** (`doc_id={ex.get('doc_id')}`, score={sc}): {ex.get('passage')}")
    return "\n".join(lines)
