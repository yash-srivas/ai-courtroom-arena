"""Gradio 6 transport wrapper rendering the pure HTML/CSS/JS UI while keeping share=True."""

import json
import time
import gradio as gr
from src import pipeline
from ui import render, results_locker, shell


def create_blocks(resources=None, config_path="configs/demo.yaml"):
    """Construct Gradio Blocks with zero visible Gradio widgets (HTML shell + JS bridge)."""
    cfg = pipeline.load_config(config_path)
    if resources is not None:
        pipeline.load_resources(resources=resources, config=cfg)

    res = pipeline.get_resources()
    sf_claims = (res or {}).get("sf_claims") or []
    claim_choices = [c["claim"] for c in sf_claims[:50]]
    sq_qa = (res or {}).get("sq_qa") or []
    sq_examples = [q["question"] for q in sq_qa[:10]]
    max_chars = int(cfg["ui"]["max_claim_chars"])

    valid_runs, invalid_runs = results_locker.scan_results(cfg["ui"]["results_dirs"])
    initial_html = shell.render_app_shell(cfg, claim_choices, sq_examples, valid_runs, invalid_runs)

    def _trial_payload(
        stages_html="",
        case_header_html="",
        stage_html="",
        debate_turns=None,
        show_scenes=None,
        exhibits_html="",
        args_html="",
        judges_html="",
        gold_html="",
        record_html=None,
        plain_summary="",
        markdown_export="",
        is_running=False,
    ):
        return json.dumps({
            "kind": "trial",
            "stages_html": stages_html,
            "case_header_html": case_header_html,
            "stage_html": stage_html,
            "debate_turns": debate_turns or [],
            "show_scenes": show_scenes or [],
            "exhibits_html": exhibits_html,
            "args_html": args_html,
            "judges_html": judges_html,
            "gold_html": gold_html,
            "record_html": record_html or render.render_court_record_html(cfg),
            "plain_summary": plain_summary,
            "markdown_export": markdown_export,
            "is_running": is_running,
        })

    def _handle_bridge(raw_action, is_running):
        try:
            req = json.loads(raw_action or "{}")
        except Exception:
            yield gr.update(), is_running
            return

        action = req.get("action")

        if action == "clear_case":
            yield _trial_payload(
                stages_html=render.render_stages([]),
                stage_html=render.render_anime_stage_html(),
                is_running=False,
            ), False
            return

        if action == "select_run":
            html_out = results_locker.render_locker_html(req.get("label"), valid_runs, invalid_runs)
            yield json.dumps({"kind": "locker", "locker_html": html_out}), is_running
            return

        if action == "ask_qa":
            out = pipeline.answer_question(req.get("question", ""), cfg)
            if out["error"]:
                ans_html = f'<div class="banner-warn">{render.esc(out["error"])}</div>'
                yield json.dumps({"kind": "qa", "answer_html": ans_html, "exhibits_html": ""}), is_running
                return
            ans = out["answer"] or "(no answer span extracted)"
            sc = f"{out['score']:.3f}" if isinstance(out.get("score"), (int, float)) else "not available"
            ans_html = (
                '<div class="court-record-box">'
                f"<div><strong>Answer:</strong> {render.esc(ans)}</div>"
                f"<div><strong>Reader model:</strong> <code>{render.esc(out['reader_model'])}</code></div>"
                f"<div><strong>CLS-calibrated logit margin:</strong> {render.esc(sc)}</div>"
                "</div>"
            )
            ex_items = [
                {
                    "exhibit_id": f"P{i+1}",
                    "doc_id": e.get("doc_id", ""),
                    "title": e.get("title", ""),
                    "passage": e.get("text", ""),
                    "score": e.get("score"),
                    "score_type": out["score_type"],
                }
                for i, e in enumerate(out.get("exhibits") or [])
            ]
            yield json.dumps({"kind": "qa", "answer_html": ans_html, "exhibits_html": render.render_exhibits_html(ex_items)}), is_running
            return

        if action == "run_trial":
            if is_running:
                yield gr.update(), True
                return

            claim = str(req.get("claim") or "").strip()
            retriever_mode = req.get("retriever") or cfg["retrieval"]["default_mode"]
            is_rerun = bool(req.get("is_rerun"))

            if not claim:
                yield _trial_payload(
                    stages_html=render.render_stages([]),
                    case_header_html='<div class="banner-warn">The court needs a claim to hear.</div>',
                    stage_html=render.render_anime_stage_html(),
                    record_html=render.render_court_record_html(cfg, retriever_mode=retriever_mode, is_rerun=is_rerun),
                    is_running=False,
                ), False
                return

            if len(claim) > max_chars:
                yield _trial_payload(
                    stages_html=render.render_stages([]),
                    case_header_html=f'<div class="banner-warn">Claim exceeds the {max_chars}-character limit ({len(claim)} chars).</div>',
                    stage_html=render.render_anime_stage_html(),
                    record_html=render.render_court_record_html(cfg, retriever_mode=retriever_mode, is_rerun=is_rerun),
                    is_running=False,
                ), False
                return

            status = pipeline.load_resources(config=cfg)
            if not status["loaded"]:
                yield _trial_payload(
                    stages_html=render.render_stages([]),
                    case_header_html=f'<div class="banner-warn">{render.esc(status["error"])}</div>',
                    stage_html=render.render_anime_stage_html(),
                    record_html=render.render_court_record_html(cfg, retriever_mode=retriever_mode, is_rerun=is_rerun),
                    is_running=False,
                ), False
                return

            done = ["opened"]
            cfg_summary = f"{retriever_mode} | {cfg['generator']['model']} | {cfg['nli']['model']}"
            yield _trial_payload(
                stages_html=render.render_stages(done),
                case_header_html=render.render_case_header(claim, "In progress…", cfg_summary),
                stage_html=render.render_anime_stage_html(),
                record_html=render.render_court_record_html(cfg, retriever_mode=retriever_mode, is_rerun=is_rerun),
                is_running=True,
            ), True

            t0 = time.perf_counter()
            try:
                t_ret = time.perf_counter()
                exhibits = pipeline.retrieve(claim, cfg, retriever_mode=retriever_mode)
                ret_ms = (time.perf_counter() - t_ret) * 1000.0
                done.append("retrieved")
                ex_html = render.render_exhibits_html(exhibits)
                yield _trial_payload(
                    stages_html=render.render_stages(done),
                    case_header_html=render.render_case_header(claim, "Exhibits retrieved", cfg_summary),
                    exhibits_html=ex_html,
                    record_html=render.render_court_record_html(cfg, {"retrieval_ms": ret_ms}, retriever_mode=retriever_mode, is_rerun=is_rerun),
                    is_running=True,
                ), True
            except Exception as exc:
                yield _trial_payload(
                    stages_html=render.render_stages(done, failed_key="retrieved"),
                    case_header_html=f'<div class="banner-warn">Retrieval failed ({render.esc(type(exc).__name__)}).</div>',
                    stage_html=render.render_anime_stage_html(),
                    record_html=render.render_court_record_html(cfg, retriever_mode=retriever_mode, is_rerun=is_rerun),
                    is_running=False,
                ), False
                return

            try:
                verdict_info = pipeline.judge(claim, exhibits)
                done.append("weighed")
            except Exception as exc:
                yield _trial_payload(
                    stages_html=render.render_stages(done, failed_key="weighed"),
                    case_header_html=f'<div class="banner-warn">Evidence weighing failed ({render.esc(type(exc).__name__)}).</div>',
                    stage_html=render.render_anime_stage_html(),
                    exhibits_html=ex_html,
                    record_html=render.render_court_record_html(cfg, {"retrieval_ms": ret_ms}, retriever_mode=retriever_mode, is_rerun=is_rerun),
                    is_running=False,
                ), False
                return

            if not exhibits:
                total_ms = (time.perf_counter() - t0) * 1000.0
                res_obj = {
                    "claim": claim, "exhibits": [], "verdict": "INSUFFICIENT_EVIDENCE",
                    "arguments": {"prosecution": "", "defence": "", "judge_explanation": ""},
                    "generation_path": "not run", "parse_status": "not run",
                    "removed_count": 0, "removed_ids": [],
                    "retrieval_ms": ret_ms, "generation_ms": None, "total_ms": total_ms, "tokens_per_sec": None,
                }
                gold = pipeline.get_gold_label(claim)
                yield _trial_payload(
                    stages_html=render.render_stages(["opened", "retrieved", "weighed", "delivered"]),
                    case_header_html=render.render_case_header(claim, "Completed (no passages retrieved)", cfg_summary),
                    exhibits_html=ex_html,
                    judges_html=render.render_judges_bench_html("INSUFFICIENT_EVIDENCE", "", set(), custom_note="No passages were retrieved, so there is nothing to judge."),
                    gold_html=render.render_dataset_label_html(gold),
                    record_html=render.render_court_record_html(cfg, res_obj, retriever_mode=retriever_mode, is_rerun=is_rerun),
                    plain_summary=render.format_plain_summary(res_obj, gold),
                    markdown_export=render.format_markdown_export(res_obj, gold, cfg),
                    is_running=False,
                ), False
                return

            try:
                gen_info = pipeline.generate_sequential(claim, exhibits, verdict_info["verdict"])
                if gen_info["error"]:
                    total_ms = (time.perf_counter() - t0) * 1000.0
                    gold = pipeline.get_gold_label(claim)
                    err_res = {
                        "claim": claim,
                        "exhibits": exhibits,
                        "verdict": verdict_info["verdict"],
                        "arguments": {"prosecution": "", "defence": "", "judge_explanation": ""},
                        "generation_path": gen_info["generation_path"],
                        "parse_status": gen_info["parse_status"],
                        "removed_count": None,
                        "removed_ids": [],
                        "tokens": gen_info["tokens"],
                        "tokens_per_sec": gen_info["tokens_per_sec"],
                        "retrieval_ms": ret_ms,
                        "generation_ms": (gen_info["gen_seconds"] * 1000.0) if gen_info["gen_seconds"] else None,
                        "total_ms": total_ms,
                    }
                    yield _trial_payload(
                        stages_html=render.render_stages(done, failed_key="prepared"),
                        case_header_html=f'<div class="banner-warn">{render.esc(gen_info["error"])}</div>',
                        stage_html=render.render_anime_stage_html(verdict_info["verdict"]),
                        exhibits_html=ex_html,
                        judges_html=render.render_judges_bench_html(
                            verdict_info["verdict"],
                            "",
                            set(),
                            custom_note=f"Evidence weighed ({verdict_info['verdict']}), but argument generation failed: {gen_info['error']}",
                        ),
                        gold_html=render.render_dataset_label_html(gold),
                        record_html=render.render_court_record_html(cfg, err_res, retriever_mode=retriever_mode, is_rerun=is_rerun),
                        is_running=False,
                    ), False
                    return
                done.append("prepared")
                cit_info = pipeline.check_citations(gen_info, exhibits)
                done.append("delivered")
            except Exception as exc:
                total_ms = (time.perf_counter() - t0) * 1000.0
                gold = pipeline.get_gold_label(claim)
                err_res = {
                    "claim": claim,
                    "exhibits": exhibits,
                    "verdict": verdict_info["verdict"],
                    "generation_path": "unavailable",
                    "parse_status": f"error ({type(exc).__name__})",
                    "removed_count": None,
                    "retrieval_ms": ret_ms,
                    "generation_ms": None,
                    "total_ms": total_ms,
                    "tokens_per_sec": None,
                }
                yield _trial_payload(
                    stages_html=render.render_stages(done, failed_key="prepared"),
                    case_header_html=f'<div class="banner-warn">Argument generation failed ({render.esc(type(exc).__name__)}).</div>',
                    stage_html=render.render_anime_stage_html(verdict_info["verdict"]),
                    exhibits_html=ex_html,
                    judges_html=render.render_judges_bench_html(
                        verdict_info["verdict"],
                        "",
                        set(),
                        custom_note=f"Evidence weighed ({verdict_info['verdict']}), but argument generation failed ({type(exc).__name__}).",
                    ),
                    gold_html=render.render_dataset_label_html(gold),
                    record_html=render.render_court_record_html(cfg, err_res, retriever_mode=retriever_mode, is_rerun=is_rerun),
                    is_running=False,
                ), False
                return

            total_ms = (time.perf_counter() - t0) * 1000.0
            valid_ids = {ex["exhibit_id"] for ex in exhibits}
            res_obj = {
                "claim": claim, "exhibits": exhibits, "verdict": verdict_info["verdict"],
                "arguments": cit_info["arguments"], "generation_path": gen_info["generation_path"],
                "parse_status": gen_info["parse_status"], "kept_citations": cit_info["kept_citations"],
                "removed_ids": cit_info["removed_ids"], "removed_count": cit_info["removed_count"],
                "tokens": gen_info["tokens"], "tokens_per_sec": gen_info["tokens_per_sec"],
                "retrieval_ms": ret_ms,
                "generation_ms": (gen_info["gen_seconds"] * 1000.0) if gen_info["gen_seconds"] else None,
                "total_ms": total_ms,
            }
            gold = pipeline.get_gold_label(claim)
            seq_turns = cit_info["arguments"].get("turns") or [
                {"role": "pros", "speaker": "PROSECUTION", "text": cit_info["arguments"]["prosecution"]},
                {"role": "def", "speaker": "DEFENCE", "text": cit_info["arguments"]["defence"]},
                {"role": "judge", "speaker": f"JUDGE'S BENCH ({verdict_info['verdict']})", "text": cit_info["arguments"]["judge_explanation"]},
            ]
            turns = [
                {"role": t["role"], "label": t.get("speaker") or t.get("label", ""), "text": t["text"]}
                for t in seq_turns
            ]
            cited_set = set(cit_info["kept_citations"])
            focus_ex = next((e for e in exhibits if e["exhibit_id"] in cited_set), exhibits[0])
            debate_scenes = [
                {
                    "kind": "pros" if t["role"] == "pros" else "def",
                    "tag": f"TURN {idx+1} — {t.get('speaker', '')}",
                    "speaker": t.get("speaker", ""),
                    "text": t["text"],
                }
                for idx, t in enumerate(seq_turns)
                if t["role"] != "judge"
            ]
            show_scenes = [
                {
                    "kind": "judge",
                    "tag": "COURT IN SESSION",
                    "speaker": "THE JUDGE",
                    "text": f'Order in the court. We are hearing the claim: "{claim}"',
                },
                *debate_scenes,
                {
                    "kind": "evidence",
                    "tag": "EVIDENCE DESK",
                    "speaker": f"EXHIBIT {focus_ex['exhibit_id']} (doc_id={focus_ex['doc_id']})",
                    "exhibit_id": focus_ex["exhibit_id"],
                    "doc_id": focus_ex["doc_id"],
                    "passage": focus_ex["passage"],
                    "text": f"Examining Exhibit {focus_ex['exhibit_id']} from doc_id={focus_ex['doc_id']}...",
                },
                {
                    "kind": "judge_think",
                    "tag": "DELIBERATION",
                    "speaker": "THE JUDGE",
                    "text": f"Weighing retrieved exhibits with NLI threshold {verdict_info['threshold']}...",
                },
                {
                    "kind": "judge_verdict",
                    "tag": "VERDICT DELIVERED",
                    "speaker": f"JUDGE'S VERDICT: {verdict_info['verdict']}",
                    "verdict": verdict_info["verdict"],
                    "text": cit_info["arguments"]["judge_explanation"],
                },
            ]
            yield _trial_payload(
                stages_html=render.render_stages(done),
                case_header_html=render.render_case_header(claim, "Completed", cfg_summary),
                stage_html=render.render_anime_stage_html(verdict_info["verdict"]),
                debate_turns=turns,
                show_scenes=show_scenes,
                exhibits_html=render.render_exhibits_html(exhibits, kept_citations=cit_info["kept_citations"]),
                args_html=render.render_arguments_html(cit_info["arguments"], valid_ids),
                judges_html=render.render_judges_bench_html(verdict_info["verdict"], cit_info["arguments"]["judge_explanation"], valid_ids),
                gold_html=render.render_dataset_label_html(gold),
                record_html=render.render_court_record_html(cfg, res_obj, retriever_mode=retriever_mode, is_rerun=is_rerun),
                plain_summary=render.format_plain_summary(res_obj, gold),
                markdown_export=render.format_markdown_export(res_obj, gold, cfg),
                is_running=False,
            ), False

    with gr.Blocks(title="AI Courtroom Arena") as demo:
        gr.HTML(initial_html, elem_id="courtroom-app-root")
        running_state = gr.State(False)
        bridge_action = gr.Textbox(elem_id="bridge-action", elem_classes=["gr-bridge-hidden"])
        bridge_trigger = gr.Button("run", elem_id="bridge-trigger", elem_classes=["gr-bridge-hidden"])
        bridge_output = gr.Textbox(elem_id="bridge-output", elem_classes=["gr-bridge-hidden"])

        bridge_trigger.click(
            _handle_bridge,
            inputs=[bridge_action, running_state],
            outputs=[bridge_output, running_state],
            concurrency_limit=1,
            api_visibility="private",
        )
        bridge_output.change(
            fn=None,
            inputs=[bridge_output],
            outputs=[],
            js="(data) => { if (window.__courtroomUpdate) window.__courtroomUpdate(data); }",
        )
        demo.load(fn=None, js=shell.INIT_JS)

    return demo
