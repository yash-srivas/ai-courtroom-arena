import gradio as gr
import courtroom as cr

DISCLAIMER = "Disclaimer: Educational demo only — not medical or legal advice."


def format_exhibits(exhibits):
    """Format retrieved exhibits with IDs, doc IDs, and retrieval scores."""
    if not exhibits:
        return "No exhibits retrieved."
    lines = []
    for i, ex in enumerate(exhibits, start=1):
        lines.append(f"[E{i}] doc_id={ex['doc_id']} | score={ex['score']:.4f}\n{ex['text']}")
    return "\n\n".join(lines)


def build_demo(sf_chunks, sf_claims, sf_bm25, sf_embedder, sf_faiss, nli_bundle, llm_bundle, sq_chunks=None, sq_bm25=None, sq_faiss=None, qa_reader=None):
    """Create the two-tab Gradio interface using preloaded models and indexes."""
    claim_choices = [c["claim"] for c in sf_claims[:50]]
    gold_lookup = {c["claim"]: (c["gold_label"] or "NO_GOLD_LABEL") for c in sf_claims}

    def run_case_ui(selected_claim, custom_claim):
        """Handle Tab 1 Courtroom request and display gold label separately."""
        claim = (custom_claim or "").strip() or (selected_claim or "").strip()
        if not claim:
            return "ERROR", "Please select or enter a claim.", "", "", "", "N/A"
        exhibits = cr.retrieve_hybrid(claim, sf_chunks, sf_bm25, sf_embedder, sf_faiss, top_k=5)
        res = cr.run_courtroom_case(claim, exhibits, nli_bundle, llm_bundle)
        gold = gold_lookup.get(claim, "Custom claim (no gold label)")
        if res.get("error"):
            return res.get("verdict", "ERROR"), res["error"], "", "", format_exhibits(exhibits), gold
        args = res["arguments"]
        return res["verdict"], args["prosecution"], args["defence"], args["judge_explanation"], format_exhibits(exhibits), gold

    def ask_qa_ui(question):
        """Handle Tab 2 SQuAD RAG question answering."""
        q = (question or "").strip()
        if not q:
            return "Please enter a question.", ""
        if sq_chunks is None or qa_reader is None:
            return "SQuAD index/reader not loaded.", ""
        exhibits = cr.retrieve_hybrid(q, sq_chunks, sq_bm25, sf_embedder, sq_faiss, top_k=5)
        ans = cr.answer_squad_question(q, exhibits, qa_reader)
        return f"Answer: {ans['answer']} (reader score: {ans['score']:.3f})", format_exhibits(exhibits)

    with gr.Blocks(title="AI Courtroom Arena") as demo:
        gr.Markdown(f"# AI Courtroom Arena\n{DISCLAIMER}")
        with gr.Tab("Courtroom"):
            dd = gr.Dropdown(choices=claim_choices, label="Pick a SciFact Claim", value=claim_choices[0] if claim_choices else None)
            tb = gr.Textbox(label="Or Enter a Custom Scientific Claim", placeholder="Type a claim...")
            btn = gr.Button("Run Case")
            out_verdict = gr.Textbox(label="Verdict (NLI)")
            out_pros = gr.Textbox(label="Prosecution")
            out_def = gr.Textbox(label="Defence")
            out_judge = gr.Textbox(label="Judge Explanation")
            out_ex = gr.Textbox(label="Retrieved Exhibits (E1..E5)", lines=8)
            out_gold = gr.Textbox(label="Gold Label (Shown Separately — Never Passed to LLM)")
            btn.click(run_case_ui, inputs=[dd, tb], outputs=[out_verdict, out_pros, out_def, out_judge, out_ex, out_gold])
        with gr.Tab("Ask a question"):
            q_in = gr.Textbox(label="Ask a Question (SQuAD Corpus)")
            q_btn = gr.Button("Answer")
            q_ans = gr.Textbox(label="Extracted Answer")
            q_ex = gr.Textbox(label="Retrieved Paragraphs", lines=8)
            q_btn.click(ask_qa_ui, inputs=[q_in], outputs=[q_ans, q_ex])
    return demo
