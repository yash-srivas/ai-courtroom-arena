"""Entry point for AI Courtroom Arena (Gradio 6)."""

import glob
import os
import shutil

if os.path.exists("/kaggle/input") and os.path.exists("/kaggle/working"):
    for _sub in ("configs", "src", "ui"):
        for _p in glob.glob(f"/kaggle/input/**/{_sub}", recursive=True):
            if os.path.isdir(_p):
                shutil.copytree(_p, os.path.join("/kaggle/working", _sub), dirs_exist_ok=True)

from ui.blocks import create_blocks
from ui.css import COURTROOM_CSS, COURTROOM_THEME
from ui.shell import INIT_JS


def build_demo(
    sf_chunks=None,
    sf_claims=None,
    sf_bm25=None,
    embedder=None,
    sf_faiss=None,
    nli_bundle=None,
    llm_bundle=None,
    sq_chunks=None,
    sq_bm25=None,
    sq_faiss=None,
    qa_reader=None,
    reranker=None,
    sq_qa=None,
    resources=None,
    config_path="configs/demo.yaml",
):
    """Build the Gradio 6 interface, reusing preloaded notebook resources if provided."""
    if resources is None and sf_chunks is not None:
        resources = {
            "sf_chunks": sf_chunks,
            "sf_claims": sf_claims,
            "sf_bm25": sf_bm25,
            "embedder": embedder,
            "sf_faiss": sf_faiss,
            "nli_bundle": nli_bundle,
            "llm_bundle": llm_bundle,
            "sq_chunks": sq_chunks,
            "sq_bm25": sq_bm25,
            "sq_faiss": sq_faiss,
            "qa_reader": qa_reader,
            "reranker": reranker,
            "sq_qa": sq_qa,
        }
    return create_blocks(resources=resources, config_path=config_path)


if __name__ == "__main__":
    demo = build_demo()
    # In Gradio 6, theme, css, and js belong in launch(), not gr.Blocks().
    demo.launch(theme=COURTROOM_THEME, css=COURTROOM_CSS, js=INIT_JS, share=os.environ.get("GRADIO_SHARE", "").lower() == "true")
