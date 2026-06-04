"""Streamlit chat UI for the Agentic Multimodal RAG pipeline.

Upload PDFs, images, audio, or video; ask questions; see the grounded answer
with its Sources, Source Type, Confidence, and an optional agent trace.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import streamlit as st

import config
from src.errors import PipelineError
from src.pipeline import get_pipeline

st.set_page_config(page_title="Agentic Multimodal RAG", page_icon="🧠", layout="wide")

_ACCEPTED = sorted(e.lstrip(".") for exts in config.SUPPORTED_EXTENSIONS.values() for e in exts)

_CONFIDENCE_COLOR = {"High": "green", "Medium": "orange", "Low": "red"}
_SOURCETYPE_ICON = {"Knowledge Base": "📚", "Internet": "🌐", "Both": "🔀"}


@st.cache_resource(show_spinner="Loading pipeline (Ollama + Chroma)...")
def pipeline():
    return get_pipeline()


def ingest_uploads(uploaded_files) -> None:
    pipe = pipeline()
    for uf in uploaded_files:
        fp = st.session_state.setdefault("ingested", set())
        key = f"{uf.name}:{uf.size}"
        if key in fp:
            continue
        suffix = Path(uf.name).suffix.lower()
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uf.getvalue())
            tmp_path = tmp.name
        # Preserve the real filename for citations.
        named = Path(tmp_path).with_name(uf.name)
        try:
            os.replace(tmp_path, named)
            with st.spinner(f"Ingesting {uf.name}…"):
                summary = pipe.ingest(str(named))
            st.session_state["ingested"].add(key)
            if "error" in summary:
                st.error(f"{uf.name}: {summary['error']}")
            else:
                st.toast(
                    f"Indexed {uf.name} — {summary['n_chunks']} chunks "
                    f"({summary['modality']}, {summary['ingest_sec']}s)",
                    icon="✅",
                )
        except PipelineError as exc:
            st.error(f"{uf.name}: {exc}")
        finally:
            for p in (tmp_path, str(named)):
                try:
                    os.unlink(p)
                except OSError:
                    pass


def render_sidebar():
    with st.sidebar:
        st.title("🧠 Agentic Multimodal RAG")
        st.caption("PDF · image · audio · video → grounded, cited answers, with web fallback.")
        st.divider()

        st.subheader("Models")
        st.text(f"LLM:        {config.OLLAMA_MODEL}")
        st.text(f"Embeddings: {config.EMBED_MODEL}")
        st.text(f"Whisper:    {config.WHISPER_MODEL}")
        st.text(f"Reranker:   {'on' if config.USE_RERANKER else 'off'}")

        st.divider()
        web = st.toggle("Web fallback (Tavily)", value=config.ENABLE_WEB_SEARCH)
        config.ENABLE_WEB_SEARCH = web

        pipe = pipeline()
        st.metric("Chunks indexed", pipe.chunk_count())
        if pipe.sources():
            with st.expander(f"Sources ({len(pipe.sources())})"):
                for s in pipe.sources():
                    st.write(f"• {s}")

        if st.button("Clear knowledge base & chat", use_container_width=True):
            pipe.clear()
            st.session_state.pop("messages", None)
            st.session_state.pop("ingested", None)
            st.rerun()


def render_answer(result: dict):
    st.markdown(result["answer"])

    cols = st.columns(3)
    st_type = result["source_type"]
    cols[0].markdown(f"**Source Type**\n\n{_SOURCETYPE_ICON.get(st_type, '')} {st_type}")
    conf = result["confidence"]
    color = _CONFIDENCE_COLOR.get(conf, "gray")
    cols[1].markdown(f"**Confidence**\n\n:{color}[{conf}]")
    cols[2].markdown(f"**Latency**\n\n{result['latency_sec']}s")

    if result["sources"]:
        with st.expander(f"Sources ({len(result['sources'])})"):
            for s in result["sources"]:
                st.markdown(f"- {s}")

    with st.expander("Agent trace"):
        for line in result["trace"]:
            st.text(line)


def main():
    render_sidebar()
    st.header("Ask your multimodal knowledge base")

    uploaded = st.file_uploader(
        "Upload documents, images, audio, or video",
        type=_ACCEPTED, accept_multiple_files=True,
    )
    if uploaded:
        ingest_uploads(uploaded)

    pipe = pipeline()
    if pipe.chunk_count() == 0:
        st.info("Upload at least one file to start asking questions.")
        return

    for msg in st.session_state.get("messages", []):
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant":
                render_answer(msg["result"])
            else:
                st.markdown(msg["content"])

    question = st.chat_input("Ask a question…")
    if not question:
        return

    st.session_state.setdefault("messages", []).append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking (analyze → retrieve → route → answer)…"):
                result = pipe.ask(question)
        except Exception as exc:
            st.error(f"Error: {exc}")
            return
        render_answer(result)
    st.session_state["messages"].append({"role": "assistant", "result": result})


if __name__ == "__main__":
    main()
