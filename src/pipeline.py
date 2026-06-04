"""Public API: ingest files into the KB and ask agentic questions.

    pipe = get_pipeline()
    pipe.ingest("eval/sample_docs/handbook.pdf")
    result = pipe.ask("Who founded the company?")
    print(result["rendered"])

Used by both the Streamlit app and the evaluation harness.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import config
from src.chunking import chunk_documents
from src.errors import IngestError
from src.loaders import load_any
from src.retrieval import HybridRetriever
from src.vectorstore import KnowledgeBase


class Pipeline:
    def __init__(self, kb: KnowledgeBase | None = None,
                 retriever: HybridRetriever | None = None):
        self.kb = kb or KnowledgeBase()
        self.retriever = retriever or HybridRetriever(self.kb)

    # ── ingestion ──────────────────────────────────────────────────────────────

    def ingest(self, file_path: str) -> dict[str, Any]:
        """Load, chunk, embed, and index a single file. Returns a summary dict."""
        ext = Path(file_path).suffix.lower()
        modality = config.modality_for(ext)
        t0 = time.perf_counter()

        docs = load_any(file_path)
        chunks = chunk_documents(docs)
        n_added = self.kb.add(chunks)
        self.retriever.refresh()

        return {
            "filename": Path(file_path).name,
            "modality": modality,
            "n_documents": len(docs),
            "n_chunks": n_added,
            "ingest_sec": round(time.perf_counter() - t0, 3),
        }

    def ingest_many(self, file_paths: list[str]) -> list[dict[str, Any]]:
        results = []
        for fp in file_paths:
            try:
                results.append(self.ingest(fp))
            except IngestError as exc:
                results.append({"filename": Path(fp).name, "error": str(exc)})
        return results

    # ── querying ────────────────────────────────────────────────────────────────

    def ask(self, question: str) -> dict[str, Any]:
        """Run the agentic flow for a question and return the structured result."""
        if not question or not question.strip():
            raise ValueError("Question is empty.")

        from src.flow import run_flow

        t0 = time.perf_counter()
        state = run_flow(self.retriever, question.strip())
        latency = time.perf_counter() - t0

        return {
            "question": question.strip(),
            "answer": state.answer,
            "sources": state.sources,
            "source_type": state.source_type,
            "confidence": state.confidence,
            "refused": state.refused,
            "rendered": state.rendered,
            "decision": state.decision,
            "used_web": state.used_web,
            "analysis": state.analysis,
            "contexts": state.context_texts,
            "context_citations": state.context_citations,
            "trace": state.trace,
            "latency_sec": round(latency, 3),
        }

    # ── maintenance ──────────────────────────────────────────────────────────────

    def clear(self) -> None:
        self.kb.clear()
        self.retriever.refresh()

    def sources(self) -> list[str]:
        return self.kb.sources()

    def chunk_count(self) -> int:
        return self.kb.count()


_PIPELINE: Pipeline | None = None


def get_pipeline() -> Pipeline:
    """Process-wide singleton (the app reuses one KB + retriever)."""
    global _PIPELINE
    if _PIPELINE is None:
        _PIPELINE = Pipeline()
    return _PIPELINE
