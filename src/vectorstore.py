"""Persistent ChromaDB knowledge base with idempotent, per-source re-ingest.

Chunk ids are the schema `chunk_id`, so re-uploading the same file replaces its
vectors instead of duplicating them. All chunks live in one collection;
`modality` and `source_file` are stored in metadata for filtering and citation.
"""

from __future__ import annotations

from langchain_core.documents import Document

import os

import config
from src.embeddings import get_embeddings
from src.lexical import LexicalIndex
from src.schema import sanitize_metadata


class KnowledgeBase:
    """Dense (Chroma) + lexical (SQLite FTS5) stores behind one ingest path.

    Both indexes are persistent and updated incrementally per source file, so
    re-ingesting an edited file replaces just its rows in each store.
    """

    def __init__(self, persist_dir: str | None = None, collection: str | None = None,
                 embeddings=None):
        from langchain_chroma import Chroma

        persist_dir = persist_dir or config.CHROMA_DIR
        os.makedirs(persist_dir, exist_ok=True)
        self.store = Chroma(
            collection_name=collection or config.COLLECTION_NAME,
            embedding_function=embeddings or get_embeddings(),
            persist_directory=persist_dir,
        )
        self.lexical = LexicalIndex(os.path.join(persist_dir, "lexical.db"))

    # ── ingestion ────────────────────────────────────────────────────────────

    def add(self, chunks: list[Document]) -> int:
        """Add chunks, replacing any existing chunk with the same id.

        Also clears prior chunks from the same source_file(s) so re-ingesting an
        edited file doesn't leave stale vectors behind.
        """
        if not chunks:
            return 0
        sources = {c.metadata.get("source_file") for c in chunks if c.metadata.get("source_file")}
        for src in sources:
            self.delete_source(src)

        ids = [c.metadata["chunk_id"] for c in chunks]
        docs = [
            Document(page_content=c.page_content, metadata=sanitize_metadata(c.metadata))
            for c in chunks
        ]
        self.store.add_documents(docs, ids=ids)
        self.lexical.add(docs)
        return len(docs)

    def delete_source(self, source_file: str) -> None:
        """Remove all chunks belonging to a given source file (both stores)."""
        try:
            self.store.delete(where={"source_file": source_file})
        except Exception:
            pass
        self.lexical.delete_source(source_file)

    def clear(self) -> None:
        """Drop every chunk in both stores."""
        try:
            existing = self.store.get().get("ids", [])
            if existing:
                self.store.delete(ids=existing)
        except Exception:
            pass
        self.lexical.clear()

    # ── access ────────────────────────────────────────────────────────────────

    def lexical_search(self, query: str, k: int, modality: str | None = None) -> list[Document]:
        """BM25-ranked Documents from the FTS5 index."""
        return self.lexical.search(query, k, modality)

    def count(self) -> int:
        try:
            return len(self.store.get().get("ids", []))
        except Exception:
            return 0

    def sources(self) -> list[str]:
        """Distinct source filenames currently indexed."""
        metas = self.store.get(include=["metadatas"]).get("metadatas", []) or []
        return sorted({m.get("source_file") for m in metas if m and m.get("source_file")})
