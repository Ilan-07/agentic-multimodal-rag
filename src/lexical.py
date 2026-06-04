"""Persistent, incremental lexical index backed by SQLite FTS5.

Replaces the in-memory rank_bm25 index (which was rebuilt over the *entire*
corpus on every ingest — O(n) and unbounded in RAM). FTS5 is:
  - persistent  (survives restarts; no rebuild-from-Chroma on launch),
  - incremental (INSERT only the new chunks — O(new) per ingest),
  - native BM25  (the `bm25()` ranking function; lower score = more relevant),
  - stdlib       (no third-party dependency).

Full chunk metadata is stored as JSON so lexical-only hits can be reconstructed
into complete Documents (with page/timestamp for citation) without touching Chroma.
"""

from __future__ import annotations

import json
import re
import sqlite3

from langchain_core.documents import Document

_WORD_RE = re.compile(r"\w+")


def _match_query(query: str) -> str:
    """Build a safe FTS5 MATCH expression: OR of quoted terms.

    Quoting each token neutralises FTS5 operators/punctuation in user text, so a
    query like `what's the SR-7 payload?` can't raise a syntax error.
    """
    terms = _WORD_RE.findall(query.lower())
    return " OR ".join(f'"{t}"' for t in terms)


class LexicalIndex:
    def __init__(self, db_path: str):
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS chunks USING fts5("
            "chunk_id UNINDEXED, source_file UNINDEXED, modality UNINDEXED, "
            "meta UNINDEXED, content, tokenize='porter unicode61')"
        )
        self.conn.commit()

    # ── ingestion (incremental) ────────────────────────────────────────────────

    def add(self, documents: list[Document]) -> int:
        """Insert chunks. Replaces any existing rows for the same source_file(s)."""
        if not documents:
            return 0
        sources = {d.metadata.get("source_file") for d in documents
                   if d.metadata.get("source_file")}
        for src in sources:
            self.delete_source(src)
        rows = [
            (d.metadata.get("chunk_id"), d.metadata.get("source_file"),
             d.metadata.get("modality"), json.dumps(d.metadata), d.page_content)
            for d in documents
        ]
        self.conn.executemany(
            "INSERT INTO chunks(chunk_id, source_file, modality, meta, content) "
            "VALUES(?,?,?,?,?)", rows,
        )
        self.conn.commit()
        return len(rows)

    def delete_source(self, source_file: str) -> None:
        self.conn.execute("DELETE FROM chunks WHERE source_file=?", (source_file,))
        self.conn.commit()

    def clear(self) -> None:
        self.conn.execute("DELETE FROM chunks")
        self.conn.commit()

    def count(self) -> int:
        return self.conn.execute("SELECT count(*) FROM chunks").fetchone()[0]

    # ── retrieval ────────────────────────────────────────────────────────────────

    def search(self, query: str, k: int, modality: str | None = None) -> list[Document]:
        """Top-k BM25-ranked Documents (best first), optionally scoped to a modality."""
        match = _match_query(query)
        if not match:
            return []
        sql = ("SELECT meta, content FROM chunks WHERE chunks MATCH ?")
        params: list = [match]
        if modality:
            sql += " AND modality=?"
            params.append(modality)
        sql += " ORDER BY bm25(chunks) LIMIT ?"   # bm25(): lower = more relevant
        params.append(k)
        try:
            rows = self.conn.execute(sql, params).fetchall()
        except sqlite3.OperationalError:
            return []
        out: list[Document] = []
        for meta_json, content in rows:
            try:
                meta = json.loads(meta_json)
            except (json.JSONDecodeError, TypeError):
                meta = {}
            out.append(Document(page_content=content, metadata=meta))
        return out
