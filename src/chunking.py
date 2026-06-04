"""Chunking: keep structured/timestamped units atomic, split only long prose.

Loaders already emit reasonably sized units (title-bounded text, atomic tables
and rows, per-segment transcripts). This pass only re-splits oversized prose
chunks so a stray giant element can't blow past the model's context window.
A small self-contained recursive splitter avoids an extra dependency.
"""

from __future__ import annotations

from langchain_core.documents import Document

import config
from src.schema import make_chunk_id

# Units that must never be split mid-element.
_ATOMIC = frozenset({"Table", "TableRow", "ListItem", "Transcript", "FrameText", "OCR"})

_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def _recursive_split(text: str, size: int, overlap: int) -> list[str]:
    """Split `text` into <= size pieces, preferring high-level separators."""
    if len(text) <= size:
        return [text]

    for sep in _SEPARATORS:
        if sep == "":
            # Hard character window as the last resort.
            return [text[i:i + size] for i in range(0, len(text), max(1, size - overlap))]
        parts = text.split(sep)
        if len(parts) == 1:
            continue
        chunks: list[str] = []
        current = ""
        for part in parts:
            candidate = part if not current else current + sep + part
            if len(candidate) <= size:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                # The part itself may still be too big -> recurse.
                if len(part) > size:
                    chunks.extend(_recursive_split(part, size, overlap))
                    current = ""
                else:
                    current = part
        if current:
            chunks.append(current)
        # Re-merge tiny trailing fragments by applying overlap stitching.
        return _apply_overlap(chunks, overlap)
    return [text]


def _apply_overlap(chunks: list[str], overlap: int) -> list[str]:
    """Prefix each chunk (after the first) with the tail of the previous one."""
    if overlap <= 0 or len(chunks) <= 1:
        return chunks
    out = [chunks[0]]
    for prev, cur in zip(chunks, chunks[1:]):
        tail = prev[-overlap:]
        out.append((tail + " " + cur).strip())
    return out


def chunk_documents(
    docs: list[Document],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Document]:
    """Return chunk-sized Documents, preserving metadata and atomic units."""
    size = chunk_size if chunk_size is not None else config.CHUNK_SIZE
    overlap = chunk_overlap if chunk_overlap is not None else config.CHUNK_OVERLAP

    out: list[Document] = []
    for doc in docs:
        category = doc.metadata.get("category")
        if category in _ATOMIC or len(doc.page_content) <= size:
            out.append(doc)
            continue
        source = doc.metadata.get("source_file", "doc")
        base_id = doc.metadata.get("chunk_id", source)
        for i, piece in enumerate(_recursive_split(doc.page_content, size, overlap)):
            meta = dict(doc.metadata)
            meta["chunk_id"] = make_chunk_id(f"{source}#{base_id}", i, piece)
            out.append(Document(page_content=piece, metadata=meta))
    return out
