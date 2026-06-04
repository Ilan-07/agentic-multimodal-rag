import sys
import types

import pytest

from langchain_core.documents import Document


class FakeChromaStore:
    """Minimal in-memory stand-in for langchain_chroma.Chroma."""
    def __init__(self, **kwargs):
        self._docs: dict[str, Document] = {}

    def add_documents(self, docs, ids=None):
        for d, i in zip(docs, ids):
            self._docs[i] = d

    def delete(self, ids=None, where=None):
        if ids is not None:
            for i in ids:
                self._docs.pop(i, None)
        elif where:
            key, val = next(iter(where.items()))
            for i in [i for i, d in self._docs.items() if d.metadata.get(key) == val]:
                self._docs.pop(i, None)

    def get(self, include=None):
        ids = list(self._docs)
        return {"ids": ids,
                "documents": [self._docs[i].page_content for i in ids],
                "metadatas": [self._docs[i].metadata for i in ids]}


@pytest.fixture
def kb(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "langchain_chroma",
                        types.SimpleNamespace(Chroma=lambda **k: FakeChromaStore(**k)))
    from src.vectorstore import KnowledgeBase
    # Real FTS5 lexical index in a temp dir; fake Chroma for the dense side.
    return KnowledgeBase(persist_dir=str(tmp_path / "kb"), embeddings=object())


def _doc(text, cid, source="f.txt", **extra):
    meta = {"chunk_id": cid, "source_file": source, "modality": "text", **extra}
    return Document(page_content=text, metadata=meta)


def test_add_and_count(kb):
    n = kb.add([_doc("a", "c1"), _doc("b", "c2")])
    assert n == 2
    assert kb.count() == 2


def test_reingest_replaces_source(kb):
    kb.add([_doc("old fact", "c1", source="f.txt")])
    kb.add([_doc("new fact one", "c2", source="f.txt"),
            _doc("new fact two", "c3", source="f.txt")])
    # Lexical store reflects the replacement (no stale 'old' chunk).
    assert kb.lexical.count() == 2
    hits = [d.page_content for d in kb.lexical_search("fact", k=10)]
    assert "old fact" not in hits
    assert set(hits) == {"new fact one", "new fact two"}


def test_lexical_search_bm25(kb):
    kb.add([_doc("the sr7 robot has a payload of 85 kilograms", "c1"),
            _doc("rotterdam office working hours nine to five", "c2")])
    hits = kb.lexical_search("payload kilograms", k=5)
    assert hits and hits[0].metadata["chunk_id"] == "c1"


def test_lexical_modality_filter(kb):
    kb.add([_doc("poster about research titles", "c1", source="p.png", modality="image"),
            _doc("robot payload text", "c2", source="t.txt", modality="text")])
    hits = kb.lexical_search("research robot", k=5, modality="image")
    assert [h.metadata["chunk_id"] for h in hits] == ["c1"]


def test_sources_distinct(kb):
    kb.add([_doc("a", "c1", source="x.txt"), _doc("b", "c2", source="y.txt")])
    assert kb.sources() == ["x.txt", "y.txt"]


def test_clear(kb):
    kb.add([_doc("a", "c1")])
    kb.clear()
    assert kb.count() == 0


def test_add_empty_returns_zero(kb):
    assert kb.add([]) == 0
