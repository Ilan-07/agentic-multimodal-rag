import types

import pytest

from src.errors import IngestError
from src.pipeline import Pipeline, get_pipeline


class FakeKB:
    def __init__(self):
        self.added = []
        self._sources = []

    def add(self, chunks):
        self.added.extend(chunks)
        return len(chunks)

    def clear(self):
        self.added = []

    def sources(self):
        return self._sources

    def count(self):
        return len(self.added)


class FakeRetriever:
    def __init__(self):
        self.refreshed = 0

    def refresh(self):
        self.refreshed += 1


def _pipe():
    return Pipeline(kb=FakeKB(), retriever=FakeRetriever())


def test_ingest(monkeypatch):
    monkeypatch.setattr("src.pipeline.load_any", lambda p: ["d1", "d2"])
    monkeypatch.setattr("src.pipeline.chunk_documents", lambda docs: ["c1", "c2", "c3"])
    pipe = _pipe()
    summary = pipe.ingest("/x/handbook.pdf")
    assert summary["filename"] == "handbook.pdf"
    assert summary["modality"] == "pdf"
    assert summary["n_chunks"] == 3
    assert pipe.retriever.refreshed == 1


def test_ingest_many_collects_errors(monkeypatch):
    def fake_load(p):
        if "bad" in p:
            raise IngestError("nope")
        return ["d"]
    monkeypatch.setattr("src.pipeline.load_any", fake_load)
    monkeypatch.setattr("src.pipeline.chunk_documents", lambda docs: ["c"])
    pipe = _pipe()
    out = pipe.ingest_many(["/ok.txt", "/bad.txt"])
    assert out[0]["n_chunks"] == 1
    assert "error" in out[1]


def test_ask_empty_raises():
    with pytest.raises(ValueError):
        _pipe().ask("   ")


def test_ask_returns_structured(monkeypatch):
    fake_state = types.SimpleNamespace(
        answer="42", sources=["f.pdf (Page 1)"], source_type="Knowledge Base",
        confidence="High", refused=False, rendered="Answer: 42",
        decision="sufficient", used_web=False, analysis={"question_class": "WHAT"},
        context_texts=["ctx"], context_citations=["f.pdf (Page 1)"], trace=["t"])
    monkeypatch.setattr("src.flow.run_flow", lambda retriever, q: fake_state)
    out = _pipe().ask("What is x?")
    assert out["answer"] == "42"
    assert out["source_type"] == "Knowledge Base"
    assert out["contexts"] == ["ctx"]
    assert "latency_sec" in out


def test_clear_and_helpers():
    pipe = _pipe()
    pipe.kb.added = ["a"]
    pipe.clear()
    assert pipe.chunk_count() == 0
    assert pipe.sources() == []


def test_get_pipeline_singleton(monkeypatch):
    import src.pipeline as P
    monkeypatch.setattr(P, "_PIPELINE", None)
    monkeypatch.setattr(P, "Pipeline", lambda: "INSTANCE")
    assert get_pipeline() == "INSTANCE"
    assert get_pipeline() == "INSTANCE"  # cached
