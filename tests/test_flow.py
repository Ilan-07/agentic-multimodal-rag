"""Flow tests against the real LangGraph StateGraph.

LangGraph is light enough to run in tests, so we build the actual graph and only
stub the leaf functions (agents + web search) and the retriever — exercising the
real analyze→evaluate→(research|finalize) routing.
"""

import pytest

import config


class FakeRetriever:
    def __init__(self, chunks):
        self._chunks = chunks

    def retrieve(self, query, k=None, pool=None, modality=None):
        return self._chunks


@pytest.fixture
def patch_agents(monkeypatch):
    monkeypatch.setattr("src.flow.run_query_analysis",
                        lambda q: {"question_class": "WHAT", "needs_realtime": False,
                                   "expanded_query": q})
    monkeypatch.setattr("src.flow.synthesize_answer_body",
                        lambda q, ctx, cls: "The payload is 85 kg." if ctx.strip() else config.REFUSAL_STRING)


def test_sufficient_branch_kb_only(monkeypatch, patch_agents, make_chunk):
    monkeypatch.setattr(config, "ENABLE_WEB_SEARCH", True)
    monkeypatch.setattr(config, "TAVILY_API_KEY", "tvly-x")
    called = {"web": False}
    monkeypatch.setattr("src.flow.web_search",
                        lambda q: called.__setitem__("web", True) or [])
    from src.flow import run_flow

    chunks = [make_chunk("payload 85 kg", score=0.9, page=1),
              make_chunk("more", score=0.7, page=2)]
    state = run_flow(FakeRetriever(chunks), "What is the payload?")
    assert state.decision == "sufficient"
    assert state.used_web is False
    assert called["web"] is False
    assert state.source_type == "Knowledge Base"
    assert "85 kg" in state.answer


def test_insufficient_triggers_web(monkeypatch, patch_agents, make_chunk):
    monkeypatch.setattr(config, "ENABLE_WEB_SEARCH", True)
    monkeypatch.setattr(config, "TAVILY_API_KEY", "tvly-x")
    monkeypatch.setattr("src.flow.web_search",
                        lambda q: [{"title": "T", "url": "http://x", "snippet": "external fact"}])
    monkeypatch.setattr("src.flow.distill_web_results", lambda q, raw: raw)
    from src.flow import run_flow

    chunks = [make_chunk("weak", score=0.15, page=1)]
    state = run_flow(FakeRetriever(chunks), "What is the payload?")
    assert state.decision == "insufficient"
    assert state.used_web is True
    assert state.source_type in ("Internet", "Both")


def test_insufficient_no_web_configured(monkeypatch, patch_agents, make_chunk):
    monkeypatch.setattr(config, "ENABLE_WEB_SEARCH", False)
    from src.flow import run_flow

    chunks = [make_chunk("weak", score=0.15, page=1)]
    state = run_flow(FakeRetriever(chunks), "What is the payload?")
    assert state.decision == "insufficient"
    assert state.used_web is False


def test_web_unavailable_handled(monkeypatch, patch_agents, make_chunk):
    monkeypatch.setattr(config, "ENABLE_WEB_SEARCH", True)
    monkeypatch.setattr(config, "TAVILY_API_KEY", "tvly-x")
    from src.flow import run_flow
    from src.tools.web_search import WebSearchError

    def boom(q):
        raise WebSearchError("cap reached")
    monkeypatch.setattr("src.flow.web_search", boom)
    chunks = [make_chunk("weak", score=0.15, page=1)]
    state = run_flow(FakeRetriever(chunks), "What is the payload?")
    assert state.used_web is True
    assert state.web_results == []


def test_trace_records_each_step(monkeypatch, patch_agents, make_chunk):
    monkeypatch.setattr(config, "ENABLE_WEB_SEARCH", False)
    from src.flow import run_flow

    chunks = [make_chunk("payload 85 kg", score=0.9, page=1),
              make_chunk("more", score=0.7, page=2)]
    state = run_flow(FakeRetriever(chunks), "What is the payload?")
    joined = " ".join(state.trace)
    assert "analyze" in joined and "route" in joined and "finalize" in joined
