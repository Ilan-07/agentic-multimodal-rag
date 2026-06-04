import pytest

import config
from src.tools import web_search as ws


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WEB_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(config, "ENABLE_WEB_SEARCH", True)
    monkeypatch.setattr(config, "TAVILY_API_KEY", "tvly-test")
    monkeypatch.setattr(config, "TAVILY_MAX_RESULTS", 5)
    monkeypatch.setattr(config, "TAVILY_MAX_CALLS_PER_SESSION", 2)
    ws.reset_call_counter()


def _fake_tavily(monkeypatch, results):
    class FakeClient:
        def __init__(self, api_key=None): pass
        def search(self, **kwargs):
            return {"results": results}
    monkeypatch.setitem(__import__("sys").modules, "tavily",
                        type("m", (), {"TavilyClient": FakeClient}))


def test_disabled_raises(monkeypatch):
    monkeypatch.setattr(config, "ENABLE_WEB_SEARCH", False)
    with pytest.raises(ws.WebSearchError):
        ws.web_search("q", use_cache=False)


def test_missing_key_raises(monkeypatch):
    monkeypatch.setattr(config, "TAVILY_API_KEY", "")
    with pytest.raises(ws.WebSearchError):
        ws.web_search("q", use_cache=False)


def test_search_sorts_and_caches(monkeypatch):
    _fake_tavily(monkeypatch, [
        {"title": "low", "url": "u1", "content": "c1", "score": 0.2},
        {"title": "high", "url": "u2", "content": "c2", "score": 0.9},
    ])
    out = ws.web_search("hello world", use_cache=True)
    assert out[0]["title"] == "high"  # sorted by score desc
    # second call hits cache (does not increment counter)
    ws._CALLS_MADE = 999
    cached = ws.web_search("hello world", use_cache=True)
    assert cached[0]["title"] == "high"


def test_call_cap(monkeypatch):
    _fake_tavily(monkeypatch, [{"title": "t", "url": "u", "content": "c", "score": 1.0}])
    ws.web_search("q1", use_cache=False)
    ws.web_search("q2", use_cache=False)
    with pytest.raises(ws.WebSearchError):
        ws.web_search("q3", use_cache=False)  # cap = 2 reached


def test_tavily_exception_wrapped(monkeypatch):
    class BadClient:
        def __init__(self, api_key=None): pass
        def search(self, **k): raise RuntimeError("boom")
    monkeypatch.setitem(__import__("sys").modules, "tavily",
                        type("m", (), {"TavilyClient": BadClient}))
    with pytest.raises(ws.WebSearchError):
        ws.web_search("q", use_cache=False)


def test_corrupt_cache_ignored(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WEB_CACHE_DIR", str(tmp_path))
    path = ws._cache_path("q")
    path.write_text("not json")
    assert ws._read_cache("q") is None
