import sys
import types


def _stub_chatollama(monkeypatch, content, capture=None):
    class FakeChat:
        def __init__(self, model=None, base_url=None, temperature=0):
            self.model = model

        def invoke(self, messages):
            if capture is not None:
                capture.append(messages)
            return types.SimpleNamespace(content=content)

    monkeypatch.setitem(sys.modules, "langchain_ollama",
                        types.SimpleNamespace(ChatOllama=FakeChat))


def test_get_llm_cached(monkeypatch):
    import src.agents.llm as L
    monkeypatch.setattr(L, "_LLM", None)
    _stub_chatollama(monkeypatch, "x")
    a = L.get_llm()
    b = L.get_llm()
    assert a is b
    assert a.model.startswith("qwen2.5") or a.model.startswith("ollama") or a.model


def test_llm_complete_returns_stripped_content(monkeypatch):
    import src.agents.llm as L
    monkeypatch.setattr(L, "_LLM", None)
    _stub_chatollama(monkeypatch, "  the answer  ")
    assert L.llm_complete("hi") == "the answer"


def test_llm_complete_includes_system(monkeypatch):
    import src.agents.llm as L
    monkeypatch.setattr(L, "_LLM", None)
    cap = []
    _stub_chatollama(monkeypatch, "ok", capture=cap)
    L.llm_complete("the question", system="SYS")
    msgs = cap[0]
    assert msgs[0] == ("system", "SYS")
    assert msgs[-1] == ("human", "the question")
