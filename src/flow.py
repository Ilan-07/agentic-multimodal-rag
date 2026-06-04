"""LangGraph orchestration of the agentic RAG workflow.

    START → analyze → evaluate ─(router)─► research → finalize → END
                                  └────────────────► finalize → END

Nodes:
  analyze   QueryAnalyst (heuristic by default) + hybrid KB retrieval
  evaluate  deterministic SufficiencyTool → decision + include_kb
  research  Tavily web search + WebResearcher distillation (insufficient branch)
  finalize  ContextFusion + AnswerSynthesizer + deterministic Sources/Type/Confidence

Retrieved chunks (non-serializable) live in the graph state dict in-memory.
`run_flow` returns a `RAGState` pydantic model so callers keep attribute access.
"""

from __future__ import annotations

from typing import Any, TypedDict

from pydantic import BaseModel, Field

import config
from src.agents.answer_synthesizer import synthesize_answer_body
from src.agents.query_analyst import run_query_analysis
from src.agents.web_researcher import distill_web_results
from src.fusion import fuse_context
from src.prompts import infer_modality_hint
from src.synthesis import build_context_block, format_answer_block, is_refusal
from src.tools.sufficiency import judge_sufficiency
from src.tools.web_search import WebSearchError, web_search


def _groundedness(answer: str, evidence_texts: list[str]) -> float | None:
    """Max cosine(answer, evidence) — how well the answer is supported.

    Best-effort: one embedding batch via Ollama. Returns None on any failure
    (e.g. embeddings unavailable) so confidence falls back to score-only.
    """
    if not answer.strip() or not evidence_texts:
        return None
    try:
        import numpy as np

        from src.embeddings import get_raw_embeddings

        # Raw (un-prefixed) embeddings: groundedness is a symmetric answer-vs-evidence
        # similarity, so a shared task prefix would only add a common-mode component.
        vecs = np.array(get_raw_embeddings().embed_documents([answer] + evidence_texts))
        a, ctx = vecs[0], vecs[1:]
        na = np.linalg.norm(a)
        if na == 0:
            return None
        sims = ctx @ a / (np.linalg.norm(ctx, axis=1) * na + 1e-9)
        return float(np.max(sims))
    except Exception:
        return None


class RAGState(BaseModel):
    """Structured result returned to callers (pipeline.ask, eval)."""
    question: str = ""
    analysis: dict = Field(default_factory=dict)
    decision: str = ""
    reason: str = ""
    top_score: float = 0.0
    include_kb: bool = False
    used_web: bool = False
    web_results: list = Field(default_factory=list)
    answer: str = ""
    sources: list = Field(default_factory=list)
    source_type: str = ""
    confidence: str = ""
    rendered: str = ""
    refused: bool = False
    context_texts: list = Field(default_factory=list)
    context_citations: list = Field(default_factory=list)
    trace: list = Field(default_factory=list)


class _GraphState(TypedDict, total=False):
    """Internal LangGraph state (mutable dict passed between nodes)."""
    question: str
    analysis: dict
    chunks: list           # list[RetrievedChunk], in-memory only
    decision: str
    reason: str
    top_score: float
    include_kb: bool
    _branch: str
    used_web: bool
    web_results: list
    answer: str
    sources: list
    source_type: str
    confidence: str
    rendered: str
    refused: bool
    context_texts: list
    context_citations: list
    trace: list


def _build_graph(retriever):
    """Compile the LangGraph for one retriever. Nodes close over `retriever`."""
    from langgraph.graph import END, START, StateGraph

    def analyze(state: _GraphState) -> dict:
        q = state["question"]
        analysis = run_query_analysis(q)
        query = analysis.get("expanded_query", q)
        # (#1) Scope retrieval to a modality the query explicitly names (poster /
        # video / recording), so an unrelated document can't out-rank it.
        hint = infer_modality_hint(q)
        chunks = retriever.retrieve(query, modality=hint)
        # (#2) Transcript/frame results are short segments — pull more so synthesis
        # sees enough of the recording to answer completely.
        segmented = sum(1 for c in chunks
                        if c.metadata.get("category") in ("Transcript", "FrameText"))
        if chunks and segmented / len(chunks) >= 0.5:
            chunks = retriever.retrieve(query, k=config.SEGMENT_K, modality=hint)
        top = max((float(getattr(c, "score", 0.0)) for c in chunks), default=0.0)
        trace = [f"analyze: class={analysis.get('question_class')} "
                 f"realtime={analysis.get('needs_realtime')} "
                 f"modality={hint or 'any'} | retrieve: "
                 f"{len(chunks)} chunks, top={top:.3f}"]
        return {"analysis": analysis, "chunks": chunks, "top_score": top, "trace": trace}

    def evaluate(state: _GraphState) -> dict:
        verdict = judge_sufficiency(
            state["chunks"], state["analysis"].get("needs_realtime", False)
        )
        include_kb = verdict.sufficient or verdict.top_score >= config.SUFFICIENCY_TAU_LOW
        decision = "sufficient" if verdict.sufficient else "insufficient"
        web_on = config.ENABLE_WEB_SEARCH and bool(config.TAVILY_API_KEY)
        branch = "answer" if verdict.sufficient or not web_on else "web"
        note = (f"route: {decision} ({verdict.reason}) -> "
                f"{'web' if branch == 'web' else 'answer'}")
        return {"decision": decision, "reason": verdict.reason,
                "include_kb": include_kb, "_branch": branch,
                "trace": state.get("trace", []) + [note]}

    def route(state: _GraphState) -> str:
        return state.get("_branch", "answer")  # set by evaluate

    def research(state: _GraphState) -> dict:
        query = state["analysis"].get("expanded_query", state["question"])
        try:
            raw = web_search(query)
            results = distill_web_results(state["question"], raw)
            note = f"research: {len(results)} web results"
        except WebSearchError as exc:
            results = []
            note = f"research: web unavailable ({exc})"
        return {"used_web": True, "web_results": results,
                "trace": state.get("trace", []) + [note]}

    def finalize(state: _GraphState) -> dict:
        kb_chunks = state["chunks"] if state.get("include_kb") else []
        evidence = fuse_context(kb_chunks, state.get("web_results", []))
        context_block = build_context_block(evidence)
        cls = state["analysis"].get("question_class", "DEFAULT")
        body = synthesize_answer_body(state["question"], context_block, cls)
        origins = {ev.origin for ev in evidence}
        grounded = None if is_refusal(body) else _groundedness(
            body, [ev.text for ev in evidence])
        result = format_answer_block(body, evidence, origins,
                                     state.get("used_web", False), groundedness=grounded)
        note = (f"finalize: {len(evidence)} evidence | {result['source_type']} | "
                f"{result['confidence']}{' | refused' if result['refused'] else ''}")
        return {
            "answer": result["answer"], "sources": result["sources"],
            "source_type": result["source_type"], "confidence": result["confidence"],
            "refused": result["refused"], "rendered": result["rendered"],
            "context_texts": [ev.text for ev in evidence],
            "context_citations": [ev.citation for ev in evidence],
            "trace": state.get("trace", []) + [note],
        }

    g = StateGraph(_GraphState)
    g.add_node("analyze", analyze)
    g.add_node("evaluate", evaluate)
    g.add_node("research", research)
    g.add_node("finalize", finalize)
    g.add_edge(START, "analyze")
    g.add_edge("analyze", "evaluate")
    g.add_conditional_edges("evaluate", route, {"web": "research", "answer": "finalize"})
    g.add_edge("research", "finalize")
    g.add_edge("finalize", END)
    return g.compile()


def run_flow(retriever, question: str) -> RAGState:
    """Run the graph for one question; return the final state as a RAGState."""
    graph = _build_graph(retriever)
    final: dict[str, Any] = graph.invoke({"question": question, "trace": []})
    fields = set(RAGState.model_fields)
    return RAGState(**{k: v for k, v in final.items() if k in fields})
