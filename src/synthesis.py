"""Assemble the final answer block: Answer / Sources / Source Type / Confidence.

Anti-hallucination guarantee: the LLM produces ONLY the answer body. Citations,
source type, and confidence are computed deterministically here from real
retrieved metadata and the routing outcome — the model can never fabricate them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import config
from src.schema import format_citation


@dataclass
class Evidence:
    """One unit of context handed to the LLM, with its origin for citation."""
    text: str
    citation: str            # e.g. 'report.pdf (Page 12)' or 'Example.com — https://...'
    origin: str              # 'Knowledge Base' | 'Internet'
    score: float = 0.0


def kb_chunk_to_evidence(chunk) -> Evidence:
    """Convert a RetrievedChunk into Evidence."""
    return Evidence(
        text=chunk.text,
        citation=format_citation(chunk.metadata),
        origin="Knowledge Base",
        score=float(getattr(chunk, "score", 0.0)),
    )


def web_result_to_evidence(result: dict[str, Any]) -> Evidence:
    """Convert a web result {title, url, snippet} into Evidence."""
    title = (result.get("title") or "Web source").strip()
    url = (result.get("url") or "").strip()
    citation = f"{title} — {url}" if url else title
    return Evidence(
        text=(result.get("snippet") or result.get("content") or "").strip(),
        citation=citation,
        origin="Internet",
        score=float(result.get("score", 0.0)),
    )


def build_context_block(evidence: list[Evidence]) -> str:
    """Numbered context with inline citation tags for the grounded prompt."""
    lines = []
    for i, ev in enumerate(evidence, 1):
        lines.append(f"[{i}] (source: {ev.citation})\n{ev.text}")
    return "\n\n".join(lines)


def collect_sources(evidence: list[Evidence]) -> list[str]:
    """Ordered, de-duplicated citation strings."""
    seen: set[str] = set()
    out: list[str] = []
    for ev in evidence:
        if ev.citation not in seen:
            seen.add(ev.citation)
            out.append(ev.citation)
    return out


def compute_source_type(origins: set[str]) -> str:
    """'Knowledge Base' | 'Internet' | 'Both' from the origins actually used."""
    has_kb = "Knowledge Base" in origins
    has_web = "Internet" in origins
    if has_kb and has_web:
        return "Both"
    if has_web:
        return "Internet"
    return "Knowledge Base"


def compute_confidence(evidence: list[Evidence], used_web: bool, is_refusal: bool,
                       groundedness: float | None = None) -> str:
    """High / Medium / Low from evidence strength, routing, and groundedness.

    Deliberately conservative so the label tracks answer correctness:
    - High   only for a strong (>= CONFIDENCE_TAU_HIGH), multi-chunk, KB-only match
             whose answer is actually grounded in the evidence.
    - Medium for a moderate match, or any web-sourced answer.
    - Low    for refusals, empty/weak evidence, or an answer that drifted from its
             evidence (groundedness < GROUNDEDNESS_LOW).

    `groundedness` = max cosine(answer, evidence). None = signal unavailable
    (e.g. embeddings failed) -> fall back to score-only behaviour.
    """
    if is_refusal or not evidence:
        return "Low"
    kb_scores = [ev.score for ev in evidence if ev.origin == "Knowledge Base"]
    top = max(kb_scores) if kb_scores else 0.0
    strong_support = sum(1 for s in kb_scores if s >= config.SUFFICIENCY_TAU_LOW)

    # An answer that doesn't match its own evidence is untrustworthy regardless
    # of how well retrieval scored.
    if groundedness is not None and groundedness < config.GROUNDEDNESS_LOW:
        return "Low"

    if not used_web:
        # (a) Firmly-grounded KB answer earns High on its own. Groundedness directly
        # measures "the answer is supported by retrieved evidence" and, unlike the
        # cross-encoder score, doesn't under-rate short facts (table rows, OCR,
        # transcripts) — which would otherwise be stuck at Medium despite being right.
        if groundedness is not None and groundedness >= config.CONFIDENCE_GROUNDED_HIGH:
            return "High"
        # (b) Strong retrieval that is at least adequately grounded (or, when the
        # groundedness signal is unavailable, corroborated by >= MIN_SUPPORT chunks).
        if top >= config.CONFIDENCE_TAU_HIGH:
            if groundedness is not None:
                if groundedness >= config.GROUNDEDNESS_MIN:
                    return "High"
            elif strong_support >= config.SUFFICIENCY_MIN_SUPPORT:
                return "High"
    if top >= config.CONFIDENCE_TAU_MED or (used_web and evidence):
        return "Medium"
    return "Low"


def is_refusal(answer_body: str) -> bool:
    """True if the model issued (something starting with) the canonical refusal."""
    norm = " ".join(answer_body.lower().split())
    ref = " ".join(config.REFUSAL_STRING.lower().split())
    return norm == ref or norm.startswith(ref)


def format_answer_block(answer_body: str, evidence: list[Evidence],
                        origins: set[str], used_web: bool,
                        groundedness: float | None = None) -> dict[str, Any]:
    """Return the structured result + a rendered text block."""
    refused = is_refusal(answer_body)
    sources = [] if refused else collect_sources(evidence)
    source_type = compute_source_type(origins) if not refused else "Knowledge Base"
    confidence = compute_confidence(evidence, used_web, refused, groundedness)

    lines = [f"Answer: {answer_body.strip()}", ""]
    if sources:
        lines.append("Sources:")
        lines.extend(f" * {s}" for s in sources)
        lines.append("")
    lines.append(f"Source Type: {source_type}")
    lines.append(f"Confidence: {confidence}")
    rendered = "\n".join(lines)

    return {
        "answer": answer_body.strip(),
        "sources": sources,
        "source_type": source_type,
        "confidence": confidence,
        "refused": refused,
        "rendered": rendered,
    }
