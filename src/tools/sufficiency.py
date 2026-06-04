"""Deterministic retrieval-sufficiency judge (the flow's @router brain).

Decides whether the KB retrieval is enough to answer, or whether to fall back to
web search. Cheap and reproducible — no LLM call. The narrow ambiguous band is
where an optional LLM grader *could* be consulted, but by default we treat the
band conservatively (lean toward web when web is enabled).
"""

from __future__ import annotations

from dataclasses import dataclass

import config


@dataclass
class SufficiencyVerdict:
    sufficient: bool
    reason: str
    top_score: float
    support_count: int


def judge_sufficiency(chunks, needs_realtime: bool = False) -> SufficiencyVerdict:
    """Score retrieved chunks against the configured thresholds.

    Sufficient  := top_score >= TAU_HIGH AND (#chunks with score >= TAU_LOW) >= MIN_SUPPORT
    Insufficient := needs_realtime, OR no chunks, OR top_score < TAU_LOW,
                    OR not enough supporting chunks.
    """
    if needs_realtime:
        return SufficiencyVerdict(False, "Question asks for current/live information.", 0.0, 0)
    if not chunks:
        return SufficiencyVerdict(False, "No relevant chunks retrieved.", 0.0, 0)

    scores = [float(getattr(c, "score", 0.0)) for c in chunks]
    top = max(scores)
    support = sum(1 for s in scores if s >= config.SUFFICIENCY_TAU_LOW)

    if top >= config.SUFFICIENCY_TAU_HIGH and support >= config.SUFFICIENCY_MIN_SUPPORT:
        return SufficiencyVerdict(True, "Strong, well-supported KB match.", top, support)
    if top < config.SUFFICIENCY_TAU_LOW:
        return SufficiencyVerdict(False, "Top match below relevance floor.", top, support)
    # Ambiguous band: partial evidence. Conservative default -> insufficient.
    return SufficiencyVerdict(
        False, "Partial/low-confidence KB evidence; seeking corroboration.", top, support
    )
