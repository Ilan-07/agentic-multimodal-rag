"""Deterministic, embedding-based metric functions for the eval harness.

No LLM-as-judge — every metric is reproducible across runs. Embeddings come
from the same local Ollama model the pipeline uses.
"""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

CTX_SIM_THRESHOLD = 0.5     # cosine threshold for "relevant" (nomic-embed-text scale)
TOKEN_OVERLAP_THRESHOLD = 0.6


def normalize(text: str) -> str:
    """SQuAD-style: lowercase, strip articles + punctuation, collapse whitespace."""
    text = text.lower()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def token_f1(pred: str, gold: str) -> float:
    p, g = normalize(pred).split(), normalize(gold).split()
    if not p or not g:
        return float(p == g)
    common = Counter(p) & Counter(g)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision, recall = same / len(p), same / len(g)
    return 2 * precision * recall / (precision + recall)


def token_set(text: str) -> set[str]:
    return set(normalize(text).split())


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z(0-9])", text.strip())
    return [p.strip() for p in parts if p.strip()]


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(a @ b / (na * nb))


# ── retrieval ─────────────────────────────────────────────────────────────────

def context_precision(ctx_vecs: np.ndarray, gold_vec: np.ndarray,
                      contexts: list[str], gold: str) -> float:
    """Fraction of retrieved chunks relevant to the ground truth."""
    if not contexts:
        return float("nan")
    gold_tokens = token_set(gold)
    relevant = 0
    for i, ctx in enumerate(contexts):
        if cosine(ctx_vecs[i], gold_vec) >= CTX_SIM_THRESHOLD:
            relevant += 1
        elif gold_tokens and len(gold_tokens & token_set(ctx)) / len(gold_tokens) >= TOKEN_OVERLAP_THRESHOLD:
            relevant += 1
    return relevant / len(contexts)


def context_recall(sent_vecs: np.ndarray, ctx_vecs: np.ndarray,
                   gold_sentences: list[str], contexts: list[str]) -> float:
    """Fraction of ground-truth sentences covered by at least one chunk."""
    if not gold_sentences or not contexts:
        return float("nan")
    covered = 0
    sims = sent_vecs @ ctx_vecs.T if len(ctx_vecs) else np.zeros((len(sent_vecs), 0))
    for s_idx, sent in enumerate(gold_sentences):
        if len(ctx_vecs) and (sims[s_idx] >= CTX_SIM_THRESHOLD).any():
            covered += 1
            continue
        s_tokens = token_set(sent)
        if s_tokens and any(
            len(s_tokens & token_set(c)) / len(s_tokens) >= TOKEN_OVERLAP_THRESHOLD
            for c in contexts
        ):
            covered += 1
    return covered / len(gold_sentences)


def _gold_source_relevance(citations: list[str], gold_sources: list[str]) -> list[int]:
    """1 if a retrieved citation matches any gold source (substring match), else 0."""
    rel = []
    for c in citations:
        hit = any(gs and (gs in c or c in gs) for gs in gold_sources)
        rel.append(1 if hit else 0)
    return rel


def hit_at_k(citations: list[str], gold_sources: list[str]) -> float:
    if not gold_sources:
        return float("nan")
    return 1.0 if any(_gold_source_relevance(citations, gold_sources)) else 0.0


def mrr(citations: list[str], gold_sources: list[str]) -> float:
    if not gold_sources:
        return float("nan")
    rel = _gold_source_relevance(citations, gold_sources)
    for i, r in enumerate(rel, 1):
        if r:
            return 1.0 / i
    return 0.0


def ndcg_at_k(citations: list[str], gold_sources: list[str]) -> float:
    if not gold_sources:
        return float("nan")
    rel = _gold_source_relevance(citations, gold_sources)
    dcg = sum(r / math.log2(i + 2) for i, r in enumerate(rel))
    # Ideal DCG = best possible ordering of the same relevance labels (sorted desc).
    # This guarantees dcg <= ideal, so the result stays in [0, 1].
    ideal = sum(r / math.log2(i + 2) for i, r in enumerate(sorted(rel, reverse=True)))
    return dcg / ideal if ideal else 0.0


# ── generation ────────────────────────────────────────────────────────────────

def faithfulness(ans_sent_vecs: np.ndarray, ctx_vecs: np.ndarray,
                 answer_sentences: list[str], contexts: list[str]) -> float:
    """Fraction of answer sentences supported by some retrieved context."""
    if not answer_sentences or not contexts or not len(ctx_vecs):
        return float("nan")
    supported = 0
    sims = ans_sent_vecs @ ctx_vecs.T
    for i, sent in enumerate(answer_sentences):
        if (sims[i] >= CTX_SIM_THRESHOLD).any():
            supported += 1
            continue
        s_tokens = token_set(sent)
        if s_tokens and any(
            len(s_tokens & token_set(c)) / len(s_tokens) >= TOKEN_OVERLAP_THRESHOLD
            for c in contexts
        ):
            supported += 1
    return supported / len(answer_sentences)


def citation_accuracy(predicted_sources: list[str], gold_sources: list[str]) -> float:
    """Recall of gold sources among the answer's cited sources (substring match)."""
    if not gold_sources:
        return float("nan")
    hits = sum(
        1 for gs in gold_sources
        if any(gs and (gs in ps or ps in gs) for ps in predicted_sources)
    )
    return hits / len(gold_sources)


# ── format compliance ──────────────────────────────────────────────────────────

_NUMBERED = re.compile(r"(?m)^\s*(?:step\s+)?\d+[.)]\s+\S", re.I)
_BULLET = re.compile(r"(?m)^\s*[-*]\s+\S")
_DATE = re.compile(r"\b(19|20)\d{2}\b|\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b", re.I)
_YES_NO = re.compile(r"^\s*[*_`'\"]*\s*(yes|no|partially)\b[\s\-:—]", re.I)
_CONTRAST = re.compile(r"\bwhereas\b|\bwhile\b|\bin contrast\b|\bunlike\b|\bcompared to\b|\b(?:vs|versus)\b", re.I)
_CAUSE = re.compile(r"->|→|\bbecause\b|\bso that\b|\bresults? in\b|\bleads? to\b", re.I)
_WHY = re.compile(r"\bbecause\b|\bdue to\b|\bin order to\b|\bso that\b|\bthe reason\b", re.I)
_NAME = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z.]+)+")


def check_format(answer: str, fmt: str) -> bool | None:
    """Loose shape check for a question-type. None if no check for `fmt`."""
    if not answer:
        return False
    n = len(split_sentences(answer))
    checks = {
        "YES_NO": lambda: bool(_YES_NO.match(answer)),
        "LIST": lambda: bool(_BULLET.search(answer)),
        "SUMMARY": lambda: 4 <= n <= 9,
        "WHEN": lambda: bool(_DATE.search(answer)),
        "HOW": lambda: bool(_NUMBERED.search(answer) or _CAUSE.search(answer)),
        "WHY": lambda: bool(_WHY.search(answer)),
        "COMPARE": lambda: bool(_CONTRAST.search(answer)),
        "WHAT": lambda: 1 <= n <= 6,
        "DEFINE": lambda: n <= 4,
        "WHO": lambda: bool(_NAME.search(answer)),
    }
    fn = checks.get(fmt)
    return fn() if fn else None


# ── confidence calibration ──────────────────────────────────────────────────────

_CONF_VALUE = {"High": 1.0, "Medium": 0.5, "Low": 0.0}


def calibration_error(confidences: list[str], correctness: list[float]) -> float:
    """Expected Calibration Error over the 3 discrete confidence buckets."""
    pairs = [(c, k) for c, k in zip(confidences, correctness) if c in _CONF_VALUE and k == k]
    if not pairs:
        return float("nan")
    total = len(pairs)
    ece = 0.0
    for level in _CONF_VALUE:
        bucket = [k for c, k in pairs if c == level]
        if not bucket:
            continue
        acc = sum(bucket) / len(bucket)
        ece += (len(bucket) / total) * abs(acc - _CONF_VALUE[level])
    return ece


def mean(xs: list[float]) -> float:
    xs = [x for x in xs if x == x]  # drop NaN
    return float(np.mean(xs)) if xs else float("nan")
