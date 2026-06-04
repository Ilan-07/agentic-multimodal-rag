import config
from src import synthesis
from src.synthesis import Evidence


def test_compute_source_type():
    assert synthesis.compute_source_type({"Knowledge Base"}) == "Knowledge Base"
    assert synthesis.compute_source_type({"Internet"}) == "Internet"
    assert synthesis.compute_source_type({"Knowledge Base", "Internet"}) == "Both"
    assert synthesis.compute_source_type(set()) == "Knowledge Base"


def test_is_refusal():
    assert synthesis.is_refusal(config.REFUSAL_STRING)
    assert synthesis.is_refusal(config.REFUSAL_STRING + " The doc lacks it.")
    assert not synthesis.is_refusal("The answer is 42.")


def test_compute_confidence_levels():
    strong = [Evidence("t", "c1", "Knowledge Base", 0.8),
              Evidence("t", "c2", "Knowledge Base", 0.7)]
    assert synthesis.compute_confidence(strong, used_web=False, is_refusal=False) == "High"
    assert synthesis.compute_confidence(strong, used_web=False, is_refusal=True) == "Low"
    web = [Evidence("t", "c", "Internet", 0.0)]
    assert synthesis.compute_confidence(web, used_web=True, is_refusal=False) == "Medium"
    weak = [Evidence("t", "c", "Knowledge Base", 0.2)]
    assert synthesis.compute_confidence(weak, used_web=False, is_refusal=False) == "Low"
    # Mid-strength KB match (between MED and HIGH thresholds) is Medium, not High.
    mid = [Evidence("t", "c1", "Knowledge Base", 0.6),
           Evidence("t", "c2", "Knowledge Base", 0.55)]
    assert synthesis.compute_confidence(mid, used_web=False, is_refusal=False) == "Medium"


def test_confidence_groundedness_gates_high():
    strong = [Evidence("t", "c1", "Knowledge Base", 0.8),
              Evidence("t", "c2", "Knowledge Base", 0.7)]
    # Well-grounded strong match -> High
    assert synthesis.compute_confidence(strong, False, False, groundedness=0.8) == "High"
    # Strong retrieval but answer poorly grounded -> demoted below High
    assert synthesis.compute_confidence(strong, False, False, groundedness=0.45) == "Medium"
    # Answer clearly ungrounded (drifted) -> forced Low
    assert synthesis.compute_confidence(strong, False, False, groundedness=0.2) == "Low"
    # None (signal unavailable) -> falls back to needing >= MIN_SUPPORT chunks
    assert synthesis.compute_confidence(strong, False, False, groundedness=None) == "High"


def test_confidence_single_strong_grounded_chunk_earns_high():
    # One decisive, well-grounded chunk (e.g. a table-row fact) -> High,
    # even though it's the only strong supporting chunk.
    single = [Evidence("t", "c1", "Knowledge Base", 0.85)]
    assert synthesis.compute_confidence(single, False, False, groundedness=0.8) == "High"
    # ...but without the groundedness signal, a lone chunk stays Medium (no corroboration).
    assert synthesis.compute_confidence(single, False, False, groundedness=None) == "Medium"


def test_confidence_grounded_short_fact_earns_high_despite_mid_rerank():
    # Short facts (table rows / OCR) get a mid-band rerank score but are firmly
    # grounded -> High (the fix for systematic under-confidence on short facts).
    midband = [Evidence("Metric: Market Size; Sales: $50 Billion", "pdf (Page 9)",
                        "Knowledge Base", 0.55)]
    assert synthesis.compute_confidence(midband, False, False, groundedness=0.93) == "High"
    # Mid retrieval + only moderate groundedness stays Medium.
    assert synthesis.compute_confidence(midband, False, False, groundedness=0.55) == "Medium"


def test_collect_sources_dedup():
    ev = [Evidence("a", "f.pdf (Page 1)", "Knowledge Base"),
          Evidence("b", "f.pdf (Page 1)", "Knowledge Base"),
          Evidence("c", "g.pdf (Page 2)", "Knowledge Base")]
    assert synthesis.collect_sources(ev) == ["f.pdf (Page 1)", "g.pdf (Page 2)"]


def test_kb_and_web_evidence_converters(make_chunk):
    ev = synthesis.kb_chunk_to_evidence(make_chunk("hello", page=3, source_file="r.pdf"))
    assert ev.origin == "Knowledge Base" and "r.pdf (Page 3)" == ev.citation
    web = synthesis.web_result_to_evidence({"title": "T", "url": "http://x", "snippet": "s"})
    assert web.origin == "Internet" and web.citation == "T — http://x"


def test_format_answer_block_full():
    ev = [Evidence("t", "r.pdf (Page 1)", "Knowledge Base", 0.8),
          Evidence("t2", "r.pdf (Page 1)", "Knowledge Base", 0.7)]
    out = synthesis.format_answer_block("The payload is 85 kg.", ev,
                                        {"Knowledge Base"}, used_web=False)
    assert out["source_type"] == "Knowledge Base"
    assert out["confidence"] == "High"
    assert out["sources"] == ["r.pdf (Page 1)"]
    assert "Answer: The payload is 85 kg." in out["rendered"]
    assert "Source Type: Knowledge Base" in out["rendered"]
    assert "Confidence: High" in out["rendered"]


def test_format_answer_block_refusal_has_no_sources():
    ev = [Evidence("t", "r.pdf (Page 1)", "Knowledge Base", 0.1)]
    out = synthesis.format_answer_block(config.REFUSAL_STRING, ev, {"Knowledge Base"}, False)
    assert out["refused"] is True
    assert out["sources"] == []
    assert out["confidence"] == "Low"


def test_build_context_block_numbers_entries():
    ev = [Evidence("first", "a (Page 1)", "Knowledge Base"),
          Evidence("second", "b — http://x", "Internet")]
    block = synthesis.build_context_block(ev)
    assert "[1] (source: a (Page 1))" in block
    assert "[2] (source: b — http://x)" in block
