import pytest

from src import prompts


@pytest.mark.parametrize("q,cls", [
    ("Summarize the document", "SUMMARY"),
    ("Compare A and B", "COMPARE"),
    ("What is the difference between X and Y?", "COMPARE"),
    ("List all offices", "LIST"),
    ("Define entropy", "DEFINE"),
    ("What does API mean?", "DEFINE"),
    ("Is the sky blue?", "YES_NO"),
    ("Who founded it?", "WHO"),
    ("When was it built?", "WHEN"),
    ("Where is it?", "WHERE"),
    ("Why did it fail?", "WHY"),
    ("How do I reset it?", "HOW"),
    ("What is the payload?", "WHAT"),
    ("Tell me about cats", "DEFAULT"),
])
def test_classify_question(q, cls):
    assert prompts.classify_question(q) == cls


@pytest.mark.parametrize("q,expected", [
    ("What is the latest iPhone?", True),
    ("Who is the current president?", True),
    ("Stock price of ACME today", True),
    ("What is the SR-7 payload?", False),
])
def test_needs_realtime(q, expected):
    assert prompts.needs_realtime(q) is expected


@pytest.mark.parametrize("q,expected", [
    ("What is shown in the video?", "video"),
    ("What does the poster say?", "image"),
    ("What is in the photo?", "image"),
    ("What was said in the recording?", "audio"),
    ("What does the poem describe?", "audio"),
    ("Who founded the company?", None),
    ("What is the payload?", None),
])
def test_infer_modality_hint(q, expected):
    assert prompts.infer_modality_hint(q) == expected


def test_format_rules_cover_all_classes():
    for label, _ in prompts._QUESTION_TYPE_PATTERNS:
        assert label in prompts.FORMAT_RULES
    assert "DEFAULT" in prompts.FORMAT_RULES


def test_qa_prompt_formats():
    out = prompts.QA_SYSTEM_PROMPT.format(format_rules="be terse", context="ctx")
    assert "be terse" in out and "ctx" in out
    assert prompts.config.REFUSAL_STRING in out
