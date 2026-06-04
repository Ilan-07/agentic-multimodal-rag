import config
from src.tools.sufficiency import judge_sufficiency


def test_realtime_forces_insufficient(make_chunk):
    v = judge_sufficiency([make_chunk("x", score=0.99)], needs_realtime=True)
    assert not v.sufficient and "current" in v.reason.lower()


def test_no_chunks_insufficient():
    v = judge_sufficiency([], needs_realtime=False)
    assert not v.sufficient


def test_strong_match_sufficient(make_chunk):
    chunks = [make_chunk("a", score=0.9), make_chunk("b", score=0.6)]
    v = judge_sufficiency(chunks)
    assert v.sufficient
    assert v.support_count >= config.SUFFICIENCY_MIN_SUPPORT


def test_below_floor_insufficient(make_chunk):
    v = judge_sufficiency([make_chunk("a", score=0.1)])
    assert not v.sufficient and "floor" in v.reason.lower()


def test_ambiguous_band_insufficient(make_chunk):
    # top above floor but below high, or not enough support
    v = judge_sufficiency([make_chunk("a", score=0.4)])
    assert not v.sufficient
