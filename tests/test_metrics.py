import numpy as np

from eval import metrics as M


def test_token_f1():
    assert M.token_f1("the cat sat", "a cat sat") == 1.0  # articles stripped
    assert M.token_f1("dog", "cat") == 0.0
    assert M.token_f1("", "") == 1.0


def test_cosine():
    a, b = np.array([1.0, 0.0]), np.array([1.0, 0.0])
    assert M.cosine(a, b) == 1.0
    assert M.cosine(np.zeros(2), b) == 0.0


def test_context_precision_token_fallback():
    contexts = ["the sr7 payload is 85 kilograms", "totally unrelated"]
    ctx_vecs = np.zeros((2, 3))  # force cosine path to fail -> token fallback
    gold_vec = np.zeros(3)
    cp = M.context_precision(ctx_vecs, gold_vec, contexts, "sr7 payload 85 kilograms")
    assert 0.0 < cp <= 1.0


def test_ranking_metrics():
    cites = ["other.pdf (Page 1)", "aurora_handbook.txt", "x"]
    gold = ["aurora_handbook.txt"]
    assert M.hit_at_k(cites, gold) == 1.0
    assert M.mrr(cites, gold) == 0.5  # gold at rank 2
    assert M.ndcg_at_k(cites, gold) > 0
    assert M.hit_at_k(["none"], gold) == 0.0


def test_citation_accuracy():
    assert M.citation_accuracy(["aurora_handbook.txt (Page 1)"], ["aurora_handbook.txt"]) == 1.0
    assert M.citation_accuracy(["other"], ["aurora_handbook.txt"]) == 0.0


def test_check_format():
    assert M.check_format("- a\n- b", "LIST") is True
    assert M.check_format("no bullets here", "LIST") is False
    assert M.check_format("YES - it works", "YES_NO") is True
    assert M.check_format("anything", "UNKNOWN_TYPE") is None


def test_calibration_error():
    # perfectly calibrated: High->correct, Low->incorrect
    ece = M.calibration_error(["High", "Low"], [1.0, 0.0])
    assert ece == 0.0
    bad = M.calibration_error(["High"], [0.0])  # confident but wrong
    assert bad == 1.0


def test_mean_drops_nan():
    assert M.mean([1.0, float("nan"), 3.0]) == 2.0
    assert M.mean([]) != M.mean([])  # NaN
