import math

import numpy as np

from gabrag.metrics import (aurc, auroc, brier, ece, exact_match, high_low_split, normalize,
                            risk_coverage, token_f1)


def test_normalize_and_em():
    assert normalize("The  Eiffel Tower!") == "eiffel tower"
    assert exact_match("the Chief of Protocol.", "Chief of Protocol") == 1.0
    assert exact_match("Wichita, Kansas", "Wichita") == 0.0


def test_token_f1():
    assert token_f1("Wichita Kansas", "Wichita") == 2 * 0.5 * 1.0 / 1.5
    assert token_f1("", "x") == 0.0
    assert token_f1("the", "a") == 1.0          # both empty after normalisation
    assert token_f1("abc", "xyz") == 0.0


def test_auroc_matches_pairwise_definition():
    rng = np.random.RandomState(0)
    s = np.round(rng.rand(200), 1)              # many ties
    y = (rng.rand(200) < 0.4).astype(int)
    pos, neg = s[y == 1], s[y == 0]
    brute = sum((1.0 if a > b else 0.5 if a == b else 0.0) for a in pos for b in neg) / (len(pos) * len(neg))
    assert abs(auroc(s, y) - brute) < 1e-12
    assert auroc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]) == 1.0
    assert auroc([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0]) == 0.0
    assert math.isnan(auroc([0.1, 0.2], [1, 1]))


def test_ece_and_brier():
    assert ece([1.0, 1.0, 0.0, 0.0], [1, 1, 0, 0]) == 0.0
    assert abs(ece([0.8] * 10, [1] * 8 + [0] * 2) - 0.0) < 1e-12
    assert abs(ece([0.9] * 10, [1] * 5 + [0] * 5) - 0.4) < 1e-12
    assert brier([1.0, 0.0], [1, 0]) == 0.0
    assert brier([0.5, 0.5], [1, 0]) == 0.25


def test_risk_coverage_and_aurc():
    cov, risk = risk_coverage([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0])
    assert cov.tolist() == [0.25, 0.5, 0.75, 1.0]
    assert risk.tolist() == [0.0, 0.0, 1 / 3, 0.5]
    perfect = aurc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0])
    worst = aurc([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0])
    assert perfect < worst


def test_high_low_split():
    s = high_low_split([0.7, 0.65, 0.5, 0.2], [1, 0, 0, 0], tau=0.6)
    assert s["high_conf_n"] == 2 and s["low_conf_n"] == 2
    assert s["high_conf_EM"] == 50.0 and s["low_conf_EM"] == 0.0
