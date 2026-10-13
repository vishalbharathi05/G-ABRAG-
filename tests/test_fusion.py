import numpy as np
import pytest

from gabrag.fusion import (FEATURE_SETS, FusionModel, assert_no_leakage, crossfit_predict,
                           grouped_folds)
from gabrag.io import split_questions
from gabrag.metrics import auroc


def _toy(n_q=120, seed=0):
    """3 iterations per question; S1 and g_nli informative, S3 noise."""
    rng = np.random.RandomState(seed)
    rows, y, groups = [], [], []
    for q in range(n_q):
        for K in (5, 10, 15):
            c = int(rng.rand() < 0.4)
            g_lex, g_nli = float(c or rng.rand() < 0.5), float(np.clip(0.3 + 0.4 * c + 0.2 * rng.randn(), 0, 1))
            rows.append({"S1": float(np.clip(0.5 + 0.2 * c + 0.2 * rng.randn(), 0, 1)),
                         "S2": rng.rand(), "S3": rng.rand(), "g_lex": g_lex, "g_nli": g_nli,
                         "exact": int(g_lex), "S2star": 0.5 * g_lex + 0.5 * g_nli, "K": K})
            y.append(c)
            groups.append(f"q{q}")
    return rows, np.array(y), np.array(groups)


def test_assert_no_leakage_raises_on_overlap():
    assert_no_leakage(["a", "b"], ["c"])
    with pytest.raises(AssertionError):
        assert_no_leakage(["a", "b"], ["b", "c"])


def test_grouped_folds_never_split_a_question():
    _, _, groups = _toy()
    folds = grouped_folds(groups, 5)
    covered = np.zeros(len(groups), dtype=int)
    for tr, te in folds:
        assert not (set(groups[tr]) & set(groups[te]))          # no question on both sides
        covered[te] += 1
    assert (covered == 1).all()                                 # each row evaluated exactly once
    # deterministic
    again = grouped_folds(groups, 5)
    assert all((a[1] == b[1]).all() for a, b in zip(folds, again))


def test_dev_test_split_is_disjoint_and_deterministic():
    qids = [f"q{i}" for i in range(200)]
    dev, test = split_questions(qids)
    assert len(dev) == 80 and len(test) == 120
    assert not (set(dev) & set(test)) and set(dev) | set(test) == set(qids)
    assert (dev, test) == split_questions(list(reversed(qids)))  # order-independent, seeded


def test_fusion_learns_and_roundtrips():
    rows, y, groups = _toy()
    m = FusionModel(FEATURE_SETS["gabrag"]).fit(rows, y, groups)
    p = m.predict_proba(rows)
    assert auroc(p, y) > 0.75
    assert m.C in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
    m2 = FusionModel.from_json(m.to_json())
    assert np.allclose(m2.predict_proba(rows), p)
    assert abs(m.predict_one(rows[0]) - p[0]) < 1e-12
    # raw-scale coefficients reproduce the prediction
    d = m.to_json()
    z = d["intercept_raw"] + sum(d["coef_raw"][f] * rows[0][f] for f in d["features"])
    assert abs(1 / (1 + np.exp(-z)) - p[0]) < 1e-9


def test_isotonic_variant_is_monotone_in_lr_score():
    rows, y, groups = _toy()
    base = FusionModel(FEATURE_SETS["gabrag"], C=1.0).fit(rows, y, groups).predict_proba(rows)
    iso = FusionModel(FEATURE_SETS["gabrag"], C=1.0, isotonic=True).fit(rows, y, groups).predict_proba(rows)
    order = np.argsort(base)
    assert (np.diff(iso[order]) >= -1e-12).all()
    assert iso.min() >= 0.0 and iso.max() <= 1.0


def test_crossfit_predictions_are_out_of_fold():
    rows, y, groups = _toy()
    oof = crossfit_predict(rows, y, groups, FEATURE_SETS["gabrag"])
    assert oof.shape == y.shape and not np.isnan(oof).any()
    assert auroc(oof, y) > 0.7
    # a label-shuffled copy must give ~chance OOF AUROC (a leak would not)
    rng = np.random.RandomState(1)
    perm_by_q = {g: rng.rand() < 0.4 for g in sorted(set(groups))}
    y_noise = np.array([int(perm_by_q[g]) for g in groups])     # label constant within a question
    rows_leaky = [dict(r, S3=rng.rand()) for r in rows]
    oof_noise = crossfit_predict(rows_leaky, y_noise, groups, FEATURE_SETS["gabrag"])
    assert abs(auroc(oof_noise, y_noise) - 0.5) < 0.15
