"""
Calibrated fusion of confidence signals.

The whole model is an L2-regularised logistic regression on standardised
signal features predicting ``correct = (EM == 1)``:

    p_hat(correct) = sigmoid(b + sum_j w_j * (x_j - mu_j) / sd_j)

* ``C`` is chosen by inner cross-validation *grouped by question* (log-loss).
* Optional isotonic recalibration is fitted on the inner out-of-fold predictions.
* Splits are always made over questions, never over iterations, so no question
  contributes rows to both the fitting and the evaluation side
  (``assert_no_leakage`` is called on every split and unit-tested).

The fitted model serialises to a small JSON (coefficients go into the paper).
"""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from .config import CONFIG

# Feature sets of the variants compared in the paper.
FEATURE_SETS = {
    "learned_orig": ["S1", "S2", "S3"],                                   # learned weights, original signals
    "gabrag": ["S1", "S2star", "S3", "g_lex", "g_nli", "exact", "K"],     # G-ABRAG (full)
    "gabrag_no_nli": ["S1", "S3", "g_lex", "exact", "K"],                 # - g_nli (S2* collapses to g_lex)
    "gabrag_no_lex": ["S1", "S3", "g_nli", "K"],                          # - g_lex (and exact)
    "gabrag_no_S3": ["S1", "S2star", "g_lex", "g_nli", "exact", "K"],     # - S3
    "gabrag_no_S1": ["S2star", "S3", "g_lex", "g_nli", "exact", "K"],     # - S1
    "grounding_only": ["S2star", "g_lex", "g_nli", "exact"],              # new signals alone
    # post-hoc diagnostic (NOT the pre-specified model): adds answer length and an abstention flag
    "gabrag_plus": ["S1", "S2star", "S3", "g_lex", "g_nli", "exact", "K", "ans_len", "abstain"],
    "len_abstain_only": ["ans_len", "abstain"],
}


def assert_no_leakage(train_groups: Iterable, eval_groups: Iterable) -> None:
    """Raise if any question id is on both sides of a split."""
    overlap = set(train_groups) & set(eval_groups)
    if overlap:
        raise AssertionError(f"question leakage between train and eval: {sorted(overlap)[:5]} ...")


def grouped_folds(groups: Sequence, n_splits: int, seed: int | None = None) -> list[tuple[np.ndarray, np.ndarray]]:
    """Deterministic question-grouped K folds (groups are shuffled with the seed first)."""
    seed = CONFIG["seed"] if seed is None else seed
    groups = np.asarray(groups)
    uniq = np.array(sorted(set(groups.tolist())))
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(uniq))
    fold_of = {g: i % n_splits for i, g in zip(range(len(uniq)), uniq[perm])}
    fold = np.array([fold_of[g] for g in groups.tolist()])
    out = []
    for k in range(n_splits):
        tr, te = np.where(fold != k)[0], np.where(fold == k)[0]
        assert_no_leakage(groups[tr].tolist(), groups[te].tolist())
        out.append((tr, te))
    return out


def _log_loss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


class FusionModel:
    """Standardise -> L2 logistic regression (-> optional isotonic)."""

    def __init__(self, features: Sequence[str], C: float | None = None, isotonic: bool = False,
                 seed: int | None = None):
        self.features = list(features)
        self.C = C
        self.isotonic = isotonic
        self.seed = CONFIG["seed"] if seed is None else seed
        self.mu = self.sd = self.coef = None
        self.intercept = 0.0
        self.iso_x = self.iso_y = None
        self.cv_log_loss: dict[str, float] = {}

    # ---- helpers -----------------------------------------------------
    def matrix(self, rows: Sequence[dict]) -> np.ndarray:
        return np.array([[float(r[f]) for f in self.features] for r in rows], dtype=np.float64)

    def _fit_lr(self, X: np.ndarray, y: np.ndarray, C: float):
        mu, sd = X.mean(axis=0), X.std(axis=0)
        sd = np.where(sd < 1e-9, 1.0, sd)
        lr = LogisticRegression(C=C, max_iter=2000, random_state=self.seed)
        lr.fit((X - mu) / sd, y)
        return mu, sd, lr.coef_[0].copy(), float(lr.intercept_[0])

    @staticmethod
    def _sigmoid(z):
        return 1.0 / (1.0 + np.exp(-z))

    def _raw(self, X: np.ndarray, params=None) -> np.ndarray:
        mu, sd, coef, b = params or (self.mu, self.sd, self.coef, self.intercept)
        return self._sigmoid(((X - mu) / sd) @ coef + b)

    # ---- fit / predict -----------------------------------------------
    def fit(self, rows: Sequence[dict], labels: Sequence[int], groups: Sequence) -> "FusionModel":
        X, y = self.matrix(rows), np.asarray(labels, dtype=int)
        groups = np.asarray(groups)
        if len(set(y.tolist())) < 2:
            raise ValueError("need both classes to fit the fusion model")
        n_groups = len(set(groups.tolist()))
        folds = grouped_folds(groups, min(CONFIG["fusion_inner_folds"], n_groups), self.seed)
        usable = [(tr, te) for tr, te in folds if len(set(y[tr].tolist())) == 2]
        if self.C is None:
            best = None
            for C in CONFIG["fusion_C_grid"]:
                oof = np.full(len(y), np.nan)
                for tr, te in usable:
                    oof[te] = self._raw(X[te], self._fit_lr(X[tr], y[tr], C))
                m = ~np.isnan(oof)
                ll = _log_loss(y[m], oof[m])
                self.cv_log_loss[str(C)] = ll
                if best is None or ll < best[0] - 1e-12:
                    best = (ll, C)
            self.C = best[1]
        self.mu, self.sd, self.coef, self.intercept = self._fit_lr(X, y, self.C)
        if self.isotonic:
            oof = np.full(len(y), np.nan)
            for tr, te in usable:
                oof[te] = self._raw(X[te], self._fit_lr(X[tr], y[tr], self.C))
            m = ~np.isnan(oof)
            iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(oof[m], y[m])
            self.iso_x, self.iso_y = iso.X_thresholds_.tolist(), iso.y_thresholds_.tolist()
        return self

    def predict_proba(self, rows: Sequence[dict]) -> np.ndarray:
        if len(rows) == 0:
            return np.zeros(0)
        p = self._raw(self.matrix(rows))
        if self.isotonic and self.iso_x is not None:
            p = np.interp(p, self.iso_x, self.iso_y)
        return p

    def predict_one(self, signals: dict) -> float:
        return float(self.predict_proba([signals])[0])

    # ---- (de)serialisation -------------------------------------------
    def to_json(self) -> dict:
        raw_coef = (self.coef / self.sd)
        return {
            "features": self.features, "C": self.C, "isotonic": self.isotonic, "seed": self.seed,
            "mean": self.mu.tolist(), "scale": self.sd.tolist(),
            "coef_standardized": dict(zip(self.features, self.coef.tolist())),
            "coef_raw": dict(zip(self.features, raw_coef.tolist())),
            "intercept_standardized": self.intercept,
            "intercept_raw": float(self.intercept - (raw_coef * self.mu).sum()),
            "cv_log_loss_by_C": self.cv_log_loss,
            "iso_x": self.iso_x, "iso_y": self.iso_y,
        }

    @classmethod
    def from_json(cls, d: dict) -> "FusionModel":
        m = cls(d["features"], C=d["C"], isotonic=d["isotonic"], seed=d["seed"])
        m.mu, m.sd = np.array(d["mean"]), np.array(d["scale"])
        m.coef = np.array([d["coef_standardized"][f] for f in m.features])
        m.intercept = d["intercept_standardized"]
        m.iso_x, m.iso_y = d.get("iso_x"), d.get("iso_y")
        m.cv_log_loss = d.get("cv_log_loss_by_C", {})
        return m


def crossfit_predict(rows: Sequence[dict], labels: Sequence[int], groups: Sequence,
                     features: Sequence[str], n_splits: int | None = None,
                     isotonic: bool = False, seed: int | None = None) -> np.ndarray:
    """Out-of-fold predictions with question-grouped K-fold cross-fitting."""
    n_splits = CONFIG["crossfit_folds"] if n_splits is None else n_splits
    y, groups = np.asarray(labels, dtype=int), np.asarray(groups)
    oof = np.full(len(y), np.nan)
    for tr, te in grouped_folds(groups, n_splits, seed):
        m = FusionModel(features, isotonic=isotonic, seed=seed)
        m.fit([rows[i] for i in tr], y[tr], groups[tr])
        oof[te] = m.predict_proba([rows[i] for i in te])
    assert not np.isnan(oof).any()
    return oof
