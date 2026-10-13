"""
Evaluation metrics.

EM / F1 use the SQuAD normalisation exactly as in the original AB-RAG code
(``baseline/experiments/05_experiments.py``), so recomputed numbers are
comparable. AUROC is the rank-based (Mann-Whitney) estimator with ties counted
as 0.5, identical in value to the original O(n^2) loop.
"""
from __future__ import annotations

import re
import string
from typing import Sequence

import numpy as np
from scipy.stats import rankdata

_PUNCT = set(string.punctuation)
_ARTICLES = re.compile(r"\b(a|an|the)\b")


def normalize(s: str) -> str:
    """SQuAD answer normalisation: lower-case, strip punctuation and articles."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in _PUNCT)
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def exact_match(pred: str, gold: str) -> float:
    return float(normalize(pred) == normalize(gold))


def token_f1(pred: str, gold: str) -> float:
    p, g = normalize(pred).split(), normalize(gold).split()
    if not p or not g:
        return float(p == g)
    common = sum(min(p.count(t), g.count(t)) for t in set(p) if t in g)
    if common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(g)
    return 2 * precision * recall / (precision + recall)


def auroc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """P(score of a random positive > score of a random negative), ties = 0.5."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels).astype(bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(s)                      # average ranks handle ties
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def ece(probs: Sequence[float], labels: Sequence[int], n_bins: int = 15) -> float:
    """Expected calibration error with equal-width bins on [0, 1]."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(labels, dtype=np.float64)
    if p.size == 0:
        return float("nan")
    idx = np.minimum((p * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(total)


def reliability_bins(probs: Sequence[float], labels: Sequence[int], n_bins: int = 15) -> list[dict]:
    """Per-bin mean confidence / accuracy / count, for reliability diagrams."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(labels, dtype=np.float64)
    idx = np.minimum((p * n_bins).astype(int), n_bins - 1)
    out = []
    for b in range(n_bins):
        m = idx == b
        out.append({
            "lo": b / n_bins, "hi": (b + 1) / n_bins, "n": int(m.sum()),
            "conf": float(p[m].mean()) if m.any() else None,
            "acc": float(y[m].mean()) if m.any() else None,
        })
    return out


def brier(probs: Sequence[float], labels: Sequence[int]) -> float:
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(labels, dtype=np.float64)
    return float(np.mean((p - y) ** 2)) if p.size else float("nan")


def risk_coverage(scores: Sequence[float], labels: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """
    Risk-coverage curve for selective prediction: answer the `c` most-confident
    questions, risk = error rate among them. Ties are broken pessimistically-
    neutral by a stable sort on the original order.
    """
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    order = np.argsort(-s, kind="stable")
    err = 1.0 - y[order]
    n = len(y)
    coverage = np.arange(1, n + 1) / n
    risk = np.cumsum(err) / np.arange(1, n + 1)
    return coverage, risk


def aurc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Area under the risk-coverage curve (mean selective risk over coverages); lower is better."""
    if len(scores) == 0:
        return float("nan")
    _, risk = risk_coverage(scores, labels)
    return float(risk.mean())


def high_low_split(confs: Sequence[float], labels: Sequence[int], tau: float) -> dict:
    """EM (in %) of answers with conf >= tau vs conf < tau."""
    c = np.asarray(confs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    hi, lo = c >= tau, c < tau
    return {
        "tau": float(tau),
        "high_conf_n": int(hi.sum()),
        "high_conf_EM": float(100 * y[hi].mean()) if hi.any() else None,
        "low_conf_n": int(lo.sum()),
        "low_conf_EM": float(100 * y[lo].mean()) if lo.any() else None,
    }


def summarize_run(rows: Sequence[dict]) -> dict:
    """rows: dicts with pred, gold, conf, iters. Returns the headline metrics (unrounded)."""
    em = [exact_match(r["pred"], r["gold"]) for r in rows]
    f1 = [token_f1(r["pred"], r["gold"]) for r in rows]
    confs = [r["conf"] for r in rows]
    return {
        "n": len(rows),
        "EM": float(100 * np.mean(em)),
        "F1": float(100 * np.mean(f1)),
        "avg_iters": float(np.mean([r["iters"] for r in rows])),
        "conf_auroc": auroc(confs, [int(x) for x in em]),
    }
