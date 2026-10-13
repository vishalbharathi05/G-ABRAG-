"""
Confidence signals.

Original AB-RAG signals (re-implemented to match ``baseline/experiments/confidence.py``;
equality is asserted in ``tests/test_signals.py``):

  S1  model certainty        mean token probability (or self-consistency rate)
  S2  evidence consistency   cosine(answer embedding, mean evidence embedding), mapped to [0,1]
  S3  retrieval variance     variance of min-max-normalised reranker scores (used as a REWARD)

New grounding signals of G-ABRAG:

  g_lex   lexical grounding  max token-F1 between the normalised answer and any passage
                             window of |a| .. |a|+2 tokens (a 2-word answer is compared
                             with 2-4-word spans, not whole passages)
  exact   binary             normalised answer string occurs verbatim in some passage
  g_nli   NLI entailment     max_i P(entail | premise = e_i,
                                     hypothesis = "The answer to the question 'q' is a.")
  S2*     0.5 * g_lex + 0.5 * g_nli
"""
from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Sequence

import numpy as np

from .config import CACHE_DIR, CONFIG
from .io import sha
from .metrics import normalize


# ----------------------------------------------------------------------
# Original signals
# ----------------------------------------------------------------------
def s1_token_probability(token_logprobs: Sequence[float]) -> float:
    """Mean per-token probability of the generated answer, in [0, 1]."""
    if not token_logprobs:
        return 0.0
    probs = np.exp(np.asarray(token_logprobs, dtype=np.float64))
    return float(np.clip(probs.mean(), 0.0, 1.0))


def s1_from_generation(gen_out: dict) -> float:
    """Signal 1 for either backend family (token probabilities or self-consistency)."""
    if gen_out["signal1_kind"] == "token_logprob":
        return s1_token_probability(gen_out["token_logprobs"])
    return float(gen_out["self_consistency"])


def s2_cosine_from_embeddings(a: np.ndarray, E: np.ndarray) -> float:
    """Original S2 given a normalised answer embedding and normalised evidence embeddings."""
    if len(E) == 0:
        return 0.0
    e_mean = E.mean(axis=0)
    e_mean = e_mean / (np.linalg.norm(e_mean) + 1e-9)
    return (float(np.dot(a, e_mean)) + 1.0) / 2.0


def s2_cosine(answer: str, evidence_texts: Sequence[str], embedder) -> float:
    """Original S2: cosine(answer, mean evidence) mapped from [-1, 1] to [0, 1]."""
    if not evidence_texts:
        return 0.0
    a = embedder.encode([answer], normalize_embeddings=True)[0]
    E = embedder.encode(list(evidence_texts), normalize_embeddings=True)
    return s2_cosine_from_embeddings(a, E)


def s3_score_variance(rerank_scores: Sequence[float]) -> float:
    """Variance of the min-max-normalised reranker scores of the evidence set, in [0, 1]."""
    s = np.asarray(rerank_scores, dtype=np.float64)
    if s.size <= 1:
        return 0.0
    lo, hi = s.min(), s.max()
    if hi - lo < 1e-9:
        return 0.0
    return float(np.clip(((s - lo) / (hi - lo)).var(), 0.0, 1.0))


def hand_weighted_confidence(s1: float, s2: float, s3: float,
                             alpha: float | None = None, beta: float | None = None,
                             gamma: float | None = None) -> float:
    """AB-RAG confidence: clip(alpha*S1 + beta*S2 + gamma*S3, 0, 1) with S3 as a reward."""
    alpha = CONFIG["alpha"] if alpha is None else alpha
    beta = CONFIG["beta"] if beta is None else beta
    gamma = CONFIG["gamma"] if gamma is None else gamma
    return float(np.clip(alpha * s1 + beta * s2 + gamma * s3, 0.0, 1.0))


# ----------------------------------------------------------------------
# New: lexical grounding
# ----------------------------------------------------------------------
def _best_window_f1(a_tokens: list[str], p_tokens: list[str], slack: int) -> float:
    """Max token-F1 between `a_tokens` and any window of |a|..|a|+slack tokens of `p_tokens`."""
    L, n = len(a_tokens), len(p_tokens)
    if L == 0 or n == 0:
        return 0.0
    a_cnt = Counter(a_tokens)
    best = 0.0
    for w in range(L, L + slack + 1):
        w = min(w, n)
        win: Counter = Counter()
        overlap = 0
        for i, t in enumerate(p_tokens):
            if t in a_cnt and win[t] < a_cnt[t]:
                overlap += 1
            win[t] += 1
            if i >= w:                       # slide: drop the token leaving the window
                old = p_tokens[i - w]
                win[old] -= 1
                if old in a_cnt and win[old] < a_cnt[old]:
                    overlap -= 1
            if i >= w - 1 and overlap:
                f1 = 2.0 * overlap / (w + L)   # P = ov/w, R = ov/L
                if f1 > best:
                    best = f1
                    if best == 1.0:
                        return 1.0
        if w == n:
            break
    return best


def g_lex(answer: str, evidence_texts: Sequence[str], slack: int | None = None) -> float:
    """Lexical grounding: best answer-length window token-F1 over all evidence passages."""
    slack = CONFIG["glex_window_slack"] if slack is None else slack
    a = normalize(answer).split()
    if not a:
        return 0.0
    return float(max((_best_window_f1(a, normalize(e).split(), slack) for e in evidence_texts),
                     default=0.0))


def exact_in_evidence(answer: str, evidence_texts: Sequence[str]) -> bool:
    """True iff the normalised answer occurs as a contiguous token sequence in some passage."""
    a = normalize(answer)
    if not a:
        return False
    needle = f" {a} "
    return any(needle in f" {normalize(e)} " for e in evidence_texts)


# ----------------------------------------------------------------------
# New: NLI grounding
# ----------------------------------------------------------------------
def declarative(question: str, answer: str) -> str:
    """Template hypothesis for the NLI check."""
    return CONFIG["nli_hypothesis_template"].format(q=question.strip(), a=answer.strip())


class NLIScorer:
    """
    P(entailment) of (passage -> declarative(question, answer)) with a small cross-encoder.
    Outputs are cached on disk per (model, premise, hypothesis) pair; the model is
    loaded lazily, only on a cache miss.
    """

    def __init__(self, model_name: str | None = None, device: str = "cuda",
                 cache_path: Path | None = None, batch_size: int = 16):
        self.model_name = model_name or CONFIG["nli_model"]
        self.device, self.batch_size = device, batch_size
        self.path = cache_path or CACHE_DIR / "nli" / (self.model_name.replace("/", "__") + ".jsonl")
        self._model = self._tok = None
        self._cache: dict[str, list[float]] = {}
        self.compute_seconds = 0.0
        self.pairs_computed = 0
        if self.path.exists():
            with open(self.path, encoding="utf-8") as f:
                for line in f:
                    d = json.loads(line)
                    self._cache[d["k"]] = d["p"]

    def _load(self) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self._tok = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self._model.to(self.device).eval()
        label2id = {k.lower(): v for k, v in self._model.config.label2id.items()}
        self.idx = [label2id["contradiction"], label2id["entailment"], label2id["neutral"]]

    def _truncate(self, premise: str) -> str:
        ids = self._tok(premise, add_special_tokens=False)["input_ids"]
        m = CONFIG["nli_premise_max_tokens"]
        return premise if len(ids) <= m else self._tok.decode(ids[:m])

    def probs(self, premises: Sequence[str], hypotheses: Sequence[str]) -> list[list[float]]:
        """[P(contradiction), P(entailment), P(neutral)] for each (premise, hypothesis) pair."""
        keys = [sha(self.model_name, CONFIG["nli_premise_max_tokens"], p, h)
                for p, h in zip(premises, hypotheses)]
        todo = [i for i, k in enumerate(keys) if k not in self._cache]
        # de-duplicate within the call
        seen, uniq = set(), []
        for i in todo:
            if keys[i] not in seen:
                seen.add(keys[i])
                uniq.append(i)
        if uniq:
            if self._model is None:
                self._load()
            torch = self.torch
            t0 = time.perf_counter()
            new = {}
            for s in range(0, len(uniq), self.batch_size):
                chunk = uniq[s:s + self.batch_size]
                enc = self._tok([self._truncate(premises[i]) for i in chunk],
                                [hypotheses[i] for i in chunk],
                                truncation="longest_first", max_length=512,
                                padding=True, return_tensors="pt").to(self.device)
                with torch.no_grad():
                    p = torch.softmax(self._model(**enc).logits.float(), dim=-1).cpu().numpy()
                for i, row in zip(chunk, p):
                    new[keys[i]] = [round(float(row[j]), 6) for j in self.idx]
            self.compute_seconds += time.perf_counter() - t0
            self.pairs_computed += len(uniq)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                for k, v in new.items():
                    f.write(json.dumps({"k": k, "p": v}) + "\n")
            self._cache.update(new)
        return [self._cache[k] for k in keys]

    def g_nli(self, question: str, answer: str, evidence_texts: Sequence[str]) -> dict:
        """max_i P(entail | e_i, declarative(q, a)); 0 for empty evidence or empty answer."""
        if not evidence_texts or not answer.strip():
            return {"g_nli": 0.0, "nli_argmax": -1, "nli_contra_at_argmax": 0.0}
        hyp = declarative(question, answer)
        p = self.probs(list(evidence_texts), [hyp] * len(evidence_texts))
        ent = [x[1] for x in p]
        j = int(np.argmax(ent))
        return {"g_nli": float(ent[j]), "nli_argmax": j, "nli_contra_at_argmax": float(p[j][0])}


def answer_length(answer: str) -> int:
    """Number of tokens of the normalised answer (diagnostic feature)."""
    return len(normalize(answer).split())


def is_abstention(answer: str) -> bool:
    """True iff the model declined to answer ('unknown', as the prompt instructs)."""
    return normalize(answer).startswith("unknown")


def s2_star(g_lex_value: float, g_nli_value: float) -> float:
    """Grounding signal S2* = 0.5 * g_lex + 0.5 * g_nli."""
    return float(CONFIG["s2star_w_lex"] * g_lex_value + CONFIG["s2star_w_nli"] * g_nli_value)


# ----------------------------------------------------------------------
# Cached original S2 (needs the bge embedder; cache the scalar per (answer, evidence))
# ----------------------------------------------------------------------
class S2Scorer:
    """Original S2 with a disk cache; the embedder is loaded only on a cache miss."""

    def __init__(self, device: str = "cuda", cache_path: Path | None = None):
        self.device = device
        self.model_name = CONFIG["embed_model"]
        self.path = cache_path or CACHE_DIR / "s2" / (self.model_name.replace("/", "__") + ".jsonl")
        self._embedder = None
        self._pass_emb: dict[str, np.ndarray] = {}
        self._cache: dict[str, float] = {}
        if self.path.exists():
            with open(self.path, encoding="utf-8") as f:
                for line in f:
                    d = json.loads(line)
                    self._cache[d["k"]] = d["v"]

    def _encode(self, texts: list[str]) -> np.ndarray:
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer
            self._embedder = SentenceTransformer(self.model_name, device=self.device)
        return self._embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False,
                                     batch_size=16)

    def score(self, answer: str, evidence_texts: Sequence[str]) -> float:
        if not evidence_texts:
            return 0.0
        k = sha(self.model_name, answer, list(evidence_texts))
        if k not in self._cache:
            miss = [t for t in evidence_texts if t not in self._pass_emb]
            if miss:
                for t, e in zip(miss, self._encode(miss)):
                    self._pass_emb[t] = e
            a = self._encode([answer])[0]
            E = np.stack([self._pass_emb[t] for t in evidence_texts])
            v = round(s2_cosine_from_embeddings(a, E), 6)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"k": k, "v": v}) + "\n")
            self._cache[k] = v
        return self._cache[k]


# ----------------------------------------------------------------------
# One call that returns every signal for an (answer, evidence) pair
# ----------------------------------------------------------------------
def compute_signals(question: str, answer: str, s1: float, evidence_texts: Sequence[str],
                    rerank_scores: Sequence[float], K: int,
                    s2_scorer: S2Scorer, nli: NLIScorer) -> dict:
    gl = g_lex(answer, evidence_texts)
    n = nli.g_nli(question, answer, evidence_texts)
    return {
        "S1": float(s1),
        "S2": float(s2_scorer.score(answer, evidence_texts)),
        "S3": s3_score_variance(rerank_scores),
        "g_lex": gl,
        "g_nli": n["g_nli"],
        "exact": int(exact_in_evidence(answer, evidence_texts)),
        "S2star": s2_star(gl, n["g_nli"]),
        "K": int(K),
        "nli_contra": n["nli_contra_at_argmax"],
        # diagnostics only (not part of the pre-specified G-ABRAG feature set)
        "ans_len": answer_length(answer),
        "abstain": int(is_abstention(answer)),
    }
