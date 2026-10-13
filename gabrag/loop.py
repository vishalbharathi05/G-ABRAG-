"""
The adaptive budgeted loop, parameterised by a ``confidence_fn``.

Baseline AB-RAG and G-ABRAG run through *this same function*; they differ only
in the confidence function (hand-weighted S1/S2/S3 vs. calibrated fusion with
the grounding signal) and in the threshold tau. Retrieval, prompts and
generation are shared.

    t = 1, K = k0
    loop:
        evidence = top-K of the reranked pool
        answer   = LLM(question, evidence)
        conf     = confidence_fn(...)
        if conf >= tau:   STOP (confident)
        elif t >= T_max:  STOP (budget exhausted)
        else:             K += k_step; t += 1
"""
from __future__ import annotations

from typing import Callable, Protocol

from .config import CONFIG
from .retrieval import Pool
from .signals import (NLIScorer, S2Scorer, compute_signals, hand_weighted_confidence,
                      s1_from_generation, s3_score_variance)

# confidence_fn(question, gen_out, ev_texts, ev_scores, K) -> (conf, signals)
ConfidenceFn = Callable[[str, dict, list[str], list[float], int], tuple[float, dict]]


class _Generator(Protocol):
    def generate(self, question: str, evidence_texts: list[str]) -> dict: ...


def _step(question: str, pool: Pool, K: int, t: int, generator: _Generator,
          confidence_fn: ConfidenceFn) -> dict:
    _, ev_texts, ev_scores = pool.top(K)
    g = generator.generate(question, ev_texts)
    conf, signals = confidence_fn(question, g, ev_texts, ev_scores, K)
    return {"t": t, "K": K, "answer": g["answer"], "conf": round(float(conf), 6),
            **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in signals.items()},
            "n_prompt_tokens": g.get("n_prompt_tokens"), "n_new_tokens": g.get("n_new_tokens"),
            "n_llm_calls": g.get("n_llm_calls", 1), "gen_latency_s": g.get("latency_s")}


def run_adaptive(row: dict, pool: Pool, generator: _Generator, confidence_fn: ConfidenceFn,
                 tau: float, T_max: int | None = None, k0: int | None = None,
                 k_step: int | None = None, select_best: bool = False) -> dict:
    """
    Run the budgeted loop for one question and return the record with its full trace.
    select_best=False returns the answer of the stopping iteration (AB-RAG behaviour);
    select_best=True returns the highest-confidence answer among the visited iterations.
    """
    T_max = CONFIG["T_max"] if T_max is None else T_max
    K = CONFIG["rerank_topk"] if k0 is None else k0
    k_step = CONFIG["k_step"] if k_step is None else k_step
    q, t, trace = row["question"], 1, []
    while True:
        step = _step(q, pool, K, t, generator, confidence_fn)
        trace.append(step)
        if step["conf"] >= tau:
            reason = "confident"
            break
        if t >= T_max:
            reason = "budget_exhausted"
            break
        t += 1
        K += k_step
    last = trace[-1]
    pick = last
    if select_best:
        # highest confidence; ties -> earliest iteration; NaN never wins
        pick = max(trace, key=lambda s: (s["conf"] if s["conf"] == s["conf"] else float("-inf"), -s["t"]))
    return {
        "qid": row["qid"], "question": q, "gold_answer": row["answer"],
        "pred_answer": pick["answer"], "final_confidence": pick["conf"], "answer_from_K": pick["K"],
        "iterations_used": last["t"], "final_K": last["K"], "stop_reason": reason,
        "retrieval_latency_s": pool.latency_s,
        "n_llm_calls": sum(s["n_llm_calls"] or 0 for s in trace),
        "n_prompt_tokens": sum(s["n_prompt_tokens"] or 0 for s in trace),
        "n_new_tokens": sum(s["n_new_tokens"] or 0 for s in trace),
        "gen_latency_s": round(sum(s["gen_latency_s"] or 0.0 for s in trace), 4),
        "trace": trace,
    }


def run_static(row: dict, pool: Pool, generator: _Generator, confidence_fn: ConfidenceFn,
               K: int) -> dict:
    """Static RAG: one pass at a fixed K (the loop with T_max = 1 and k0 = K)."""
    rec = run_adaptive(row, pool, generator, confidence_fn, tau=float("inf"), T_max=1, k0=K)
    rec["stop_reason"] = "static"
    return rec


# ----------------------------------------------------------------------
# Confidence functions
# ----------------------------------------------------------------------
class OriginalConfidence:
    """AB-RAG: clip(alpha*S1 + beta*S2 + gamma*S3) with the paper's hand-set weights."""

    def __init__(self, s2_scorer: S2Scorer, weights: tuple[float, float, float] | None = None):
        self.s2 = s2_scorer
        self.weights = weights or (CONFIG["alpha"], CONFIG["beta"], CONFIG["gamma"])

    def __call__(self, question, gen_out, ev_texts, ev_scores, K):
        s1 = s1_from_generation(gen_out)
        s2 = self.s2.score(gen_out["answer"], ev_texts)
        s3 = s3_score_variance(ev_scores)
        return hand_weighted_confidence(s1, s2, s3, *self.weights), {"S1": s1, "S2": s2, "S3": s3}


class FusedConfidence:
    """G-ABRAG: calibrated logistic fusion over [S1, S2*, S3, g_lex, g_nli, exact, K]."""

    def __init__(self, fusion_model, s2_scorer: S2Scorer, nli: NLIScorer):
        self.model, self.s2, self.nli = fusion_model, s2_scorer, nli

    def __call__(self, question, gen_out, ev_texts, ev_scores, K):
        sig = compute_signals(question, gen_out["answer"], s1_from_generation(gen_out),
                              ev_texts, ev_scores, K, self.s2, self.nli)
        return float(self.model.predict_one(sig)), sig
