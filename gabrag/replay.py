"""
Exact replay of stopping policies on COMPLETE traces.

A complete trace holds, for every question, the answer and all signals at every
depth of the schedule (K = 5, 10, 15). With greedy decoding the loop is a
deterministic function of these, so the outcome of any (confidence, tau) policy
is obtained without new LLM calls. ``tests/test_replay.py`` and
``scripts/50_replay_and_sweep.py`` assert that replay equals the live loop.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .config import CONFIG, RESULTS_DIR
from .io import read_jsonl
from .metrics import auroc, aurc, brier, ece

ITER_FIELDS = ["S1", "S2", "S3", "g_lex", "g_nli", "exact", "S2star", "K", "nli_contra", "conf_hand",
               "ans_len", "abstain"]


@dataclass
class TraceSet:
    name: str
    qids: list[str]
    questions: list[str]
    gold: list[str]
    answers: list[list[str]]                 # [n][T]
    correct: np.ndarray                      # [n, T] 0/1 (EM)
    f1: np.ndarray                           # [n, T]
    feats: dict[str, np.ndarray]             # name -> [n, T]
    prompt_tokens: np.ndarray                # [n, T]
    new_tokens: np.ndarray                   # [n, T]
    gen_latency: np.ndarray                  # [n, T] seconds
    retrieval_latency: np.ndarray            # [n]
    _index: dict[str, int] = field(default_factory=dict, repr=False)

    def __post_init__(self):
        self._index = {q: i for i, q in enumerate(self.qids)}

    @property
    def n(self) -> int:
        return len(self.qids)

    @property
    def T(self) -> int:
        return self.correct.shape[1]

    def idx(self, qids: Sequence[str]) -> np.ndarray:
        return np.array([self._index[q] for q in qids], dtype=int)

    def subset(self, qids: Sequence[str]) -> "TraceSet":
        i = self.idx(qids)
        return TraceSet(self.name, [self.qids[j] for j in i], [self.questions[j] for j in i],
                        [self.gold[j] for j in i], [self.answers[j] for j in i],
                        self.correct[i], self.f1[i], {k: v[i] for k, v in self.feats.items()},
                        self.prompt_tokens[i], self.new_tokens[i], self.gen_latency[i],
                        self.retrieval_latency[i])

    def flat_rows(self) -> tuple[list[dict], np.ndarray, np.ndarray]:
        """One feature dict per (question, iteration), with labels and question groups."""
        rows, y, g = [], [], []
        for i in range(self.n):
            for t in range(self.T):
                rows.append({k: float(v[i, t]) for k, v in self.feats.items()})
                y.append(int(self.correct[i, t]))
                g.append(self.qids[i])
        return rows, np.array(y), np.array(g)

    def unflatten(self, values: np.ndarray) -> np.ndarray:
        return np.asarray(values, dtype=np.float64).reshape(self.n, self.T)


def load_traces(name: str) -> TraceSet:
    """Load a complete trace file results/traces/<name>.jsonl."""
    recs = read_jsonl(RESULTS_DIR / "traces" / f"{name}.jsonl")
    assert all(r["complete"] and len(r["iters"]) == CONFIG["T_max"] for r in recs), \
        f"{name} is not a complete trace"
    arr = lambda key, cast=float: np.array([[cast(s[key] or 0) for s in r["iters"]] for r in recs])
    return TraceSet(
        name=name, qids=[r["qid"] for r in recs], questions=[r["question"] for r in recs],
        gold=[r["gold_answer"] for r in recs],
        answers=[[s["answer"] for s in r["iters"]] for r in recs],
        correct=arr("correct", int), f1=arr("f1"),
        feats={k: arr(k) for k in ITER_FIELDS},
        prompt_tokens=arr("n_prompt_tokens", int), new_tokens=arr("n_new_tokens", int),
        gen_latency=arr("gen_latency_s"),
        retrieval_latency=np.array([float(r.get("retrieval_latency_s") or 0.0) for r in recs]))


# ----------------------------------------------------------------------
# Policies
# ----------------------------------------------------------------------
def stop_index(conf: np.ndarray, tau: float) -> np.ndarray:
    """Index of the iteration at which the loop stops: first t with conf >= tau, else the last."""
    hit = conf >= tau
    first = hit.argmax(axis=1)
    return np.where(hit.any(axis=1), first, conf.shape[1] - 1)


def best_index(conf: np.ndarray, stop: np.ndarray) -> np.ndarray:
    """Index of the highest-confidence iteration among those visited (ties -> earliest)."""
    visited = np.arange(conf.shape[1])[None, :] <= stop[:, None]
    return np.where(visited, conf, -np.inf).argmax(axis=1)


def outcome(ts: TraceSet, stop: np.ndarray, conf: np.ndarray | None = None,
            chosen: np.ndarray | None = None) -> dict:
    """
    Per-question outcome arrays of a policy that stops at iteration index `stop` and
    returns the answer of iteration `chosen` (default: the last one, as in AB-RAG).
    Cost is always that of all visited iterations.
    """
    r = np.arange(ts.n)
    chosen = stop if chosen is None else chosen
    cum = lambda a: np.cumsum(a, axis=1)[r, stop]
    out = {"stop": stop, "chosen": chosen, "iters": stop + 1,
           "correct": ts.correct[r, chosen], "f1": ts.f1[r, chosen],
           "prompt_tokens": cum(ts.prompt_tokens), "new_tokens": cum(ts.new_tokens),
           "gen_latency": cum(ts.gen_latency), "llm_calls": stop + 1}
    if conf is not None:
        out["conf"] = conf[r, chosen]
    return out


def summarize(o: dict, n_bins: int | None = None) -> dict:
    """Aggregate metrics of a policy outcome (percentages for EM/F1)."""
    n_bins = n_bins or CONFIG["ece_bins"]
    s = {"n": int(len(o["correct"])), "EM": float(100 * o["correct"].mean()),
         "F1": float(100 * o["f1"].mean()), "avg_iters": float(o["iters"].mean()),
         "avg_prompt_tokens": float(o["prompt_tokens"].mean()),
         "avg_new_tokens": float(o["new_tokens"].mean()),
         "avg_gen_latency_s": float(o["gen_latency"].mean()),
         "iters_hist": [int((o["iters"] == k).sum()) for k in range(1, CONFIG["T_max"] + 1)]}
    if "conf" in o:
        s.update({"AUROC": auroc(o["conf"], o["correct"]), "ECE": ece(o["conf"], o["correct"], n_bins),
                  "Brier": brier(o["conf"], o["correct"]), "AURC": aurc(o["conf"], o["correct"])})
    return s


def policy(ts: TraceSet, conf: np.ndarray, tau: float, select: str = "last") -> dict:
    """
    select = "last": return the answer of the stopping iteration (AB-RAG behaviour).
    select = "best": return the highest-confidence answer among the visited iterations.
    """
    stop = stop_index(conf, tau)
    return outcome(ts, stop, conf, best_index(conf, stop) if select == "best" else None)


def static(ts: TraceSet, t: int, conf: np.ndarray | None = None) -> dict:
    return outcome(ts, np.full(ts.n, t, dtype=int), conf)


def oracle(ts: TraceSet) -> dict:
    """Cheapest-correct oracle: stop at the first correct iteration (else after one)."""
    any_c = ts.correct.any(axis=1)
    return outcome(ts, np.where(any_c, ts.correct.argmax(axis=1), 0))


def tau_grid() -> np.ndarray:
    step = CONFIG["tau_grid_step"]
    return np.round(np.arange(0.0, 1.0 + step / 2, step), 4)


def sweep(ts: TraceSet, conf: np.ndarray, taus: Sequence[float] | None = None,
          select: str = "last") -> list[dict]:
    taus = tau_grid() if taus is None else taus
    out = []
    for tau in taus:
        o = policy(ts, conf, float(tau), select)
        out.append({"tau": float(tau), "EM": float(100 * o["correct"].mean()),
                    "F1": float(100 * o["f1"].mean()), "avg_iters": float(o["iters"].mean())})
    return out


def choose_tau(ts: TraceSet, conf: np.ndarray, max_avg_iters: float | None = None,
               select: str = "last") -> dict:
    """
    tau maximising EM on `ts` (a DEV set), optionally subject to avg_iters <= max_avg_iters.
    Ties: fewer iterations first, then the smaller tau. tau = 0 (always stop at K0) is
    always feasible.
    """
    best = None
    for s in sweep(ts, conf, select=select):
        if max_avg_iters is not None and s["avg_iters"] > max_avg_iters + 1e-12:
            continue
        key = (-s["EM"], s["avg_iters"], s["tau"])
        if best is None or key < best[0]:
            best = (key, s)
    return dict(best[1], constraint_max_avg_iters=max_avg_iters)
