import math

from gabrag.config import CONFIG
from gabrag.generation import PROMPT_TEMPLATE, build_prompt
from gabrag.loop import run_adaptive, run_static
from gabrag.retrieval import Pool

ROW = {"qid": "q1", "question": "Who?", "answer": "Ada"}
POOL = Pool(pids=[f"p{i}" for i in range(40)], scores=[float(40 - i) for i in range(40)],
            texts=[f"passage {i}" for i in range(40)], latency_s=0.01)


class _Gen:
    """Answers with the number of evidence passages it was shown."""

    def __init__(self):
        self.calls = []

    def generate(self, question, evidence_texts):
        self.calls.append(len(evidence_texts))
        return {"answer": f"K{len(evidence_texts)}", "signal1_kind": "token_logprob",
                "token_logprobs": [0.0], "n_prompt_tokens": 10 * len(evidence_texts),
                "n_new_tokens": 2, "n_llm_calls": 1, "latency_s": 0.5}


def _conf_seq(values):
    it = iter(values)
    return lambda q, g, texts, scores, K: (next(it), {"S1": 1.0})


def test_stops_immediately_when_confident():
    gen = _Gen()
    rec = run_adaptive(ROW, POOL, gen, _conf_seq([0.9]), tau=0.6)
    assert rec["iterations_used"] == 1 and rec["final_K"] == 5
    assert rec["stop_reason"] == "confident" and gen.calls == [5]
    assert rec["pred_answer"] == "K5"


def test_retrieves_more_then_stops():
    gen = _Gen()
    rec = run_adaptive(ROW, POOL, gen, _conf_seq([0.1, 0.7]), tau=0.6)
    assert rec["iterations_used"] == 2 and rec["final_K"] == 10
    assert rec["stop_reason"] == "confident" and gen.calls == [5, 10]
    assert [s["K"] for s in rec["trace"]] == [5, 10]
    assert rec["n_llm_calls"] == 2 and rec["n_prompt_tokens"] == 150 and rec["gen_latency_s"] == 1.0


def test_budget_always_terminates_the_loop():
    gen = _Gen()
    rec = run_adaptive(ROW, POOL, gen, lambda *a: (0.0, {}), tau=0.6)      # never confident
    assert rec["iterations_used"] == CONFIG["T_max"] == 3
    assert rec["final_K"] == 15 and rec["stop_reason"] == "budget_exhausted"
    assert gen.calls == [5, 10, 15] and len(rec["trace"]) == 3
    # unreachable threshold and NaN confidence still terminate
    assert run_adaptive(ROW, POOL, _Gen(), lambda *a: (0.99, {}), tau=2.0)["iterations_used"] == 3
    assert run_adaptive(ROW, POOL, _Gen(), lambda *a: (math.nan, {}), tau=0.6)["iterations_used"] == 3


def test_threshold_is_inclusive():
    rec = run_adaptive(ROW, POOL, _Gen(), lambda *a: (0.6, {}), tau=0.6)
    assert rec["iterations_used"] == 1


def test_static_is_single_pass_at_fixed_k():
    gen = _Gen()
    rec = run_static(ROW, POOL, gen, lambda *a: (0.3, {}), K=10)
    assert gen.calls == [10] and rec["iterations_used"] == 1 and rec["final_K"] == 10
    assert rec["stop_reason"] == "static" and rec["pred_answer"] == "K10"


def test_prompt_is_identical_to_baseline(baseline_generation):
    assert PROMPT_TEMPLATE == baseline_generation.PROMPT_TEMPLATE
    ev = ["first passage", "second passage"]
    assert build_prompt("Who?", ev) == baseline_generation.build_prompt("Who?", ev)


def test_baseline_hyperparameters_are_inherited():
    assert (CONFIG["alpha"], CONFIG["beta"], CONFIG["gamma"]) == (0.7, 0.05, 0.25)
    assert (CONFIG["tau"], CONFIG["T_max"], CONFIG["rerank_topk"], CONFIG["k_step"]) == (0.6, 3, 5, 5)
    assert CONFIG["seed"] == 42


def test_select_best_returns_highest_confidence_visited_answer():
    rec = run_adaptive(ROW, POOL, _Gen(), _conf_seq([0.5, 0.2, 0.3]), tau=0.6, select_best=True)
    assert rec["iterations_used"] == 3 and rec["final_K"] == 15          # cost is unchanged
    assert rec["pred_answer"] == "K5" and rec["answer_from_K"] == 5 and rec["final_confidence"] == 0.5
    last = run_adaptive(ROW, POOL, _Gen(), _conf_seq([0.5, 0.2, 0.3]), tau=0.6)
    assert last["pred_answer"] == "K15" and last["final_confidence"] == 0.3
    tie = run_adaptive(ROW, POOL, _Gen(), _conf_seq([0.4, 0.4, 0.4]), tau=0.6, select_best=True)
    assert tie["pred_answer"] == "K5"                                    # ties -> earliest
