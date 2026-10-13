import numpy as np

from gabrag.replay import TraceSet, choose_tau, oracle, policy, static, stop_index, summarize


def _ts():
    # 4 questions x 3 iterations
    correct = np.array([[1, 1, 1], [0, 1, 1], [0, 0, 1], [0, 0, 0]])
    z = np.zeros((4, 3))
    return TraceSet("toy", ["a", "b", "c", "d"], ["?"] * 4, ["g"] * 4, [["x"] * 3] * 4,
                    correct, correct.astype(float), {"S1": z},
                    prompt_tokens=np.array([[100, 200, 300]] * 4), new_tokens=np.ones((4, 3), dtype=int),
                    gen_latency=np.ones((4, 3)), retrieval_latency=np.zeros(4))


def test_stop_index_first_crossing_else_last():
    conf = np.array([[0.9, 0.1, 0.1], [0.1, 0.7, 0.9], [0.1, 0.2, 0.3], [0.6, 0.6, 0.6]])
    assert stop_index(conf, 0.6).tolist() == [0, 1, 2, 0]      # inclusive threshold
    assert stop_index(conf, 0.0).tolist() == [0, 0, 0, 0]
    assert stop_index(conf, 1.1).tolist() == [2, 2, 2, 2]


def test_policy_outcome_and_costs():
    ts = _ts()
    conf = np.array([[0.9, 0.9, 0.9], [0.2, 0.9, 0.9], [0.2, 0.2, 0.2], [0.2, 0.2, 0.2]])
    o = policy(ts, conf, 0.6)
    assert o["iters"].tolist() == [1, 2, 3, 3]
    assert o["correct"].tolist() == [1, 1, 1, 0]
    assert o["prompt_tokens"].tolist() == [100, 300, 600, 600]  # cumulative over iterations
    s = summarize(o)
    assert s["EM"] == 75.0 and s["avg_iters"] == 2.25 and s["iters_hist"] == [1, 1, 2]


def test_static_and_oracle():
    ts = _ts()
    assert summarize(static(ts, 0))["EM"] == 25.0
    assert summarize(static(ts, 2))["EM"] == 75.0 and summarize(static(ts, 2))["avg_iters"] == 3.0
    o = oracle(ts)
    assert o["iters"].tolist() == [1, 2, 3, 1] and summarize(o)["EM"] == 75.0


def test_choose_tau_respects_cost_constraint():
    ts = _ts()
    conf = np.array([[0.9, 0.9, 0.9], [0.5, 0.9, 0.9], [0.3, 0.3, 0.9], [0.1, 0.1, 0.1]])
    free = choose_tau(ts, conf)
    assert free["EM"] == 75.0
    capped = choose_tau(ts, conf, max_avg_iters=1.0)
    assert capped["avg_iters"] <= 1.0 and capped["EM"] == 25.0
    assert choose_tau(ts, conf, max_avg_iters=1.75)["EM"] == 25.0   # EM 50 would cost 2.0 iterations
    mid = choose_tau(ts, conf, max_avg_iters=2.0)
    assert mid["avg_iters"] <= 2.0 and mid["EM"] == 50.0


def test_best_answer_selection_matches_definition():
    ts = _ts()
    conf = np.array([[0.5, 0.2, 0.3], [0.1, 0.3, 0.2], [0.4, 0.4, 0.4], [0.9, 0.1, 0.1]])
    o = policy(ts, conf, 0.6, select="best")
    assert o["stop"].tolist() == [2, 2, 2, 0]            # stopping (and cost) unchanged
    assert o["chosen"].tolist() == [0, 1, 0, 0]          # highest visited confidence, ties -> earliest
    assert o["correct"].tolist() == [1, 1, 0, 0] and o["iters"].tolist() == [3, 3, 3, 1]
    assert o["conf"].tolist() == [0.5, 0.3, 0.4, 0.9]
