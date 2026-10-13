"""
50_replay_and_sweep.py — Phase 5: ablations and tau sweeps by exact replay (no LLM calls).

Uses the complete traces and the per-(question, iteration) confidences written
by 30_fit_fusion.py. Everything reported here is on the TEST split; tau values
were chosen on dev.

  * consistency: replayed AB-RAG / G-ABRAG must equal the live runs of script 40
  * ablation rows (each learned variant fitted on dev, tau chosen on dev at iso-cost):
      original AB-RAG · +S2* (hand weights) · learned weights (orig features) ·
      G-ABRAG · -g_nli · -g_lex · -S3 · -S1 · grounding only · isotonic
  * tau sweep (EM / F1 vs average iterations) for AB-RAG and G-ABRAG, plus
    static-K points and the cheapest-correct oracle

Outputs: results/ablation.json, results/sweep.json
"""
import _common  # noqa: F401

import numpy as np

from gabrag.config import CONFIG, RESULTS_DIR
from gabrag.io import read_json, read_jsonl, write_json
from gabrag.replay import load_traces, oracle, policy, static, summarize, sweep

ABLATION_ROWS = [  # (variant key in fusion_preds, row label)
    ("hand", "AB-RAG (original, $\\tau{=}0.6$)"),
    ("hand_s2star", "+ $S_2^{*}$ replaces $S_2$ (hand weights)"),
    ("hand_s2star_rebal", "+ $S_2^{*}$, re-balanced hand weights"),
    ("learned_orig", "Learned weights, original signals"),
    ("gabrag", "G-ABRAG ($S_2^{*}$ + learned fusion)"),
    ("gabrag_no_nli", "\\quad $-\\,g_{\\mathrm{nli}}$"),
    ("gabrag_no_lex", "\\quad $-\\,g_{\\mathrm{lex}}$"),
    ("gabrag_no_S3", "\\quad $-\\,S_3$"),
    ("gabrag_no_S1", "\\quad $-\\,S_1$"),
    ("grounding_only", "Grounding signals only"),
    ("gabrag_iso", "G-ABRAG + isotonic"),
]
LIVE = {"abrag": ("hand", "original", "last"), "abrag_tuned": ("hand", "free", "last"),
        "gabrag": ("gabrag", "iso_cost", "last"), "gabrag_free": ("gabrag", "free", "last"),
        "abrag_best": ("hand", "original", "best"), "abrag_tuned_best": ("hand", "free_best", "best"),
        "gabrag_best": ("gabrag", "iso_cost_best", "best"), "gabrag_free_best": ("gabrag", "free_best", "best")}


def check_live(dataset, backend, test, conf, taus) -> dict:
    """Replay must reproduce the live loop question by question."""
    rep = {}
    for method, (variant, rule, select) in LIVE.items():
        path = RESULTS_DIR / "runs" / f"{dataset}_{backend}__{method}.jsonl"
        if not path.exists():
            continue
        live = {r["qid"]: r for r in read_jsonl(path)}
        o = policy(test, conf[variant], taus[variant][rule]["tau"], select)
        n_same = 0
        for i, qid in enumerate(test.qids):
            r = live[qid]
            same = (r["iterations_used"] == int(o["iters"][i])
                    and r["pred_answer"] == test.answers[i][int(o["chosen"][i])]
                    and abs(r["final_confidence"] - float(o["conf"][i])) < 1e-4)
            n_same += int(same)
        assert n_same == test.n, f"replay != live for {dataset}/{backend}/{method}: {n_same}/{test.n}"
        rep[method] = {"n": test.n, "identical": n_same}
    return rep


def run(dataset: str, backend: str) -> tuple[dict, dict]:
    fus = read_json(RESULTS_DIR / f"fusion_{dataset}_{backend}.json")
    preds = read_json(RESULTS_DIR / "fusion_preds" / f"{dataset}_{backend}.json")
    ts = load_traces(preds["trace"])
    dev, test = ts.subset(preds["dev_qids"]), ts.subset(preds["test_qids"])
    conf_t = {v: np.array(c) for v, c in preds["conf_test"].items()}
    conf_d = {v: np.array(c) for v, c in preds["conf_dev"].items()}
    taus = fus["tau"]

    rows = {}
    for variant, label in ABLATION_ROWS:
        rule = "original" if variant == "hand" else "iso_cost"
        tau = taus[variant][rule]["tau"]
        s = summarize(policy(test, conf_t[variant], tau))
        s_free = summarize(policy(test, conf_t[variant], taus[variant]["free"]["tau"]))
        q = fus["heldout_test"][variant]["first_iter"]
        rows[variant] = {
            "label": label, "tau": tau, "tau_rule": rule, **s,
            "first_iter_AUROC": q["AUROC"], "first_iter_ECE": q["ECE"], "first_iter_AURC": q["AURC"],
            "first_iter_Brier": q["Brier"],
            "free_tau": taus[variant]["free"]["tau"], "free_EM": s_free["EM"], "free_F1": s_free["F1"],
            "free_avg_iters": s_free["avg_iters"],
        }
    statics = {f"static_k{CONFIG['rerank_topk'] + t * CONFIG['k_step']}":
               summarize(static(test, t, conf_t["hand"])) for t in range(test.T)}
    orc = summarize(oracle(test))
    ablation = {"dataset": dataset, "backend": backend, "split": "test", "n": test.n,
                "rows": rows, "static": statics, "oracle_cheapest_correct": orc,
                "any_depth_correct_pct": float(100 * test.correct.any(axis=1).mean()),
                "answer_changes_with_depth_pct": float(100 * np.mean(
                    [len(set(a)) > 1 for a in test.answers])),
                "replay_equals_live": check_live(dataset, backend, test, conf_t, taus)}

    sw = {"dataset": dataset, "backend": backend,
          "test": {v: sweep(test, conf_t[v]) for v in ("hand", "learned_orig", "gabrag")},
          "dev": {v: sweep(dev, conf_d[v]) for v in ("hand", "learned_orig", "gabrag")},
          "static_test": {k: {"EM": v["EM"], "F1": v["F1"], "avg_iters": v["avg_iters"]}
                          for k, v in statics.items()},
          "oracle_test": {"EM": orc["EM"], "avg_iters": orc["avg_iters"]},
          "test_best": {v: sweep(test, conf_t[v], select="best") for v in ("hand", "gabrag")},
          "operating_points": {m: {"variant": v, "tau": taus[v][r]["tau"], "select": s}
                               for m, (v, r, s) in LIVE.items()}}

    print(f"\n[{dataset}/{backend}] test n={test.n}; replay == live: "
          + ", ".join(f"{k} {v['identical']}/{v['n']}" for k, v in ablation["replay_equals_live"].items()))
    print(f"  {'row':<20}{'tau':>6}{'EM':>7}{'F1':>7}{'iters':>7}{'AUROC@K5':>10}{'ECE@K5':>8}")
    for variant, _ in ABLATION_ROWS:
        r = rows[variant]
        print(f"  {variant:<20}{r['tau']:>6.2f}{r['EM']:>7.1f}{r['F1']:>7.1f}{r['avg_iters']:>7.2f}"
              f"{r['first_iter_AUROC']:>10.3f}{r['first_iter_ECE']:>8.3f}")
    print("  static: " + ", ".join(f"{k} EM {v['EM']:.1f}" for k, v in statics.items())
          + f" | oracle EM {orc['EM']:.1f} @ {orc['avg_iters']:.2f} iters")
    return ablation, sw


if __name__ == "__main__":
    ablation, sweeps = {}, {}
    for p in sorted(RESULTS_DIR.glob("fusion_*_*.json")):
        if p.stem == "fusion_committed":
            continue
        _, dataset, backend = p.stem.split("_")
        ablation[f"{dataset}_{backend}"], sweeps[f"{dataset}_{backend}"] = run(dataset, backend)
    write_json(RESULTS_DIR / "ablation.json", ablation)
    write_json(RESULTS_DIR / "sweep.json", sweeps)
    print(f"\nwrote {RESULTS_DIR / 'ablation.json'} and {RESULTS_DIR / 'sweep.json'}")
