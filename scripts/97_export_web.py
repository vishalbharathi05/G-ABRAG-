"""
97_export_web.py — export the data behind the project website (web/data.json).

Everything comes from results/ and the cached reranked pools; nothing is invented.
  * demo: a sample of TEST questions per setting with the evidence passages, the answer at
    every depth, all signals, the baseline confidence and the G-ABRAG probability
  * models: the fitted G-ABRAG calibrators (raw-scale coefficients) for the live playground
  * arrays for the deployment simulator, tau sweeps, reliability bins, signal AUROCs,
    the main table and paired statistics
"""
import _common  # noqa: F401
import json

import numpy as np

from gabrag.config import CONFIG, RESULTS_DIR, ROOT
from gabrag.io import read_json
from gabrag.metrics import normalize
from gabrag.replay import load_traces, policy
from gabrag.retrieval import PoolStore

OUT = ROOT / "web" / "data.json"
SETTINGS = [("hotpotqa", "qwen"), ("triviaqa", "qwen"), ("hotpotqa", "llama"), ("triviaqa", "llama")]
N_WIN, N_LOSE, N_RAND = 14, 6, 16


def r3(x):
    return float(np.round(float(x), 3))


def export_setting(d, b):
    fus = read_json(RESULTS_DIR / f"fusion_{d}_{b}.json")
    preds = read_json(RESULTS_DIR / "fusion_preds" / f"{d}_{b}.json")
    test = load_traces(preds["trace"]).subset(preds["test_qids"])
    ch, cg = np.array(preds["conf_test"]["hand"]), np.array(preds["conf_test"]["gabrag"])
    tau_g = fus["tau"]["gabrag"]["iso_cost"]["tau"]
    tau_b = fus["tau"]["gabrag"]["free_best"]["tau"]
    a = policy(test, ch, CONFIG["tau"])
    g = policy(test, cg, tau_g)
    gb = policy(test, cg, tau_b, "best")

    # pick questions: where G-ABRAG (iso or best-answer) is right and the baseline wrong, the reverse,
    # and a seeded random sample; all from the TEST split
    rng = np.random.RandomState(CONFIG["seed"])
    win = [i for i in range(test.n) if a["correct"][i] == 0 and (g["correct"][i] == 1 or gb["correct"][i] == 1)]
    lose = [i for i in range(test.n) if a["correct"][i] == 1 and g["correct"][i] == 0]
    rest = [i for i in range(test.n) if i not in set(win) | set(lose)]
    pick = ([("gabrag_wins", i) for i in rng.permutation(win)[:N_WIN]] +
            [("baseline_wins", i) for i in rng.permutation(lose)[:N_LOSE]] +
            [("typical", i) for i in rng.permutation(rest)[:N_RAND]])

    store = PoolStore(d, CONFIG["settings"]["ext"][d], device="cpu")
    rows = {r["qid"]: r for r in store.rows}
    demo = []
    for tag, i in pick:
        i = int(i)
        pool = store.pool(rows[test.qids[i]])
        demo.append({
            "qid": test.qids[i], "tag": tag, "question": test.questions[i], "gold": test.gold[i],
            "passages": [{"text": t[:900], "score": r3(s)} for t, s in zip(pool.texts[:15], pool.scores[:15])],
            "iters": [{"K": int(test.feats["K"][i, t]), "answer": test.answers[i][t],
                       "correct": int(test.correct[i, t]), "f1": r3(test.f1[i, t]),
                       "S1": r3(test.feats["S1"][i, t]), "S2": r3(test.feats["S2"][i, t]),
                       "S3": r3(test.feats["S3"][i, t]), "g_lex": r3(test.feats["g_lex"][i, t]),
                       "g_nli": r3(test.feats["g_nli"][i, t]), "exact": int(test.feats["exact"][i, t]),
                       "conf_hand": r3(ch[i, t]), "p": r3(cg[i, t]),
                       "latency": r3(test.gen_latency[i, t])} for t in range(test.T)],
        })
    order = {"gabrag_wins": 0, "typical": 1, "baseline_wins": 2}
    demo.sort(key=lambda q: order[q["tag"]])

    main = read_json(RESULTS_DIR / f"main_{d}_{b}.json")
    st = read_json(RESULTS_DIR / "stats.json")[f"{d}_{b}"]
    sw = read_json(RESULTS_DIR / "sweep.json")[f"{d}_{b}"]
    ab = read_json(RESULTS_DIR / "ablation.json")[f"{d}_{b}"]
    m_nonli = read_json(RESULTS_DIR / "fusion_models" / f"{d}_{b}__gabrag_no_nli.json")
    meth = ["static_k5", "static_k10", "static_k15", "abrag", "gabrag", "abrag_tuned", "gabrag_free", "gabrag_free_best"]
    return {
        "key": f"{d}_{b}", "dataset": d, "backend": b, "label": f"{CONFIG['backends'][b]['label']} · {'HotpotQA' if d == 'hotpotqa' else 'TriviaQA'}",
        "n_test": test.n, "n_dev": fus["n_dev"],
        "tau": {"baseline": CONFIG["tau"], "gabrag": tau_g, "gabrag_best": tau_b},
        "demo": demo,
        "k5": {"p": [r3(x) for x in cg[:, 0]], "hand": [r3(x) for x in ch[:, 0]], "y": [int(x) for x in test.correct[:, 0]]},
        "methods": {k: {x: (r3(main["methods"][k][x]) if isinstance(main["methods"][k][x], float) else main["methods"][k][x])
                        for x in ("EM", "F1", "avg_iters", "AUROC", "ECE", "avg_total_latency_s", "iters_hist")}
                    | {"tau": main["tau"].get(k), "EM_ci": [r3(v) for v in st["methods"][k]["EM"]["ci95"]] if k in st["methods"] else None}
                    for k in meth},
        "stats": {c: {"dEM": r3(st["comparisons"][c]["EM"]["diff"]), "ci": [r3(v) for v in st["comparisons"][c]["EM"]["ci95"]],
                      "p": r3(st["comparisons"][c]["mcnemar"]["p_exact"]), "dIt": r3(st["comparisons"][c]["avg_iters"]["diff"])}
                  for c in ("gabrag_vs_abrag", "gabrag_free_vs_abrag_tuned", "gabrag_free_best_vs_abrag")},
        "conf_stats": {"dAUROC": r3(st["confidence_first_iter"]["gabrag_vs_hand"]["AUROC"]["diff"]),
                       "ci": [r3(v) for v in st["confidence_first_iter"]["gabrag_vs_hand"]["AUROC"]["ci95"]],
                       "p": float(st["confidence_first_iter"]["gabrag_vs_hand"]["AUROC"]["p_boot"])},
        "ablation": {v: {"AUROC": r3(ab["rows"][v]["first_iter_AUROC"]), "ECE": r3(ab["rows"][v]["first_iter_ECE"]),
                         "EM": r3(ab["rows"][v]["EM"])}
                     for v in ("hand", "hand_s2star_rebal", "learned_orig", "gabrag", "gabrag_no_nli", "gabrag_no_lex", "gabrag_no_S1")},
        "sweep": {v: [{"tau": p["tau"], "EM": r3(p["EM"]), "it": r3(p["avg_iters"])} for p in sw["test"][v]] for v in ("hand", "gabrag")},
        "sweep_best": [{"tau": p["tau"], "EM": r3(p["EM"]), "it": r3(p["avg_iters"])} for p in sw["test_best"]["gabrag"]],
        "static": {k: {"EM": r3(v["EM"]), "it": r3(v["avg_iters"])} for k, v in sw["static_test"].items()},
        "reliability": {v: [{"conf": x["conf"], "acc": x["acc"], "n": x["n"]} for x in fus["heldout_test"][v]["reliability_all_iters"] if x["n"] >= 5]
                        for v in ("hand", "gabrag")},
        "ece_all": {v: r3(fus["heldout_test"][v]["all_iters"]["ECE"]) for v in ("hand", "gabrag")},
        "model_nonli": {"features": m_nonli["features"], "coef_raw": m_nonli["coef_raw"], "intercept_raw": m_nonli["intercept_raw"],
                        "mean": dict(zip(m_nonli["features"], m_nonli["mean"])),
                        "tau_iso": fus["tau"]["gabrag_no_nli"]["iso_cost"]["tau"]},
        "weights": fus["gabrag_effective_weights"]["standardized"],
        "model_full": {"features": fus["models"]["gabrag"]["features"], "coef_raw": fus["models"]["gabrag"]["coef_raw"],
                       "intercept_raw": fus["models"]["gabrag"]["intercept_raw"], "C": fus["models"]["gabrag"]["C"],
                       "mean": dict(zip(fus["models"]["gabrag"]["features"], fus["models"]["gabrag"]["mean"]))},
        "C_paper": {v: fus["models"][v]["C"] for v in ("gabrag", "learned_orig", "gabrag_no_nli")},
        "nli_ms": {k: r3(v["nli_ms"]) for k, v in main["grounding_latency_per_iteration"].items()},
        "tokens": {k: {"prompt": r3(main["methods"][k]["avg_prompt_tokens"]), "calls": r3(main["methods"][k]["avg_llm_calls"]),
                       "latency": r3(main["methods"][k]["avg_total_latency_s"])}
                   for k in meth},
    }


ROW_FEATS = ["S1", "S2", "S2star", "S3", "g_lex", "g_nli", "exact", "K"]


def export_rows(d, b):
    """Per-question rows of the dev and test split (all questions) for the in-browser
    training lab, the confidence swarm, the game and the chat simulation."""
    preds = read_json(RESULTS_DIR / "fusion_preds" / f"{d}_{b}.json")
    ts = load_traces(preds["trace"])
    out = {}
    for split, qids in (("dev", preds["dev_qids"]), ("test", preds["test_qids"])):
        s = ts.subset(qids)
        part = {"y": s.correct.astype(int).tolist(),
                "hand": np.round(np.array(preds[f"conf_{split}"]["hand"]), 3).tolist(),
                "F": {f: np.round(s.feats[f], 3).tolist() for f in ROW_FEATS}}
        if split == "test":
            part["p"] = np.round(np.array(preds["conf_test"]["gabrag"]), 3).tolist()
            part["q"] = [q[:160] for q in s.questions]
            part["gold"] = [g[:60] for g in s.gold]
            part["ans"] = [[a[:90] for a in row] for row in s.answers]
            part["qid"] = s.qids
        out[split] = part
    path = ROOT / "web" / f"rows_{d}_{b}.json"
    path.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {path.name} ({path.stat().st_size / 1e3:.0f} kB)")


def main() -> None:
    sig = read_json(RESULTS_DIR / "signal_auroc.json")
    fc = read_json(RESULTS_DIR / "fusion_committed.json")
    data = {
        "settings": [export_setting(d, b) for d, b in SETTINGS],
        "signal_auroc": {k: {s: r3(v["final"][s]) for s in ("S1", "S2", "S2star", "g_lex", "g_nli", "S3")} | {"n": v["final"]["n"]}
                         for k, v in sig.items() if not k.startswith("paper_")},
        "public_traces": {k: {"hand": r3(v["final_answers"]["hand"]["AUROC"]), "gabrag": r3(v["final_answers"]["gabrag"]["AUROC"]),
                              "hand_ece": r3(v["final_answers"]["hand"]["ECE"]), "gabrag_ece": r3(v["final_answers"]["gabrag"]["ECE"])}
                          for k, v in fc.items()},
        "config": {"T_max": CONFIG["T_max"], "k0": CONFIG["rerank_topk"], "k_step": CONFIG["k_step"],
                   "hand_weights": [CONFIG["alpha"], CONFIG["beta"], CONFIG["gamma"]], "tau": CONFIG["tau"]},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.2f} MB); demo questions:",
          [len(s["demo"]) for s in data["settings"]])
    for d, b in SETTINGS:
        export_rows(d, b)


if __name__ == "__main__":
    main()
