"""
10_reproduce_baseline.py — Phase 1: reproduce AB-RAG (Kamthan, arXiv:2606.29090).

Stages
  logs       recompute the paper's headline numbers from the committed
             baseline/logs/*.jsonl traces with OUR metric code (zero cost)
  retrieval  recompute the open-retrieval Recall@k table with our Retriever
  fresh      fresh end-to-end run (retrieve -> rerank -> generate -> adaptive loop
             + static K=10) for the backbone available on this machine
             (Qwen2.5-1.5B, HotpotQA, n=200, the paper's setting)

Each stage writes its own JSON under results/reproduction/ and the combined
paper-vs-recomputed-vs-fresh table to results/reproduction.json.

Run:  python scripts/10_reproduce_baseline.py --stage logs|retrieval|fresh|all
"""
import _common  # noqa: F401
import argparse

import numpy as np

from gabrag.config import BASELINE_LOGS, CONFIG, RESULTS_DIR
from gabrag.io import read_json, read_jsonl, write_json, write_jsonl
from gabrag.metrics import auroc, exact_match, high_low_split, summarize_run, token_f1

OUT = RESULTS_DIR / "reproduction"

# ---------------------------------------------------------------------------
# Numbers reported in the AB-RAG paper (transcribed from its Tables; the
# committed baseline/logs/experiment_*.json hold the same values).
# ---------------------------------------------------------------------------
RUNS = {  # run id -> (dataset, baseline backend tag, label)
    "hotpotqa_local": ("hotpotqa", "local", "Qwen-1.5B / HotpotQA"),
    "hotpotqa_ollama": ("hotpotqa", "ollama", "Llama-3.2-3B / HotpotQA"),
    "hotpotqa_claude": ("hotpotqa", "claude", "Claude Haiku / HotpotQA"),
    "triviaqa_claude": ("triviaqa", "claude", "Claude Haiku / TriviaQA"),
}
PAPER = {
    "hotpotqa_local": {"static_EM": 34.5, "static_F1": 47.3, "static_AUROC": 0.612,
                       "abrag_EM": 34.5, "abrag_F1": 46.2, "abrag_avg_iters": 1.09, "abrag_AUROC": 0.600,
                       "high_conf_EM": 34.7, "high_conf_n": 199, "low_conf_EM": 0.0, "low_conf_n": 1,
                       "S1_AUROC": 0.607, "S2_AUROC": 0.517, "S3_AUROC": 0.429},
    "hotpotqa_ollama": {"static_EM": 39.5, "static_F1": 56.3, "static_AUROC": 0.699,
                        "abrag_EM": 45.0, "abrag_F1": 58.3, "abrag_avg_iters": 1.90, "abrag_AUROC": 0.644,
                        "high_conf_EM": 51.6, "high_conf_n": 155, "low_conf_EM": 22.2, "low_conf_n": 45,
                        "S1_AUROC": 0.651, "S2_AUROC": 0.568, "S3_AUROC": 0.550},
    "hotpotqa_claude": {"static_EM": 32.5, "static_F1": 51.5, "static_AUROC": 0.705,
                        "abrag_EM": 33.0, "abrag_F1": 50.7, "abrag_avg_iters": 1.36, "abrag_AUROC": 0.682,
                        "high_conf_EM": 36.5, "high_conf_n": 181, "low_conf_EM": 0.0, "low_conf_n": 19,
                        "S1_AUROC": 0.769, "S2_AUROC": 0.353, "S3_AUROC": 0.572},
    "triviaqa_claude": {"static_EM": 35.5, "static_F1": 50.8, "static_AUROC": 0.773,
                        "abrag_EM": 40.0, "abrag_F1": 53.5, "abrag_avg_iters": 1.81, "abrag_AUROC": 0.733,
                        "high_conf_EM": 57.6, "high_conf_n": 139, "low_conf_EM": 0.0, "low_conf_n": 61,
                        "S1_AUROC": 0.776, "S2_AUROC": 0.374, "S3_AUROC": 0.594},
}
PAPER_SWEEP = {  # tau -> (avg iters, EM), paper's threshold-sweep table
    "hotpotqa_claude": {0.30: (1.00, 32.5), 0.45: (1.14, 32.5), 0.60: (1.36, 33.0), 0.75: (1.98, 34.5), 0.90: (2.61, 35.5)},
    "triviaqa_claude": {0.30: (1.00, 35.5), 0.45: (1.30, 37.0), 0.60: (1.81, 40.0), 0.75: (2.42, 40.0), 0.90: (2.88, 40.0)},
    "hotpotqa_local": {0.30: (1.00, 34.5), 0.45: (1.02, 34.5), 0.60: (1.09, 34.5), 0.75: (1.18, 34.0), 0.90: (1.27, 33.5)},
}
PAPER_RECALL = {
    "hotpotqa": {"n": 500, "corpus": 4963,
                 "bm25": [58.7, 72.8, 80.9, 86.2], "dense": [89.2, 95.3, 97.2, 98.3],
                 "hybrid": [79.8, 93.3, 96.9, 97.6], "reranked": [86.6, 94.0, 97.3, 97.6]},
    "triviaqa": {"n": 200, "corpus": 2582,
                 "bm25": [43.6, 54.1, 63.7, 69.6], "dense": [66.9, 80.6, 89.1, 95.3],
                 "hybrid": [59.4, 75.8, 86.2, 90.8], "reranked": [67.0, 80.3, 88.4, 90.8]},
}
RECALL_KS = [5, 10, 20, 50]


def _adaptive_rows(recs):
    return [{"pred": r["pred_answer"], "gold": r["gold_answer"], "conf": r["final_confidence"],
             "iters": r["iterations_used"]} for r in recs]


def _replay_original(recs, tau, T_max):
    """The original repo's trace replay (06_ablations_and_sweep.py) under the paper's weights."""
    a, b, g = CONFIG["alpha"], CONFIG["beta"], CONFIG["gamma"]
    em, iters = [], []
    for r in recs:
        chosen, it = r["trace"][-1], len(r["trace"])
        for i, s in enumerate(r["trace"]):
            c = float(np.clip(a * s["c_tok"] + b * s["c_con"] + g * s["v_ret"], 0, 1))
            if c >= tau or i + 1 >= T_max:
                chosen, it = s, i + 1
                break
        em.append(exact_match(chosen["answer"], r["gold_answer"]))
        iters.append(it)
    return float(np.mean(iters)), float(100 * np.mean(em))


def stage_logs() -> dict:
    out = {}
    for run, (dataset, tag, label) in RUNS.items():
        recs = read_jsonl(BASELINE_LOGS / f"adaptive_{dataset}_{tag}.jsonl")
        rows = _adaptive_rows(recs)
        s = summarize_run(rows)
        labels = [int(exact_match(r["pred"], r["gold"])) for r in rows]
        split = high_low_split([r["conf"] for r in rows], labels, CONFIG["tau"])
        first_lab = [int(exact_match(r["trace"][0]["answer"], r["gold_answer"])) for r in recs]
        rec = {
            "label": label, "n": len(recs),
            "abrag_EM": s["EM"], "abrag_F1": s["F1"], "abrag_avg_iters": s["avg_iters"],
            "abrag_AUROC": s["conf_auroc"],
            "high_conf_EM": split["high_conf_EM"], "high_conf_n": split["high_conf_n"],
            "low_conf_EM": split["low_conf_EM"], "low_conf_n": split["low_conf_n"],
            # single-signal AUROC on first-iteration answers, as in the original script 06 (part C)
            "S1_AUROC": auroc([r["trace"][0]["c_tok"] for r in recs], first_lab),
            "S2_AUROC": auroc([r["trace"][0]["c_con"] for r in recs], first_lab),
            "S3_AUROC": auroc([r["trace"][0]["v_ret"] for r in recs], first_lab),
        }
        static_path = BASELINE_LOGS / f"static_cache_{dataset}_{tag}.jsonl"
        if static_path.exists():      # raw static answers are committed only for TriviaQA/Claude
            gold = {r["qid"]: r["gold_answer"] for r in recs}
            st = [{"pred": d["pred"], "gold": gold[d["qid"]], "conf": d["conf"], "iters": 1}
                  for d in read_jsonl(static_path) if d["qid"] in gold]
            ss = summarize_run(st)
            rec.update({"static_EM": ss["EM"], "static_F1": ss["F1"],
                        "static_AUROC": ss["conf_auroc"], "static_source": "raw answers"})
        else:                         # only the summary JSON exists; nothing to recompute
            ej = read_json(BASELINE_LOGS / f"experiment_{dataset}_{tag}.json")["static"]
            rec.update({"static_EM": ej["EM"], "static_F1": ej["F1"],
                        "static_AUROC": ej["conf_auroc"],
                        "static_source": "committed summary JSON (raw static answers not committed)"})
        if run in PAPER_SWEEP:
            rec["sweep"] = {f"{tau:.2f}": dict(zip(("avg_iters", "EM"),
                                                   _replay_original(recs, tau, CONFIG["T_max"])))
                            for tau in PAPER_SWEEP[run]}
        out[run] = rec

    # comparison table + gate
    table, worst = [], 0.0
    tol = {"EM": 0.1, "F1": 0.1, "avg_iters": 0.01, "AUROC": 0.001, "n": 0}
    for run, rec in out.items():
        for key, paper_v in PAPER[run].items():
            kind = key.split("_")[-1] if not key.endswith("avg_iters") else "avg_iters"
            ours = rec[key]
            # the paper rounds; compare our value rounded to the paper's precision
            nd = {"EM": 1, "F1": 1, "avg_iters": 2, "AUROC": 3, "n": 0}[kind]
            delta = round(round(ours, nd) - paper_v, 6)
            recomputable = not (key.startswith("static") and "summary" in rec["static_source"])
            ok = abs(delta) <= tol[kind] + 1e-9
            table.append({"run": run, "metric": key, "paper": paper_v, "recomputed": ours,
                          "recomputed_rounded": round(ours, nd), "delta": delta,
                          "recomputed_from_raw": recomputable, "match": ok})
            if recomputable and kind in ("EM", "F1"):
                worst = max(worst, abs(delta))
        for tau, (p_it, p_em) in PAPER_SWEEP.get(run, {}).items():
            o = rec["sweep"][f"{tau:.2f}"]
            for name, pv, ov, nd in (("avg_iters", p_it, o["avg_iters"], 2), ("EM", p_em, o["EM"], 1)):
                delta = round(round(ov, nd) - pv, 6)
                table.append({"run": run, "metric": f"sweep_tau{tau:.2f}_{name}", "paper": pv,
                              "recomputed": ov, "recomputed_rounded": round(ov, nd), "delta": delta,
                              "recomputed_from_raw": True,
                              "match": abs(delta) <= tol[name] + 1e-9})
    for t in table:
        t["category"] = ("sweep" if t["metric"].startswith("sweep") else
                         "single_signal" if t["metric"][:2] in ("S1", "S2", "S3") else "headline")
        if not t["match"] and t["category"] == "sweep":
            t["note"] = ("not recomputable from the released traces: they are censored at the "
                         "run-time threshold tau=0.6 (no iteration is logged after the first one "
                         "with conf >= 0.6), so replay at tau > 0.6 cannot add iterations, and at "
                         "tau = 0.30 the paper's EM equals its static K=10 EM although the loop "
                         "stops at K=5")
        if not t["match"] and t["metric"] == "S3_AUROC":
            t["one_minus_recomputed"] = round(1 - t["recomputed"], 3)
            t["note"] = ("paper value equals 1 - ours (penalty-sign AUROC reported in a table "
                         "that describes S3 as a reward)" if abs(1 - t["recomputed"] - t["paper"]) < 6e-4
                         else "paper value is the +variance AUROC of baseline/logs/signal_diag_*.json "
                              "(raw variance, final answers), not the first-iteration v_ret AUROC")
    mism = [t for t in table if not t["match"]]
    head_mism = [t for t in mism if t["category"] == "headline"]
    res = {"runs": out, "comparison": table, "n_compared": len(table), "n_mismatch": len(mism),
           "n_headline_compared": sum(t["category"] == "headline" for t in table),
           "n_headline_mismatch": len(head_mism),
           "mismatches": mism, "max_abs_delta_EM_F1": worst,
           "gate_within_0.1": worst <= 0.1 + 1e-9 and not head_mism}
    write_json(OUT / "from_logs.json", res)
    print(f"[logs] headline numbers: {res['n_headline_compared']} compared, "
          f"{len(head_mism)} mismatches; max |delta| on EM/F1 = {worst:.2f}")
    print(f"[logs] other numbers (single-signal AUROC, tau sweep): {len(mism) - len(head_mism)} "
          f"of {len(table) - res['n_headline_compared']} differ (see notes in from_logs.json)")
    for t in mism:
        print(f"   {t['category']:<13} {t['run']:<16} {t['metric']:<24} paper={t['paper']}  ours={t['recomputed']:.4f}")
    return res


def stage_retrieval() -> dict:
    import torch
    from gabrag.retrieval import PoolStore, recall_at_k
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = {}
    for dataset, ref in PAPER_RECALL.items():
        store = PoolStore(dataset, ref["n"], device=dev)
        store.build_all()
        agg = {m: {k: [] for k in RECALL_KS} for m in ("bm25", "dense", "hybrid", "reranked")}
        for r in store.rows:
            raw = store.raw(r)
            for m in agg:
                for k in RECALL_KS:
                    agg[m][k].append(recall_at_k(raw[m], r["gold_pids"], k))
        ours = {m: [float(100 * np.mean(agg[m][k])) for k in RECALL_KS] for m in agg}
        delta = {m: [round(round(o, 1) - p, 1) for o, p in zip(ours[m], ref[m])] for m in agg}
        out[dataset] = {"n": len(store.rows), "corpus_size": len(store.corpus),
                        "paper_n": ref["n"], "paper_corpus": ref["corpus"], "ks": RECALL_KS,
                        "ours": ours, "paper": {m: ref[m] for m in agg}, "delta": delta,
                        "max_abs_delta": max(abs(d) for v in delta.values() for d in v)}
        store.release()
        print(f"[retrieval] {dataset}: n={len(store.rows)} corpus={len(store.corpus)} "
              f"max |delta| vs paper = {out[dataset]['max_abs_delta']}")
        for m in agg:
            print(f"   {m:<9} ours={[round(x, 1) for x in ours[m]]}  paper={ref[m]}")
    write_json(OUT / "retrieval_recall.json", out)
    return out


# Weight configurations for the fresh run. "stated" is what the paper and configs/config.py
# give. "as_released" is what the released HotpotQA/Qwen and HotpotQA/Claude traces were
# actually produced with (recovered exactly by least squares in stage_weights()).
WEIGHTS = {"stated": (0.7, 0.05, 0.25), "as_released": (0.5, 0.4, -0.1)}


def stage_weights() -> dict:
    """Recover (alpha, beta, gamma) of each released trace from its logged signals and conf."""
    out = {}
    for run, (dataset, tag, _) in RUNS.items():
        X, y = [], []
        for r in read_jsonl(BASELINE_LOGS / f"adaptive_{dataset}_{tag}.jsonl"):
            for s in r["trace"]:
                X.append([s["c_tok"], s["c_con"], s["v_ret"]])
                y.append(s["conf"])
        X, y = np.array(X), np.array(y)
        m = (y > 1e-3) & (y < 1 - 1e-3)                     # un-clipped rows
        w = np.linalg.lstsq(X[m], y[m], rcond=None)[0]
        stated = np.array(WEIGHTS["stated"])
        out[run] = {"n_iterations": int(len(y)), "fitted_alpha_beta_gamma": [round(float(v), 2) for v in w],
                    "max_abs_residual_fitted": float(np.abs(X[m] @ w - y[m]).max()),
                    "max_abs_residual_stated_weights": float(np.abs(np.clip(X @ stated, 0, 1) - y).max()),
                    "matches_stated_weights": bool(np.allclose(w, stated, atol=5e-3))}
        print(f"[weights] {run:<16} fitted (a,b,g) = {out[run]['fitted_alpha_beta_gamma']}  "
              f"-> {'stated (0.7, 0.05, 0.25)' if out[run]['matches_stated_weights'] else 'NOT the stated weights'}")
    write_json(OUT / "released_trace_weights.json", out)
    return out


def stage_fresh(backend: str = "qwen", dataset: str = "hotpotqa") -> dict:
    """Fresh run of original AB-RAG + static K=10 in the paper's setting, through gabrag.loop."""
    import torch
    from tqdm import tqdm
    from gabrag.generation import CachedGenerator
    from gabrag.loop import OriginalConfidence, run_adaptive, run_static
    from gabrag.retrieval import PoolStore
    from gabrag.signals import S2Scorer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    n = CONFIG["settings"]["paper"][dataset]
    store = PoolStore(dataset, n, device=dev)
    store.build_all()
    store.release()
    gen = CachedGenerator(backend, device=dev)
    s2 = S2Scorer(device=dev)
    tag = {"qwen": "local"}.get(backend)
    theirs = ({r["qid"]: r for r in read_jsonl(BASELINE_LOGS / f"adaptive_{dataset}_{tag}.jsonl")}
              if tag else None)
    run = f"{dataset}_{'local' if backend == 'qwen' else backend}"
    res = {"run": run, "backend": backend, "model": CONFIG["backends"][backend]["model"],
           "n": len(store.rows), "configs": {}}
    for cfg, weights in WEIGHTS.items():
        conf_fn = OriginalConfidence(s2, weights)
        adaptive, static = [], []
        for r in tqdm(store.rows, desc=f"fresh AB-RAG ({backend}, {cfg} weights)", mininterval=30):
            pool = store.pool(r)
            adaptive.append(run_adaptive(r, pool, gen, conf_fn, tau=CONFIG["tau"]))
            static.append(run_static(r, pool, gen, conf_fn, K=10))
        write_jsonl(OUT / f"fresh_adaptive_{dataset}_{backend}_{cfg}.jsonl", adaptive)
        write_jsonl(OUT / f"fresh_static10_{dataset}_{backend}_{cfg}.jsonl", static)
        a_rows, s_rows = _adaptive_rows(adaptive), _adaptive_rows(static)
        a, s = summarize_run(a_rows), summarize_run(s_rows)
        labels = [int(exact_match(r["pred"], r["gold"])) for r in a_rows]
        split = high_low_split([r["conf"] for r in a_rows], labels, CONFIG["tau"])
        first_lab = [int(exact_match(r["trace"][0]["answer"], r["gold_answer"])) for r in adaptive]
        fresh = {"static_EM": s["EM"], "static_F1": s["F1"], "static_AUROC": s["conf_auroc"],
                 "abrag_EM": a["EM"], "abrag_F1": a["F1"], "abrag_avg_iters": a["avg_iters"],
                 "abrag_AUROC": a["conf_auroc"],
                 "high_conf_EM": split["high_conf_EM"], "high_conf_n": split["high_conf_n"],
                 "low_conf_EM": split["low_conf_EM"], "low_conf_n": split["low_conf_n"],
                 "S1_AUROC": auroc([r["trace"][0]["S1"] for r in adaptive], first_lab),
                 "S2_AUROC": auroc([r["trace"][0]["S2"] for r in adaptive], first_lab),
                 "S3_AUROC": auroc([r["trace"][0]["S3"] for r in adaptive], first_lab)}
        agree = None
        if theirs:       # per-question agreement with the authors' released trace
            m = len(adaptive)
            pairs = [(theirs[r["qid"]], r) for r in adaptive]
            diff = lambda k_old, k_new: [abs(o["trace"][0][k_old] - r["trace"][0][k_new]) for o, r in pairs]
            agree = {"n": m,
                     "same_first_answer_pct": 100 * sum(o["trace"][0]["answer"] == r["trace"][0]["answer"] for o, r in pairs) / m,
                     "same_final_answer_pct": 100 * sum(o["pred_answer"] == r["pred_answer"] for o, r in pairs) / m,
                     "same_iterations_pct": 100 * sum(o["iterations_used"] == r["iterations_used"] for o, r in pairs) / m,
                     "first_iter_mean_abs_diff": {"S1": float(np.mean(diff("c_tok", "S1"))),
                                                  "S2": float(np.mean(diff("c_con", "S2"))),
                                                  "S3": float(np.mean(diff("v_ret", "S3"))),
                                                  "conf": float(np.mean(diff("conf", "conf")))}}
        res["configs"][cfg] = {"weights_alpha_beta_gamma": list(weights), "fresh": fresh,
                               "agreement_with_released_trace": agree}
        print(f"[fresh/{cfg}] {run}: static EM {fresh['static_EM']:.1f} F1 {fresh['static_F1']:.1f} | "
              f"AB-RAG EM {fresh['abrag_EM']:.1f} F1 {fresh['abrag_F1']:.1f} "
              f"iters {fresh['abrag_avg_iters']:.2f} AUROC {fresh['abrag_AUROC']:.3f} | "
              f"high/low n {fresh['high_conf_n']}/{fresh['low_conf_n']}")
        if agree:
            print(f"        vs released trace: first answer {agree['same_first_answer_pct']:.1f}%, final answer "
                  f"{agree['same_final_answer_pct']:.1f}%, iterations {agree['same_iterations_pct']:.1f}%, "
                  f"mean |d conf| {agree['first_iter_mean_abs_diff']['conf']:.4f}")
    res["gen_cache"] = {"hits": gen.hits, "misses": gen.misses}
    write_json(OUT / f"fresh_{dataset}_{backend}.json", res)
    return res


def combine() -> None:
    """results/reproduction.json: paper vs recomputed-from-logs vs fresh, with deltas."""
    logs = read_json(OUT / "from_logs.json") if (OUT / "from_logs.json").exists() else None
    fresh_all = {}
    for p in sorted(OUT.glob("fresh_*.json")):
        d = read_json(p)
        fresh_all[d["run"]] = d
    table = []
    for run, paper in PAPER.items():
        for key, pv in paper.items():
            row = {"run": run, "label": RUNS[run][2], "metric": key, "paper": pv,
                   "recomputed_from_logs": None, "delta_logs": None}
            if logs:
                lr = next(t for t in logs["comparison"] if t["run"] == run and t["metric"] == key)
                row["recomputed_from_logs"] = lr["recomputed"] if lr["recomputed_from_raw"] else None
                row["delta_logs"] = lr["delta"] if lr["recomputed_from_raw"] else None
            for cfg in WEIGHTS:
                fv = fresh_all[run]["configs"][cfg]["fresh"][key] if run in fresh_all else None
                row[f"fresh_{cfg}"] = fv
                row[f"delta_fresh_{cfg}"] = None if fv is None else round(fv - pv, 4)
            table.append(row)
    out = {"source_paper": "Kamthan, AB-RAG, arXiv:2606.29090 (2026)", "table": table,
           "logs_gate_within_0.1": logs["gate_within_0.1"] if logs else None,
           "logs_summary": {k: logs[k] for k in ("n_compared", "n_mismatch", "n_headline_compared",
                                                 "n_headline_mismatch")} if logs else None,
           "fresh_runs": {k: {"model": v["model"], "n": v["n"],
                              "agreement_with_released_trace": {c: x["agreement_with_released_trace"]
                                                                for c, x in v["configs"].items()}}
                          for k, v in fresh_all.items()}}
    for name in ("retrieval_recall", "released_trace_weights"):
        if (OUT / f"{name}.json").exists():
            out[name] = read_json(OUT / f"{name}.json")
    write_json(RESULTS_DIR / "reproduction.json", out)
    print(f"wrote {RESULTS_DIR / 'reproduction.json'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["logs", "retrieval", "fresh", "all", "combine"])
    ap.add_argument("--backend", default="qwen")
    args = ap.parse_args()
    if args.stage in ("logs", "all"):
        stage_logs()
        stage_weights()
    if args.stage in ("retrieval", "all"):
        stage_retrieval()
    if args.stage in ("fresh", "all"):
        stage_fresh(args.backend)
    combine()
