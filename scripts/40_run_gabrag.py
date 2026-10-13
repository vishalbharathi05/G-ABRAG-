"""
40_run_gabrag.py — Phase 4: run G-ABRAG and all baselines live on the TEST split.

Every method goes through the same ``gabrag.loop`` code with the same cached
reranked pools and the same generator; only the confidence function and tau
differ:

  static_k5 / static_k10 / static_k15   one pass at fixed K
  abrag          original AB-RAG: hand-weighted S1/S2/S3, tau = 0.6
  abrag_tuned    same confidence, tau re-chosen on dev (max dev EM)
  gabrag         calibrated fusion with S2*, tau chosen on dev at iso-cost
                 (dev avg iterations <= AB-RAG's) and frozen
  gabrag_free    same model, tau = argmax dev EM (no cost constraint)

tau and the fusion weights come from results/fusion_<dataset>_<backend>.json
(fitted on dev only). Generation, NLI and S2 calls are disk-cached, so a re-run
makes no new model calls; the first run measured the latencies stored in the
caches.

Outputs
  results/runs/<dataset>_<backend>__<method>.jsonl   full traces
  results/main_<dataset>_<backend>.json              summary of all methods

Run:  python scripts/40_run_gabrag.py [--dataset hotpotqa --backend qwen]
"""
import _common  # noqa: F401
import argparse
import math
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from gabrag.config import CONFIG, K_SCHEDULE, RESULTS_DIR
from gabrag.fusion import FusionModel
from gabrag.generation import CachedGenerator
from gabrag.io import read_json, set_seed, write_json, write_jsonl
from gabrag.loop import FusedConfidence, OriginalConfidence, run_adaptive, run_static
from gabrag.metrics import auroc, aurc, brier, ece, exact_match, token_f1
from gabrag.retrieval import PoolStore
from gabrag.signals import NLIScorer, S2Scorer, g_lex


def benchmark_grounding(store, rows, gen, dev, n_q=40) -> dict:
    """Wall-clock cost of the grounding signals per loop iteration (uncached NLI, warm model)."""
    with tempfile.TemporaryDirectory() as tmp:
        nli = NLIScorer(device=dev, cache_path=Path(tmp) / "bench.jsonl")
        nli.g_nli("warm up?", "yes", ["warm up passage"])
        res = {}
        for K in K_SCHEDULE:
            t_nli, t_lex = [], []
            for r in rows[:n_q]:
                texts = store.pool(r).top(K)[1]
                ans = gen.generate(r["question"], texts)["answer"]
                q = r["question"] + f" [bench K={K}]"      # unique hypothesis -> no cache reuse across K
                if dev == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                nli.g_nli(q, ans, texts)
                if dev == "cuda":
                    torch.cuda.synchronize()
                t_nli.append(time.perf_counter() - t0)
                t0 = time.perf_counter()
                g_lex(ans, texts)
                t_lex.append(time.perf_counter() - t0)
            res[str(K)] = {"nli_s": float(np.mean(t_nli)), "g_lex_s": float(np.mean(t_lex)),
                           "nli_ms": float(1000 * np.mean(t_nli)), "g_lex_ms": float(1000 * np.mean(t_lex))}
    return res


def summarise(recs: list[dict], ground_lat: dict | None) -> dict:
    y = np.array([exact_match(r["pred_answer"], r["gold_answer"]) for r in recs])
    f1 = np.array([token_f1(r["pred_answer"], r["gold_answer"]) for r in recs])
    conf = np.array([r["final_confidence"] for r in recs])
    iters = np.array([r["iterations_used"] for r in recs])
    gen_lat = np.array([r["gen_latency_s"] for r in recs])
    ret_lat = np.array([r["retrieval_latency_s"] for r in recs])
    sig_lat = np.zeros(len(recs))
    if ground_lat is not None:
        sig_lat = np.array([sum(ground_lat[str(s["K"])]["nli_s"] + ground_lat[str(s["K"])]["g_lex_s"]
                                for s in r["trace"]) for r in recs])
    return {
        "n": len(recs), "EM": float(100 * y.mean()), "F1": float(100 * f1.mean()),
        "avg_iters": float(iters.mean()),
        "iters_hist": [int((iters == k).sum()) for k in range(1, CONFIG["T_max"] + 1)],
        "AUROC": auroc(conf, y), "ECE": ece(conf, y, CONFIG["ece_bins"]), "Brier": brier(conf, y),
        "AURC": aurc(conf, y),
        "avg_llm_calls": float(np.mean([r["n_llm_calls"] for r in recs])),
        "avg_prompt_tokens": float(np.mean([r["n_prompt_tokens"] for r in recs])),
        "avg_new_tokens": float(np.mean([r["n_new_tokens"] for r in recs])),
        "avg_retrieval_latency_s": float(ret_lat.mean()),
        "avg_gen_latency_s": float(gen_lat.mean()),
        "avg_grounding_latency_s": float(sig_lat.mean()),
        "avg_total_latency_s": float((ret_lat + gen_lat + sig_lat).mean()),
        "stopped_confident": int(sum(r["stop_reason"] == "confident" for r in recs)),
    }


def gate(recs: list[dict], method: str) -> None:
    for r in recs:
        assert r["trace"], f"{method}: empty trace for {r['qid']}"
        assert 1 <= r["iterations_used"] <= CONFIG["T_max"], f"{method}: bad iteration count"
        for s in r["trace"]:
            for k, v in s.items():
                assert not (isinstance(v, float) and math.isnan(v)), f"{method}: NaN in {k} ({r['qid']})"


def run(dataset: str, backend: str) -> None:
    set_seed()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    fus = read_json(RESULTS_DIR / f"fusion_{dataset}_{backend}.json")
    preds = read_json(RESULTS_DIR / "fusion_preds" / f"{dataset}_{backend}.json")
    test_q = set(preds["test_qids"])
    store = PoolStore(dataset, CONFIG["settings"]["ext"][dataset], device=dev)
    rows = [r for r in store.rows if r["qid"] in test_q]
    assert len(rows) == len(test_q) and not (test_q & set(preds["dev_qids"]))
    gen = CachedGenerator(backend, device=dev)
    s2, nli = S2Scorer(device=dev), NLIScorer(device=dev)
    orig = OriginalConfidence(s2)
    fused = FusedConfidence(FusionModel.from_json(fus["models"]["gabrag"]), s2, nli)
    taus = {"abrag": CONFIG["tau"], "abrag_tuned": fus["tau"]["hand"]["free"]["tau"],
            "gabrag": fus["tau"]["gabrag"]["iso_cost"]["tau"],
            "gabrag_free": fus["tau"]["gabrag"]["free"]["tau"],
            "abrag_best": CONFIG["tau"],
            "abrag_tuned_best": fus["tau"]["hand"]["free_best"]["tau"],
            "gabrag_best": fus["tau"]["gabrag"]["iso_cost_best"]["tau"],
            "gabrag_free_best": fus["tau"]["gabrag"]["free_best"]["tau"]}
    methods = {
        "static_k5": lambda r, p: run_static(r, p, gen, orig, K=5),
        "static_k10": lambda r, p: run_static(r, p, gen, orig, K=10),
        "static_k15": lambda r, p: run_static(r, p, gen, orig, K=15),
        "abrag": lambda r, p: run_adaptive(r, p, gen, orig, tau=taus["abrag"]),
        "abrag_tuned": lambda r, p: run_adaptive(r, p, gen, orig, tau=taus["abrag_tuned"]),
        "gabrag": lambda r, p: run_adaptive(r, p, gen, fused, tau=taus["gabrag"]),
        "gabrag_free": lambda r, p: run_adaptive(r, p, gen, fused, tau=taus["gabrag_free"]),
        # extension: return the highest-confidence visited answer instead of the last one
        "abrag_best": lambda r, p: run_adaptive(r, p, gen, orig, tau=taus["abrag_best"], select_best=True),
        "abrag_tuned_best": lambda r, p: run_adaptive(r, p, gen, orig, tau=taus["abrag_tuned_best"], select_best=True),
        "gabrag_best": lambda r, p: run_adaptive(r, p, gen, fused, tau=taus["gabrag_best"], select_best=True),
        "gabrag_free_best": lambda r, p: run_adaptive(r, p, gen, fused, tau=taus["gabrag_free_best"], select_best=True),
    }
    n_calls = len(rows) * CONFIG["T_max"]
    print(f"[{dataset}/{backend}] test questions: {len(rows)}; worst-case LLM calls per adaptive "
          f"method: {n_calls} (served from cache when present); API cost: $0 (local model)", flush=True)

    ground_lat = benchmark_grounding(store, rows, gen, dev)
    summary = {"dataset": dataset, "backend": backend, "model": CONFIG["backends"][backend]["model"],
               "split": "test", "n_test": len(rows), "tau": taus,
               "grounding_latency_per_iteration": ground_lat, "methods": {}}
    for name, fn in methods.items():
        recs = [fn(r, store.pool(r)) for r in tqdm(rows, desc=f"{dataset}/{backend}/{name}", mininterval=30)]
        gate(recs, name)
        write_jsonl(RESULTS_DIR / "runs" / f"{dataset}_{backend}__{name}.jsonl", recs)
        summary["methods"][name] = summarise(recs, ground_lat if name.startswith("gabrag") else None)
    summary["gen_cache"] = {"hits": gen.hits, "misses": gen.misses}
    summary["gate4"] = {"all_runs_finished": True, "every_record_has_trace": True,
                        "max_avg_iters": max(m["avg_iters"] for m in summary["methods"].values()),
                        "T_max": CONFIG["T_max"], "no_nan": True}
    write_json(RESULTS_DIR / f"main_{dataset}_{backend}.json", summary)

    print(f"\n{'method':<14}{'tau':>6}{'EM':>7}{'F1':>7}{'iters':>7}{'AUROC':>7}{'ECE':>7}{'AURC':>7}{'lat(s)':>8}")
    for name, m in summary["methods"].items():
        tau = taus.get(name)
        print(f"{name:<14}{(f'{tau:.2f}' if tau is not None else '-'):>6}{m['EM']:>7.1f}{m['F1']:>7.1f}"
              f"{m['avg_iters']:>7.2f}{m['AUROC']:>7.3f}{m['ECE']:>7.3f}{m['AURC']:>7.3f}"
              f"{m['avg_total_latency_s']:>8.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--backend", default=None)
    args = ap.parse_args()
    for p in sorted(RESULTS_DIR.glob("fusion_*_*.json")):
        if p.stem == "fusion_committed":
            continue
        _, dataset, backend = p.stem.split("_")
        if args.dataset in (None, dataset) and args.backend in (None, backend):
            run(dataset, backend)
