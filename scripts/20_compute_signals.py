"""
20_compute_signals.py — Phase 2: add the grounding signals to every trace iteration.

For every question and every trace iteration the evidence set is rebuilt
deterministically from the cached reranked pool (same Retriever, depth=100, same
K) and S2 (original), S3, g_lex, exact, g_nli and S2* are computed. NLI outputs
and S2 values are cached on disk.

Two kinds of trace are processed:
  * committed  the four traces released with the AB-RAG paper (baseline/logs);
               here the recomputed S2/S3 are also compared with the values the
               original authors logged, which validates the evidence rebuild;
  * raw        our exhaustive local traces from 12_generate_traces.py.

Outputs
  results/traces/<name>.jsonl          traces with all signals + correctness
  results/signal_validation.json       evidence-rebuild fidelity and pool stability
  results/signal_auroc.json            single-signal AUROC table (Gate 2)

Run:  python scripts/20_compute_signals.py [--only NAME] [--verify-pools 25]
"""
import _common  # noqa: F401
import argparse

import numpy as np
import torch
from tqdm import tqdm

from gabrag.config import BASELINE_LOGS, CONFIG, RESULTS_DIR
from gabrag.io import read_json, read_jsonl, write_json, write_jsonl
from gabrag.metrics import auroc, exact_match, token_f1
from gabrag.retrieval import PoolStore
from gabrag.signals import NLIScorer, S2Scorer, compute_signals, hand_weighted_confidence

TRACES = RESULTS_DIR / "traces"
SIGNALS = ["S1", "S2", "S2star", "g_lex", "g_nli", "exact", "S3"]
COMMITTED = {  # name -> (dataset, baseline tag, label)
    "committed_hotpotqa_local": ("hotpotqa", "local", "Qwen2.5-1.5B (released trace)"),
    "committed_hotpotqa_ollama": ("hotpotqa", "ollama", "Llama-3.2-3B/Ollama (released trace)"),
    "committed_hotpotqa_claude": ("hotpotqa", "claude", "Claude Haiku (released trace)"),
    "committed_triviaqa_claude": ("triviaqa", "claude", "Claude Haiku (released trace)"),
}


def _enrich(question, gold, answer, s1, pool, K, s2, nli) -> dict:
    _, texts, scores = pool.top(K)
    sig = compute_signals(question, answer, s1, texts, scores, K, s2, nli)
    sig = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in sig.items()}
    sig["conf_hand"] = round(hand_weighted_confidence(sig["S1"], sig["S2"], sig["S3"]), 6)
    sig["correct"] = int(exact_match(answer, gold))
    sig["f1"] = round(token_f1(answer, gold), 6)
    return sig


def process_committed(name, s2, nli, dev) -> dict:
    dataset, tag, _ = COMMITTED[name]
    recs = read_jsonl(BASELINE_LOGS / f"adaptive_{dataset}_{tag}.jsonl")
    store = PoolStore(dataset, CONFIG["settings"]["paper"][dataset], device=dev)
    store.build_all()
    store.release()
    rows = {r["qid"]: r for r in store.rows}
    out, d_s2, d_s3, d_conf = [], [], [], []
    raw_var, final_lab = [], []
    for r in tqdm(recs, desc=name, mininterval=20):
        pool = store.pool(rows[r["qid"]])
        iters = []
        for s in r["trace"]:
            sig = _enrich(r["question"], r["gold_answer"], s["answer"], s["c_tok"], pool, s["K"], s2, nli)
            d_s2.append(abs(sig["S2"] - s["c_con"]))
            d_s3.append(abs(sig["S3"] - s["v_ret"]))
            d_conf.append(abs(sig["conf_hand"] - s["conf"]))
            iters.append({"t": s["t"], "K": s["K"], "answer": s["answer"], **sig,
                          "logged": {"conf": s["conf"], "c_con": s["c_con"], "v_ret": s["v_ret"]}})
        out.append({"qid": r["qid"], "question": r["question"], "gold_answer": r["gold_answer"],
                    "complete": False, "iters": iters})
        raw_var.append(float(np.var(pool.scores[:CONFIG["rerank_topk"]])))
        final_lab.append(int(exact_match(r["pred_answer"], r["gold_answer"])))
    write_jsonl(TRACES / f"{name}.jsonl", out)
    d_s2, d_s3, d_conf = map(np.array, (d_s2, d_s3, d_conf))
    val = {"n_iterations": int(len(d_s2)),
           "S2_mean_abs_diff": float(d_s2.mean()), "S2_max_abs_diff": float(d_s2.max()),
           "S3_mean_abs_diff": float(d_s3.mean()), "S3_max_abs_diff": float(d_s3.max()),
           "S3_within_0.01_pct": float(100 * (d_s3 <= 0.01).mean()),
           "S2_within_0.01_pct": float(100 * (d_s2 <= 0.01).mean()),
           "conf_mean_abs_diff": float(d_conf.mean()),
           "conf_within_0.01_pct": float(100 * (d_conf <= 0.01).mean()),
           # the original 07_signal_diagnostics.py: AUROC of raw rerank-score variance (top-5)
           # against correctness of the final answer
           "S3_raw_variance_auroc_final_answers": auroc(raw_var, final_lab)}
    diag = BASELINE_LOGS / f"signal_diag_{dataset}_{tag}.json"
    if diag.exists():
        val["paper_signal_diag_pos_var_auroc"] = read_json(diag)["S3"]["pos_var"]
    return val


def process_raw(name, s2, nli, dev) -> None:
    setting, dataset, _backend = name.split("_")
    recs = read_jsonl(TRACES / f"{name}.raw.jsonl")
    store = PoolStore(dataset, CONFIG["settings"][setting][dataset], device=dev)
    store.build_all()
    store.release()
    rows = {r["qid"]: r for r in store.rows}
    out = []
    for r in tqdm(recs, desc=name, mininterval=20):
        pool = store.pool(rows[r["qid"]])
        iters = [{**s, **_enrich(r["question"], r["gold_answer"], s["answer"], s["S1"], pool, s["K"], s2, nli)}
                 for s in r["iters"]]
        out.append({"qid": r["qid"], "question": r["question"], "gold_answer": r["gold_answer"],
                    "retrieval_latency_s": r.get("retrieval_latency_s"), "complete": True, "iters": iters})
    write_jsonl(TRACES / f"{name}.jsonl", out)


def verify_pools(n_check: int, dev: str) -> dict:
    """Re-rank a sample of questions from scratch and compare with the cached pools."""
    rep = {}
    for path in sorted((RESULTS_DIR.parent / "cache" / "pools").glob("*.jsonl")):
        dataset, n = path.stem.rsplit("_n", 1)
        store = PoolStore(dataset, int(n), device=dev)
        rng = np.random.RandomState(CONFIG["seed"])
        idx = rng.choice(len(store.rows), size=min(n_check, len(store.rows)), replace=False)
        same, max_diff, reordered = 0, 0.0, []
        for i in idx:
            r = store.rows[int(i)]
            fresh = store.retriever.rank_all(r["question"])
            cached = store.raw(r)
            top = max(CONFIG["rerank_topk"] + (CONFIG["T_max"] - 1) * CONFIG["k_step"], 15)
            ok = fresh["reranked"][:top] == cached["reranked"][:top]
            same += int(ok)
            if not ok:
                reordered.append(r["qid"])
            max_diff = max(max_diff, float(np.max(np.abs(
                np.array(fresh["rerank_scores"][:top]) - np.array(cached["rerank_scores"][:top])))))
        store.release()
        rep[path.stem] = {"checked": int(len(idx)), "identical_top15_pids": same,
                          "max_abs_score_diff": max_diff}
        if reordered:    # only on other hardware: near-ties flip with different float arithmetic
            rep[path.stem]["reordered_qids"] = reordered
        print(f"[pool stability] {path.stem}: {same}/{len(idx)} identical top-15, "
              f"max score diff {max_diff:.2e}")
        if reordered:
            print(f"  note: {len(reordered)} question(s) re-rank in a slightly different order on this "
                  f"{dev} (near-tied passages swap places with different float arithmetic). Every stage "
                  "reads the cached pools, so no result changes.")
    return rep


def auroc_table() -> dict:
    """Single-signal AUROC per trace (Gate 2)."""
    table = {}
    for path in sorted(TRACES.glob("*.jsonl")):
        if path.name.endswith(".raw.jsonl") or "_limit" in path.name:
            continue
        recs = read_jsonl(path)
        complete = recs[0]["complete"]

        def final_iter(r):
            if not complete:
                return r["iters"][-1]            # released trace: last logged step = returned answer
            for s in r["iters"]:                 # complete trace: where original AB-RAG stops
                if s["conf_hand"] >= CONFIG["tau"]:
                    return s
            return r["iters"][-1]
        views = {"final": [final_iter(r) for r in recs],
                 "first": [r["iters"][0] for r in recs],
                 "all_iters": [s for r in recs for s in r["iters"]]}
        entry = {"n_questions": len(recs), "complete": complete}
        for vname, its in views.items():
            y = [s["correct"] for s in its]
            entry[vname] = {"n": len(its), "accuracy_pct": float(100 * np.mean(y)),
                            **{sig: auroc([s[sig] for s in its], y) for sig in SIGNALS},
                            "conf_hand": auroc([s["conf_hand"] for s in its], y)}
        table[path.stem] = entry
    write_json(RESULTS_DIR / "signal_auroc.json", table)
    print("\nSingle-signal AUROC vs correctness (final-iteration answers)")
    print(f"{'trace':<32}{'n':>5}{'acc%':>7}" + "".join(f"{s:>8}" for s in SIGNALS))
    for name, e in table.items():
        f = e["final"]
        print(f"{name:<32}{f['n']:>5}{f['accuracy_pct']:>7.1f}" + "".join(f"{f[s]:>8.3f}" for s in SIGNALS))
    return table


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="process a single trace name")
    ap.add_argument("--verify-pools", type=int, default=0, help="re-rank N questions per pool file")
    ap.add_argument("--table-only", action="store_true")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if not args.table_only:
        s2, nli = S2Scorer(device=dev), NLIScorer(device=dev)
        val_path = RESULTS_DIR / "signal_validation.json"
        val = read_json(val_path) if val_path.exists() else {"evidence_rebuild": {}, "pool_stability": {}}
        for name in COMMITTED:
            if args.only in (None, name):
                val["evidence_rebuild"][name] = process_committed(name, s2, nli, dev)
                v = val["evidence_rebuild"][name]
                print(f"[rebuild check] {name}: S3 within 0.01 of logged value for "
                      f"{v['S3_within_0.01_pct']:.1f}% of iterations (mean |d|={v['S3_mean_abs_diff']:.4f}); "
                      f"S2 {v['S2_within_0.01_pct']:.1f}% (mean |d|={v['S2_mean_abs_diff']:.4f})")
        for path in sorted(TRACES.glob("*.raw.jsonl")):
            name = path.name[:-len(".raw.jsonl")]
            if "_limit" in name:
                continue
            if args.only in (None, name):
                process_raw(name, s2, nli, dev)
        val["nli"] = {"model": CONFIG["nli_model"], "pairs_computed_this_run": nli.pairs_computed,
                      "seconds_this_run": round(nli.compute_seconds, 2)}
        del s2, nli
        torch.cuda.empty_cache()
        if args.verify_pools:
            val["pool_stability"] = verify_pools(args.verify_pools, dev)
        write_json(val_path, val)
    auroc_table()


if __name__ == "__main__":
    main()
