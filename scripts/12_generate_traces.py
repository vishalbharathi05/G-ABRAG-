"""
12_generate_traces.py — exhaustive generation traces for a local backbone.

For every question, generate the answer at EVERY depth of the budget schedule
(K = 5, 10, 15), not only up to the first confident stop. Greedy decoding makes
the answer a deterministic function of (question, top-K evidence), so with these
complete traces any stopping policy can be evaluated exactly (and "static RAG at
K" is simply the answer at that K). The released AB-RAG traces are censored at
tau = 0.6 and cannot support this.

All generations go through the disk cache (cache/gen/<backend>.jsonl), so the
live loops in scripts 10 and 40 re-use them and re-runs are free.

Run:  python scripts/12_generate_traces.py --setting ext --dataset hotpotqa --backend qwen
"""
import _common  # noqa: F401
import argparse
import time

import torch
from tqdm import tqdm

from gabrag.config import CONFIG, K_SCHEDULE, RESULTS_DIR
from gabrag.generation import CachedGenerator
from gabrag.io import set_seed, write_jsonl
from gabrag.retrieval import PoolStore
from gabrag.signals import s1_from_generation


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", default="ext", choices=list(CONFIG["settings"]))
    ap.add_argument("--dataset", default="hotpotqa")
    ap.add_argument("--backend", default="qwen")
    ap.add_argument("--limit", type=int, default=None, help="only the first N questions (dry run)")
    args = ap.parse_args()
    set_seed()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    n = CONFIG["settings"][args.setting][args.dataset]

    store = PoolStore(args.dataset, n, device=dev)
    store.build_all()
    store.release()
    rows = store.rows[:args.limit] if args.limit else store.rows
    gen = CachedGenerator(args.backend, device=dev)

    todo = sum(1 for r in rows for K in K_SCHEDULE
               if not gen.has(r["question"], store.pool(r).top(K)[1]))
    print(f"[{args.setting}/{args.dataset}/{args.backend}] questions={len(rows)} "
          f"corpus={len(store.corpus)} | LLM calls needed: {todo} "
          f"(of {len(rows) * len(K_SCHEDULE)}; rest cached) | API cost: $0 (local model)", flush=True)

    out, t0 = [], time.perf_counter()
    for r in tqdm(rows, desc=f"generate {args.dataset}/{args.backend}", mininterval=30):
        pool = store.pool(r)
        iters = []
        for t, K in enumerate(K_SCHEDULE, start=1):
            g = gen.generate(r["question"], pool.top(K)[1])
            iters.append({"t": t, "K": K, "answer": g["answer"],
                          "S1": round(s1_from_generation(g), 6),
                          "n_prompt_tokens": g["n_prompt_tokens"], "n_new_tokens": g["n_new_tokens"],
                          "n_llm_calls": g["n_llm_calls"], "gen_latency_s": g["latency_s"]})
        out.append({"qid": r["qid"], "question": r["question"], "gold_answer": r["answer"],
                    "retrieval_latency_s": pool.latency_s, "iters": iters})
    dt = time.perf_counter() - t0
    suffix = f"_limit{args.limit}" if args.limit else ""
    path = RESULTS_DIR / "traces" / f"{args.setting}_{args.dataset}_{args.backend}{suffix}.raw.jsonl"
    write_jsonl(path, out)
    if gen.misses:
        print(f"generated {gen.misses} new answers in {dt:.0f}s ({dt / gen.misses:.2f} s/call)")
    print(f"saved -> {path}")


if __name__ == "__main__":
    main()
