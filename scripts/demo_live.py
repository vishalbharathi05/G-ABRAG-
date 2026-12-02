"""
demo_live.py — run G-ABRAG live on one question and print every step.

Two ways to use it:

  python scripts/demo_live.py --sample 3
        Replays test question #3 of the demo set (instant; uses the cached outputs).

  python scripts/demo_live.py "Who starred as Corliss Archer in the film Kiss and Tell?"
        Your own question, fully live: hybrid retrieval over the pooled Wikipedia corpus
        (GPU), Qwen2.5-1.5B answers with 5, 10 and 15 passages (GPU), the grounding signals
        and the calibrated G-ABRAG probability are computed, and the hand-weighted
        baseline and G-ABRAG each make their stop / retrieve-more decision.
        First run: about a minute to load the models.

Options: --dataset hotpotqa|triviaqa  --backend qwen|llama  --cpu
"""
import _common  # noqa: F401
import argparse
import os
import sys

from gabrag.config import CACHE_DIR, CONFIG, K_SCHEDULE, RESULTS_DIR
from gabrag.fusion import FusionModel
from gabrag.generation import CachedGenerator
from gabrag.io import read_json
from gabrag.metrics import exact_match
from gabrag.retrieval import Pool, PoolStore
from gabrag.signals import (NLIScorer, S2Scorer, compute_signals, g_lex, hand_weighted_confidence,
                            s1_from_generation)

os.system("")  # enables ANSI colours in the Windows console
C = {"g": "\033[92m", "b": "\033[38;5;209m", "y": "\033[93m", "v": "\033[95m", "d": "\033[2m", "B": "\033[1m", "0": "\033[0m", "r": "\033[91m"}


def col(s, c):
    return f"{C[c]}{s}{C['0']}"


def bar(v, width=24, c="g"):
    n = max(0, min(width, round(v * width)))
    return col("█" * n, c) + col("░" * (width - n), "d")


def find_span(answer, text):
    """Return the passage text with the best answer-length match marked in yellow."""
    from gabrag.metrics import normalize
    a = normalize(answer)
    if not a:
        return text
    lower = text.lower()
    for cand in (answer.strip().strip("."), a):
        i = lower.find(cand.lower())
        if i >= 0:
            return text[:i] + col(text[i:i + len(cand)], "y") + text[i + len(cand):]
    return text


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question", nargs="?", help="your own question (live run)")
    ap.add_argument("--sample", type=int, default=None, help="replay recorded test question number N")
    ap.add_argument("--dataset", default="hotpotqa", choices=["hotpotqa", "triviaqa"])
    ap.add_argument("--backend", default="qwen", choices=list(CONFIG["backends"]))
    ap.add_argument("--cpu", action="store_true", help="run everything on the CPU (slow)")
    args = ap.parse_args()
    if args.question is None and args.sample is None:
        args.sample = 0

    import torch
    dev = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    d, b = args.dataset, args.backend
    fus = read_json(RESULTS_DIR / f"fusion_{d}_{b}.json")
    model = FusionModel.from_json(fus["models"]["gabrag"])
    tau_g, tau_b = fus["tau"]["gabrag"]["iso_cost"]["tau"], CONFIG["tau"]
    tau_best = fus["tau"]["gabrag"]["free_best"]["tau"]

    print(col(f"\n G-ABRAG live demo · {CONFIG['backends'][b]['label']} · {d} corpus · device {dev}", "B"))
    store = PoolStore(d, CONFIG["settings"]["ext"][d], device=dev)
    gold = None
    if args.sample is not None:
        preds = read_json(RESULTS_DIR / "fusion_preds" / f"{d}_{b}.json")
        qid = preds["test_qids"][args.sample % len(preds["test_qids"])]
        row = next(r for r in store.rows if r["qid"] == qid)
        question, gold = row["question"], row["answer"]
        pool = store.pool(row)
        gen = CachedGenerator(b, device=dev)
        s2, nli = S2Scorer(device=dev), NLIScorer(device=dev)
        print(col(f" recorded test question #{args.sample} (id {qid}) · outputs served from the cache", "d"))
    else:
        question = args.question.strip()
        match = next((r for r in store.rows if r["question"].strip().lower() == question.lower()), None)
        if match:
            gold = match["answer"]
        print(col(f" searching {len(store.corpus):,} passages (BM25 + dense bge-large → RRF → cross-encoder) …", "d"))
        r = store.retriever.rank_all(question)
        pool = Pool(pids=r["reranked"], scores=r["rerank_scores"],
                    texts=[store.pid2text[p] for p in r["reranked"]], latency_s=r["latency_s"])
        store.release()                            # free GPU memory for the language model
        demo_cache = CACHE_DIR / "demo"
        gen = CachedGenerator(b, device=dev, cache_dir=demo_cache)
        s2 = S2Scorer(device="cpu", cache_path=demo_cache / "s2.jsonl")
        nli = NLIScorer(device="cpu", cache_path=demo_cache / "nli.jsonl")
        print(col(f" retrieval took {r['latency_s']:.2f} s · loading the language model if needed …", "d"))

    print(f"\n {col('Question:', 'B')} {question}")
    if gold:
        print(f" {col('Gold answer:', 'B')} {gold}")

    rounds = []
    for t, K in enumerate(K_SCHEDULE):
        _, texts, scores = pool.top(K)
        g = gen.generate(question, texts)
        sig = compute_signals(question, g["answer"], s1_from_generation(g), texts, scores, K, s2, nli)
        hand = hand_weighted_confidence(sig["S1"], sig["S2"], sig["S3"])
        p = model.predict_one(sig)
        rounds.append({"K": K, "answer": g["answer"], "sig": sig, "hand": hand, "p": p, "texts": texts,
                       "ok": exact_match(g["answer"], gold) if gold else None, "lat": g.get("latency_s")})
        print(col(f"\n ── Round {t + 1}: read the top {K} passages ──", "v"))
        mark = "" if gold is None else (col("  ✓ right", "g") if rounds[-1]["ok"] else col("  ✗ wrong", "r"))
        print(f"   answer         {col(g['answer'][:110], 'B')}{mark}")
        print(f"   S1 certainty   {bar(sig['S1'], c='v')} {sig['S1']:.2f}")
        print(f"   g_lex grounding{bar(sig['g_lex'], c='y')} {sig['g_lex']:.2f}   verbatim in evidence: {'yes' if sig['exact'] else 'no'}")
        print(f"   g_nli entail   {bar(sig['g_nli'], c='v')} {sig['g_nli']:.2f}   S3 spread {sig['S3']:.3f}")
        print(f"   {col('baseline score', 'b')} {bar(hand, c='b')} {hand:.2f}  → {'STOP' if hand >= tau_b else 'retrieve more'} (τ = {tau_b})")
        print(f"   {col('G-ABRAG p     ', 'g')} {bar(p, c='g')} {p:.2f}  → {'STOP' if p >= tau_g else 'retrieve more'} (τ = {tau_g})")
        gl = g_lex(g["answer"], texts)
        if gl > 0:
            best = max(texts, key=lambda tx: g_lex(g["answer"], [tx]))
            print(col("   grounding passage: ", "d") + find_span(g["answer"], best[:260]) + col(" …", "d"))

    def stop(vals, tau):
        return next((i for i, v in enumerate(vals) if v >= tau), len(vals) - 1)
    sb, sg = stop([r["hand"] for r in rounds], tau_b), stop([r["p"] for r in rounds], tau_g)
    sbest = stop([r["p"] for r in rounds], tau_best)
    pick = max(range(sbest + 1), key=lambda i: (rounds[i]["p"], -i))
    print(col("\n ══ Final answers ══", "B"))
    for name, s, i, c in (("Hand-weighted baseline", sb, sb, "b"), ("G-ABRAG (same cost)", sg, sg, "g"),
                          ("G-ABRAG + best answer", sbest, pick, "y")):
        ok = "" if gold is None else (col(" ✓ right", "g") if rounds[i]["ok"] else col(" ✗ wrong", "r"))
        conf = f"score = {rounds[i]['hand']:.2f}" if c == "b" else f"p = {rounds[i]['p']:.2f}"
        print(f"   {col(name.ljust(24), c)} {s + 1} round(s) · {col(rounds[i]['answer'][:90], 'B')}  ({conf}){ok}")
    print(col("\n The baseline score is a hand-weighted sum; G-ABRAG's p is a calibrated probability of being exactly right.\n", "d"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
