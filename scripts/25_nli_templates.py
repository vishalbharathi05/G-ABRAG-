"""
25_nli_templates.py — sensitivity of the NLI grounding signal to the hypothesis template.

Run on the DEV split only (first-iteration answers, K = 5), so that nothing
here touches test data. The pre-specified template (T0) is the one used by
G-ABRAG; the alternatives are reported as an analysis, not selected.

For each template we report the AUROC (vs. EM correctness) of
  max_i P(entail | e_i, h)            the g_nli definition
  1 - min_i P(contradiction | e_i, h) "no passage contradicts"
and, to probe what the signal actually measures, its Spearman correlation with
answer length and with the abstention flag.

Output: results/nli_templates.json
"""
import _common  # noqa: F401

import numpy as np
import torch
from scipy.stats import spearmanr

from gabrag.config import CONFIG, RESULTS_DIR
from gabrag.io import read_jsonl, split_questions, write_json
from gabrag.metrics import auroc
from gabrag.retrieval import PoolStore
from gabrag.signals import NLIScorer

TEMPLATES = {
    "T0 (pre-specified)": CONFIG["nli_hypothesis_template"],
    "T1 question + answer": "{q} {a}",
    "T2 Question:/Answer:": "Question: {q} Answer: {a}",
    "T3 answer-first": "{a} is the answer to the question: {q}",
    "T4 answer only": "{a}",
}


def main() -> None:
    dev_name = "cuda" if torch.cuda.is_available() else "cpu"
    nli = NLIScorer(device=dev_name)
    out = {"templates": TEMPLATES, "split": "dev", "view": "first iteration (K=5)", "traces": {}}
    for path in sorted((RESULTS_DIR / "traces").glob("ext_*.jsonl")):
        if path.name.endswith(".raw.jsonl") or "_limit" in path.name:
            continue
        _, dataset, backend = path.stem.split("_")
        recs = read_jsonl(path)
        dev_q, _ = split_questions([r["qid"] for r in recs])
        dev_q = set(dev_q)
        recs = [r for r in recs if r["qid"] in dev_q]
        store = PoolStore(dataset, CONFIG["settings"]["ext"][dataset], device=dev_name)
        rows = {r["qid"]: r for r in store.rows}
        y = np.array([r["iters"][0]["correct"] for r in recs])
        ans_len = np.array([r["iters"][0]["ans_len"] for r in recs])
        abstain = np.array([r["iters"][0]["abstain"] for r in recs])
        entry = {"n_dev": len(recs), "accuracy": float(y.mean()), "templates": {}}
        for name, tpl in TEMPLATES.items():
            ent, noc = [], []
            for r in recs:
                a = r["iters"][0]["answer"].strip()
                texts = store.pool(rows[r["qid"]]).top(CONFIG["rerank_topk"])[1]
                if not a:
                    ent.append(0.0); noc.append(0.0)
                    continue
                p = nli.probs(texts, [tpl.format(q=r["question"].strip(), a=a)] * len(texts))
                ent.append(max(x[1] for x in p))
                noc.append(1 - min(x[0] for x in p))
            ent, noc = np.array(ent), np.array(noc)
            entry["templates"][name] = {
                "auroc_max_entail": auroc(ent, y), "auroc_no_contradiction": auroc(noc, y),
                "mean_max_entail": float(ent.mean()),
                "spearman_entail_vs_answer_length": float(spearmanr(ent, ans_len).statistic),
                "mean_entail_abstain": float(ent[abstain == 1].mean()) if abstain.any() else None,
                "mean_entail_answered": float(ent[abstain == 0].mean()) if (abstain == 0).any() else None,
            }
        out["traces"][path.stem] = entry
        print(f"\n[{path.stem}] dev n={len(recs)} acc={y.mean():.3f}")
        for name, e in entry["templates"].items():
            print(f"  {name:<24} AUROC(max entail)={e['auroc_max_entail']:.3f}  "
                  f"AUROC(no contra)={e['auroc_no_contradiction']:.3f}  "
                  f"rho(len)={e['spearman_entail_vs_answer_length']:+.2f}")
    write_json(RESULTS_DIR / "nli_templates.json", out)


if __name__ == "__main__":
    main()
