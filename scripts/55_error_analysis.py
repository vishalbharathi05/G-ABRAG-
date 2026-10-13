"""
55_error_analysis.py — Phase 5: where do G-ABRAG and AB-RAG disagree on STOP?

On the test split, a "disagreement" is a question for which the two policies
stop at different iterations. All disagreements are summarised (who ends up
correct, what kind of answer was involved), and a seeded sample of 20 is dumped
with every signal for manual inspection.

The manual labels live in results/error_annotations.json (written by hand
after reading the cases) and are merged into results/error_analysis.md.

Outputs: results/error_cases.json, results/error_analysis.md
"""
import _common  # noqa: F401
import re
from collections import Counter

import numpy as np

from gabrag.config import CONFIG, RESULTS_DIR
from gabrag.io import read_json, write_json
from gabrag.metrics import normalize
from gabrag.replay import load_traces, policy

N_SAMPLE = 20


def answer_type(ans: str) -> str:
    n = normalize(ans)
    if n.startswith("unknown") or not n:
        return "abstention"
    if n in ("yes", "no"):
        return "yes/no"
    if re.fullmatch(r"[\d\s.,:/-]+", n) or re.fullmatch(r"(\d+\s?)+(years?|million|billion|km|miles|people)?", n):
        return "numeric"
    return "long (>5 tokens)" if len(n.split()) > 5 else "short span"


def main() -> None:
    cases, summary = [], {}
    for p in sorted(RESULTS_DIR.glob("fusion_*_*.json")):
        if p.stem == "fusion_committed":
            continue
        _, dataset, backend = p.stem.split("_")
        fus = read_json(p)
        preds = read_json(RESULTS_DIR / "fusion_preds" / f"{dataset}_{backend}.json")
        test = load_traces(preds["trace"]).subset(preds["test_qids"])
        c_hand, c_fus = np.array(preds["conf_test"]["hand"]), np.array(preds["conf_test"]["gabrag"])
        tau_g = fus["tau"]["gabrag"]["iso_cost"]["tau"]
        a, g = policy(test, c_hand, CONFIG["tau"]), policy(test, c_fus, tau_g)
        dis = np.where(a["stop"] != g["stop"])[0]
        s = {"n_test": test.n, "tau_abrag": CONFIG["tau"], "tau_gabrag": tau_g,
             "n_disagree": int(len(dis)),
             "gabrag_stops_earlier": int((g["stop"][dis] < a["stop"][dis]).sum()),
             "gabrag_retrieves_more": int((g["stop"][dis] > a["stop"][dis]).sum()),
             "outcome": dict(Counter(
                 {(1, 0): "only G-ABRAG correct", (0, 1): "only AB-RAG correct",
                  (1, 1): "both correct", (0, 0): "both wrong"}[(int(g["correct"][i]), int(a["correct"][i]))]
                 for i in dis)),
             "first_answer_type": dict(Counter(answer_type(test.answers[i][0]) for i in dis))}
        summary[f"{dataset}_{backend}"] = s
        for i in dis:
            i = int(i)
            cases.append({
                "id": f"{dataset}_{backend}:{test.qids[i]}", "dataset": dataset, "backend": backend,
                "question": test.questions[i], "gold": test.gold[i],
                "direction": "G-ABRAG stops earlier" if g["stop"][i] < a["stop"][i] else "G-ABRAG retrieves more",
                "abrag": {"stop_K": int(5 * (a["stop"][i] + 1)), "answer": test.answers[i][int(a["stop"][i])],
                          "correct": int(a["correct"][i])},
                "gabrag": {"stop_K": int(5 * (g["stop"][i] + 1)), "answer": test.answers[i][int(g["stop"][i])],
                           "correct": int(g["correct"][i])},
                "first_answer_type": answer_type(test.answers[i][0]),
                "iterations": [{"K": int(test.feats["K"][i, t]), "answer": test.answers[i][t],
                                "correct": int(test.correct[i, t]),
                                "conf_abrag": round(float(c_hand[i, t]), 3),
                                "p_gabrag": round(float(c_fus[i, t]), 3),
                                **{k: round(float(test.feats[k][i, t]), 3)
                                   for k in ("S1", "S2", "S3", "g_lex", "g_nli", "exact", "nli_contra")}}
                               for t in range(test.T)],
            })
    ann_path = RESULTS_DIR / "error_annotations.json"
    ann = read_json(ann_path) if ann_path.exists() else {}
    by_id = {c["id"]: c for c in cases}
    if ann and all(i in by_id for i in ann):
        # The inspected sample is frozen: it was drawn (seed 42, balanced over the two
        # directions) from the Qwen runs, which were the ones finished when the cases were read.
        sample = [by_id[i] for i in ann]
    else:
        rng = np.random.RandomState(CONFIG["seed"])
        pool = [c for c in cases if c["backend"] == "qwen"]
        by_dir = {d: [c for c in pool if c["direction"] == d]
                  for d in ("G-ABRAG stops earlier", "G-ABRAG retrieves more")}
        sample = []
        for d, lst in by_dir.items():
            idx = rng.permutation(len(lst))[:N_SAMPLE // 2]
            sample += [lst[int(j)] for j in idx]
        rest = [c for c in pool if c not in sample]
        for j in rng.permutation(len(rest))[:max(0, N_SAMPLE - len(sample))]:
            sample.append(rest[int(j)])
    write_json(RESULTS_DIR / "error_cases.json", {"summary": summary, "n_total_disagreements": len(cases),
                                                  "sample": sample})

    cat_counts = Counter(ann[c["id"]]["category"] for c in sample if c["id"] in ann)
    write_json(RESULTS_DIR / "error_categories.json",
               {"n_inspected": len(sample), "categories": dict(cat_counts.most_common()),
                "by_letter": {k.split(".")[0]: v for k, v in cat_counts.items()}})
    lines = ["# Error analysis: where G-ABRAG and AB-RAG disagree on STOP", "",
             "Test split. AB-RAG uses the hand-weighted confidence with tau = 0.6; G-ABRAG uses the "
             "calibrated fusion with its dev-chosen iso-cost tau. A disagreement is a question on which "
             "the two policies stop at different depths.", "", "## All disagreements", "",
             "| trace | test n | disagree | G stops earlier | G retrieves more | only G correct | only AB-RAG correct | both correct | both wrong |",
             "|---|---|---|---|---|---|---|---|---|"]
    for k, s in summary.items():
        o = s["outcome"]
        lines.append(f"| {k} | {s['n_test']} | {s['n_disagree']} | {s['gabrag_stops_earlier']} | "
                     f"{s['gabrag_retrieves_more']} | {o.get('only G-ABRAG correct', 0)} | "
                     f"{o.get('only AB-RAG correct', 0)} | {o.get('both correct', 0)} | {o.get('both wrong', 0)} |")
    lines += ["", "First-iteration answer type among disagreements:", ""]
    for k, s in summary.items():
        lines.append(f"- **{k}**: " + ", ".join(f"{t} {n}" for t, n in sorted(s["first_answer_type"].items(),
                                                                              key=lambda x: -x[1])))
    if ann:
        cats = Counter(ann[c["id"]]["category"] for c in sample if c["id"] in ann)
        lines += ["", f"## {len(sample)} hand-inspected cases (seeded sample, balanced over the two directions)", "",
                  "Category counts:", ""]
        lines += [f"- {n} x {cat}" for cat, n in cats.most_common()]
    lines += ["", "## Cases", ""]
    for j, c in enumerate(sample, 1):
        a = ann.get(c["id"], {})
        lines += [f"### Case {j} — {c['dataset']}/{c['backend']} — {c['direction']}",
                  f"*Category:* **{a.get('category', '(not annotated)')}**" + (f" — {a['note']}" if a.get("note") else ""),
                  "", f"- Q: {c['question']}", f"- Gold: `{c['gold']}`",
                  f"- AB-RAG stops at K={c['abrag']['stop_K']}: `{c['abrag']['answer'][:80]}` "
                  f"({'correct' if c['abrag']['correct'] else 'wrong'})",
                  f"- G-ABRAG stops at K={c['gabrag']['stop_K']}: `{c['gabrag']['answer'][:80]}` "
                  f"({'correct' if c['gabrag']['correct'] else 'wrong'})", "",
                  "| K | answer | EM | AB-RAG conf | G-ABRAG p | S1 | g_lex | g_nli | exact |", "|---|---|---|---|---|---|---|---|---|"]
        for it in c["iterations"]:
            ans = it["answer"][:50].replace("|", "/").replace("\n", " ")
            lines.append(f"| {it['K']} | {ans} | {it['correct']} | {it['conf_abrag']} | "
                         f"{it['p_gabrag']} | {it['S1']} | {it['g_lex']} | {it['g_nli']} | {int(it['exact'])} |")
        lines.append("")
    (RESULTS_DIR / "error_analysis.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"{len(cases)} disagreements in total; sampled {len(sample)}; annotated {sum(c['id'] in ann for c in sample)}")
    for k, s in summary.items():
        print(f"  {k}: {s['n_disagree']} disagreements, outcome {s['outcome']}")


if __name__ == "__main__":
    main()
