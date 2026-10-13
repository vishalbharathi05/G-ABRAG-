"""
30_fit_fusion.py — Phase 3: calibrated fusion.

For each complete trace set (ext_<dataset>_<backend>):
  1. split QUESTIONS into dev (40%) / test (60%) with the fixed seed;
  2. fit every learned variant on the dev iterations only
     (L2 logistic regression, C by question-grouped inner CV);
  3. obtain dev confidences by question-grouped cross-fitting inside dev, and
     choose tau on those (never on test):
        - iso-cost:      max dev EM s.t. dev avg_iters <= original AB-RAG's
        - unconstrained: max dev EM
  4. score the held-out test iterations with the dev-fitted model and report
     AUROC / ECE(15) / Brier / AURC and the high/low-confidence EM split.

Hand-weighted variants need no fitting and are evaluated on the same test rows.

For the four traces released with the AB-RAG paper (censored at tau = 0.6) only
confidence quality can be assessed; there we report 5-fold question-grouped
out-of-fold predictions on the returned answers.

Outputs
  results/fusion_<dataset>_<backend>.json    coefficients, taus, held-out metrics
  results/fusion_preds/<dataset>_<backend>.json   per-(question, iteration) confidences
  results/fusion_models/<dataset>_<backend>__<variant>.json
  results/fusion_committed.json

Run:  python scripts/30_fit_fusion.py
"""
import _common  # noqa: F401
import argparse

import numpy as np

from gabrag.config import CONFIG, RESULTS_DIR
from gabrag.fusion import FEATURE_SETS, FusionModel, assert_no_leakage, crossfit_predict
from gabrag.io import read_jsonl, split_questions, write_json
from gabrag.metrics import auroc, aurc, brier, ece, high_low_split, reliability_bins
from gabrag.replay import choose_tau, load_traces, policy, summarize

# Hand-weighted variants: (alpha, beta, gamma, grounding feature used as the 2nd signal).
# The "rebalanced" weights were fixed a priori (DECISIONS.md, D7) before any result was seen.
HAND_VARIANTS = {
    "hand": (CONFIG["alpha"], CONFIG["beta"], CONFIG["gamma"], "S2"),          # original AB-RAG
    "hand_s2star": (CONFIG["alpha"], CONFIG["beta"], CONFIG["gamma"], "S2star"),  # drop-in swap
    "hand_s2star_rebal": (0.40, 0.35, 0.25, "S2star"),                        # grounding given real weight
}
LEARNED_VARIANTS = {**{k: (v, False) for k, v in FEATURE_SETS.items()},
                    "gabrag_iso": (FEATURE_SETS["gabrag"], True)}


def hand_conf(feats: dict, variant: str) -> np.ndarray:
    a, b, g, second = HAND_VARIANTS[variant]
    return np.clip(a * feats["S1"] + b * feats[second] + g * feats["S3"], 0.0, 1.0)


def quality(conf: np.ndarray, y: np.ndarray) -> dict:
    return {"n": int(len(y)), "AUROC": auroc(conf, y), "ECE": ece(conf, y, CONFIG["ece_bins"]),
            "Brier": brier(conf, y), "AURC": aurc(conf, y), "mean_conf": float(np.mean(conf)),
            "accuracy": float(np.mean(y))}


def fit_complete(name: str) -> dict:
    _, dataset, backend = name.split("_")
    ts = load_traces(name)
    dev_q, test_q = split_questions(ts.qids)
    assert_no_leakage(dev_q, test_q)
    dev, test = ts.subset(dev_q), ts.subset(test_q)
    dev_rows, dev_y, dev_g = dev.flat_rows()
    test_rows, test_y, _ = test.flat_rows()

    conf_dev, conf_test, models = {}, {}, {}
    for v in HAND_VARIANTS:
        conf_dev[v], conf_test[v] = hand_conf(dev.feats, v), hand_conf(test.feats, v)
    for v, (features, iso) in LEARNED_VARIANTS.items():
        m = FusionModel(features, isotonic=iso).fit(dev_rows, dev_y, dev_g)
        models[v] = m
        conf_test[v] = test.unflatten(m.predict_proba(test_rows))
        # dev confidences are cross-fitted so that tau is not chosen on in-sample fits
        conf_dev[v] = dev.unflatten(crossfit_predict(dev_rows, dev_y, dev_g, features, isotonic=iso))
        write_json(RESULTS_DIR / "fusion_models" / f"{dataset}_{backend}__{v}.json", m.to_json())

    # reference cost: original AB-RAG (tau = 0.6) on dev
    ref_dev = summarize(policy(dev, conf_dev["hand"], CONFIG["tau"]))
    taus = {}
    for v in conf_dev:
        taus[v] = {"iso_cost": choose_tau(dev, conf_dev[v], max_avg_iters=ref_dev["avg_iters"]),
                   "free": choose_tau(dev, conf_dev[v]),
                   # "best" = return the highest-confidence visited answer instead of the last one
                   "iso_cost_best": choose_tau(dev, conf_dev[v], max_avg_iters=ref_dev["avg_iters"],
                                               select="best"),
                   "free_best": choose_tau(dev, conf_dev[v], select="best")}
    taus["hand"]["original"] = {"tau": CONFIG["tau"], "EM": ref_dev["EM"], "F1": ref_dev["F1"],
                                "avg_iters": ref_dev["avg_iters"]}

    # held-out confidence quality: first iteration (one row per question) and all iterations
    held = {}
    for v in conf_test:
        c = conf_test[v]
        tau_v = taus[v]["iso_cost"]["tau"] if v != "hand" else CONFIG["tau"]
        held[v] = {"first_iter": quality(c[:, 0], test.correct[:, 0]),
                   "all_iters": quality(c.ravel(), test.correct.ravel()),
                   "high_low_first_iter": high_low_split(c[:, 0], test.correct[:, 0], tau_v),
                   "reliability_all_iters": reliability_bins(c.ravel(), test.correct.ravel(),
                                                             CONFIG["ece_bins"])}

    # secondary protocol: 5-fold question-grouped cross-fitting over ALL questions
    all_rows, all_y, all_g = ts.flat_rows()
    crossfit = {"hand": quality(hand_conf(ts.feats, "hand").ravel(), all_y)}
    for v in ("learned_orig", "gabrag"):
        oof = crossfit_predict(all_rows, all_y, all_g, LEARNED_VARIANTS[v][0])
        crossfit[v] = quality(oof, all_y)

    # S2* = 0.5*g_lex + 0.5*g_nli is an exact linear combination of two other features, so the
    # individual weights of {S2*, g_lex, g_nli} are not identified. Folding the S2* weight back
    # into its two components gives the identified ("effective") weights reported in the paper.
    gj = models["gabrag"].to_json()
    raw, sd = gj["coef_raw"], dict(zip(gj["features"], gj["scale"]))
    eff_raw = {"S1": raw["S1"], "S3": raw["S3"], "K": raw["K"], "exact": raw["exact"],
               "g_lex": raw["g_lex"] + CONFIG["s2star_w_lex"] * raw["S2star"],
               "g_nli": raw["g_nli"] + CONFIG["s2star_w_nli"] * raw["S2star"]}
    effective = {"raw": eff_raw, "standardized": {k: v * sd[k] for k, v in eff_raw.items()},
                 "note": "weight of S2* folded into g_lex and g_nli; standardized = raw * feature sd on dev"}

    out = {
        "trace": name, "dataset": dataset, "backend": backend,
        "gabrag_effective_weights": effective,
        "model": CONFIG["backends"][backend]["model"],
        "n_questions": ts.n, "n_dev": dev.n, "n_test": test.n,
        "split": {"dev_frac": CONFIG["dev_frac"], "seed": CONFIG["seed"], "unit": "question"},
        "label": "correct = (EM == 1)",
        "base_rate": {"dev_first_iter": float(dev.correct[:, 0].mean()),
                      "test_first_iter": float(test.correct[:, 0].mean())},
        "hand_variants": {k: dict(zip(("alpha", "beta", "gamma", "second_signal"), v))
                          for k, v in HAND_VARIANTS.items()},
        "models": {v: m.to_json() for v, m in models.items()},
        "tau": taus, "reference_dev_abrag": ref_dev,
        "heldout_test": held, "crossfit_all_questions": crossfit,
    }
    write_json(RESULTS_DIR / f"fusion_{dataset}_{backend}.json", out)
    write_json(RESULTS_DIR / "fusion_preds" / f"{dataset}_{backend}.json", {
        "trace": name, "dev_qids": dev_q, "test_qids": test_q,
        "conf_dev": {v: np.round(c, 6).tolist() for v, c in conf_dev.items()},
        "conf_test": {v: np.round(c, 6).tolist() for v, c in conf_test.items()},
        "note": "conf_dev of learned variants is cross-fitted within dev; conf_test uses the dev-fitted model",
    })
    print(f"\n[{name}] dev={dev.n} test={test.n}  (C chosen: "
          + ", ".join(f"{v}={m.C}" for v, m in models.items() if v in ("learned_orig", "gabrag")) + ")")
    print(f"  {'variant':<20}{'AUROC':>8}{'ECE':>8}{'Brier':>8}{'AURC':>8}   (test, first iteration K=5)")
    for v in ("hand", "hand_s2star", "hand_s2star_rebal", "learned_orig", "gabrag", "gabrag_iso"):
        q = held[v]["first_iter"]
        print(f"  {v:<20}{q['AUROC']:>8.3f}{q['ECE']:>8.3f}{q['Brier']:>8.3f}{q['AURC']:>8.3f}")
    print("  G-ABRAG standardized coefficients: "
          + ", ".join(f"{k}={w:+.2f}" for k, w in out["models"]["gabrag"]["coef_standardized"].items()))
    return out


def fit_committed() -> dict:
    """Released (censored) traces: out-of-fold confidence quality on the returned answers."""
    out = {}
    for path in sorted((RESULTS_DIR / "traces").glob("committed_*.jsonl")):
        recs = read_jsonl(path)
        rows, y, g, is_final = [], [], [], []
        for r in recs:
            for j, s in enumerate(r["iters"]):
                rows.append(s)
                y.append(s["correct"])
                g.append(r["qid"])
                is_final.append(j == len(r["iters"]) - 1)
        y, g, fin = np.array(y), np.array(g), np.array(is_final)
        entry = {"n_questions": len(recs), "n_iterations": int(len(y)),
                 "protocol": f"{CONFIG['crossfit_folds']}-fold question-grouped cross-fitting; "
                             "metrics on the returned (last logged) answer of each question",
                 "final_answers": {}, "models_fit_on_all": {}}
        confs = {"hand": np.array([s["conf_hand"] for s in rows]),
                 "hand_logged": np.array([s["logged"]["conf"] for s in rows])}
        for v in ("learned_orig", "gabrag"):
            feats = LEARNED_VARIANTS[v][0]
            confs[v] = crossfit_predict(rows, y, g, feats)
            entry["models_fit_on_all"][v] = FusionModel(feats).fit(rows, y, g).to_json()
        for v, c in confs.items():
            entry["final_answers"][v] = quality(c[fin], y[fin])
        entry["oof_final"] = {v: np.round(c[fin], 6).tolist() for v, c in confs.items()}
        entry["correct_final"] = y[fin].tolist()
        entry["qids"] = [r["qid"] for r in recs]
        out[path.stem] = entry
        print(f"[{path.stem}] final answers (n={fin.sum()}): "
              + "  ".join(f"{v}: AUROC {q['AUROC']:.3f} ECE {q['ECE']:.3f}"
                          for v, q in entry["final_answers"].items() if v != "hand_logged"))
    write_json(RESULTS_DIR / "fusion_committed.json", out)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    args = ap.parse_args()
    for p in sorted((RESULTS_DIR / "traces").glob("ext_*.jsonl")):
        if p.name.endswith(".raw.jsonl") or "_limit" in p.name:
            continue
        if args.only in (None, p.stem):
            fit_complete(p.stem)
    if args.only is None:
        fit_committed()
