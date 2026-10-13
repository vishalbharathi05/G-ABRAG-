"""
60_stats.py — Phase 5: statistics.

Paired bootstrap over TEST questions (10,000 resamples, percentile 95% CI,
two-sided p-value) for differences in EM, F1, average iterations and for
differences in confidence quality (AUROC / ECE / AURC), plus an exact McNemar
test on per-question correctness. Also bootstrap CIs for each method's own
EM / F1 / AUROC.

Outputs: results/stats.json
"""
import _common  # noqa: F401

import numpy as np
from scipy.stats import binomtest

from gabrag.config import CONFIG, RESULTS_DIR
from gabrag.io import read_json, write_json
from gabrag.metrics import auroc, aurc, ece
from gabrag.replay import load_traces, policy, static

B = CONFIG["bootstrap_resamples"]


def _boot_idx(n: int, seed: int) -> np.ndarray:
    return np.random.RandomState(seed).randint(0, n, size=(B, n))


def _ci_p(obs: float, boot: np.ndarray) -> dict:
    boot = boot[~np.isnan(boot)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p = 2 * min(float(np.mean(boot <= 0)), float(np.mean(boot >= 0)))
    return {"diff": float(obs), "ci95": [float(lo), float(hi)], "p_boot": float(min(1.0, p)),
            "significant_0.05": bool(lo > 0 or hi < 0)}


def paired_mean_diff(a: np.ndarray, b: np.ndarray, idx: np.ndarray, scale: float = 1.0) -> dict:
    d = (a - b).astype(np.float64) * scale
    return _ci_p(d.mean(), d[idx].mean(axis=1))


def paired_metric_diff(fn, sa, sb, y, idx) -> dict:
    """Difference fn(sa, y) - fn(sb, y) for two confidence scores on the same answers."""
    boot = np.array([fn(sa[i], y[i]) - fn(sb[i], y[i]) for i in idx])
    return _ci_p(fn(sa, y) - fn(sb, y), boot)


def mcnemar(a: np.ndarray, b: np.ndarray) -> dict:
    """Exact McNemar test on paired correctness (a vs b)."""
    n01 = int(((a == 1) & (b == 0)).sum())      # a right, b wrong
    n10 = int(((a == 0) & (b == 1)).sum())
    p = 1.0 if n01 + n10 == 0 else float(binomtest(n01, n01 + n10, 0.5).pvalue)
    return {"a_only_correct": n01, "b_only_correct": n10, "p_exact": p, "significant_0.05": p < 0.05}


def mean_ci(x: np.ndarray, idx: np.ndarray, scale: float = 1.0) -> dict:
    lo, hi = np.percentile(x[idx].mean(axis=1) * scale, [2.5, 97.5])
    return {"value": float(x.mean() * scale), "ci95": [float(lo), float(hi)]}


def metric_ci(fn, s, y, idx) -> dict:
    boot = np.array([fn(s[i], y[i]) for i in idx])
    lo, hi = np.percentile(boot[~np.isnan(boot)], [2.5, 97.5])
    return {"value": float(fn(s, y)), "ci95": [float(lo), float(hi)]}


def run(dataset: str, backend: str) -> dict:
    fus = read_json(RESULTS_DIR / f"fusion_{dataset}_{backend}.json")
    preds = read_json(RESULTS_DIR / "fusion_preds" / f"{dataset}_{backend}.json")
    test = load_traces(preds["trace"]).subset(preds["test_qids"])
    conf = {v: np.array(c) for v, c in preds["conf_test"].items()}
    taus = fus["tau"]
    idx = _boot_idx(test.n, CONFIG["seed"])

    outs = {
        "static_k5": static(test, 0, conf["hand"]), "static_k10": static(test, 1, conf["hand"]),
        "static_k15": static(test, 2, conf["hand"]),
        "abrag": policy(test, conf["hand"], CONFIG["tau"]),
        "abrag_tuned": policy(test, conf["hand"], taus["hand"]["free"]["tau"]),
        "learned_orig": policy(test, conf["learned_orig"], taus["learned_orig"]["iso_cost"]["tau"]),
        "hand_s2star_rebal": policy(test, conf["hand_s2star_rebal"],
                                    taus["hand_s2star_rebal"]["iso_cost"]["tau"]),
        "gabrag": policy(test, conf["gabrag"], taus["gabrag"]["iso_cost"]["tau"]),
        "gabrag_free": policy(test, conf["gabrag"], taus["gabrag"]["free"]["tau"]),
        "abrag_best": policy(test, conf["hand"], CONFIG["tau"], "best"),
        "abrag_tuned_best": policy(test, conf["hand"], taus["hand"]["free_best"]["tau"], "best"),
        "gabrag_best": policy(test, conf["gabrag"], taus["gabrag"]["iso_cost_best"]["tau"], "best"),
        "gabrag_free_best": policy(test, conf["gabrag"], taus["gabrag"]["free_best"]["tau"], "best"),
    }
    methods = {m: {"EM": mean_ci(o["correct"], idx, 100), "F1": mean_ci(o["f1"], idx, 100),
                   "avg_iters": mean_ci(o["iters"].astype(float), idx),
                   "AUROC": metric_ci(auroc, o["conf"], o["correct"], idx)} for m, o in outs.items()}

    pairs = [("gabrag", "abrag"), ("gabrag_free", "abrag_tuned"), ("gabrag", "static_k5"),
             ("gabrag", "static_k10"), ("gabrag_free", "static_k10"), ("gabrag_free", "static_k15"),
             ("abrag", "static_k10"), ("abrag", "static_k5"), ("learned_orig", "abrag"),
             ("hand_s2star_rebal", "abrag"), ("gabrag", "learned_orig"), ("gabrag_free", "gabrag"),
             ("gabrag_best", "abrag"), ("gabrag_best", "gabrag"), ("gabrag_free_best", "abrag"),
             ("gabrag_free_best", "abrag_tuned"), ("gabrag_free_best", "abrag_tuned_best"),
             ("gabrag_free_best", "static_k5"), ("gabrag_free_best", "static_k10"),
             ("gabrag_free_best", "gabrag_free"), ("abrag_best", "abrag"), ("gabrag_best", "abrag_best")]
    comparisons = {}
    for a, b in pairs:
        oa, ob = outs[a], outs[b]
        comparisons[f"{a}_vs_{b}"] = {
            "EM": paired_mean_diff(oa["correct"], ob["correct"], idx, 100),
            "F1": paired_mean_diff(oa["f1"], ob["f1"], idx, 100),
            "avg_iters": paired_mean_diff(oa["iters"], ob["iters"], idx),
            "mcnemar": mcnemar(oa["correct"], ob["correct"]),
        }

    # confidence quality on IDENTICAL answers (first iteration, K=5): pure confidence comparison
    y0 = test.correct[:, 0]
    c0 = {v: c[:, 0] for v, c in conf.items()}
    sig0 = {k: test.feats[k][:, 0] for k in ("S1", "S2", "S2star", "g_lex", "g_nli", "exact", "S3")}
    ece15 = lambda s, y: ece(s, y, CONFIG["ece_bins"])
    conf_cmp = {}
    for a, b in [("gabrag", "hand"), ("learned_orig", "hand"), ("gabrag", "learned_orig"),
                 ("hand_s2star_rebal", "hand"), ("gabrag_iso", "gabrag"), ("gabrag", "gabrag_no_nli"),
                 ("gabrag", "gabrag_no_lex"), ("gabrag", "gabrag_no_S1"), ("gabrag", "gabrag_no_S3")]:
        conf_cmp[f"{a}_vs_{b}"] = {"AUROC": paired_metric_diff(auroc, c0[a], c0[b], y0, idx),
                                   "ECE": paired_metric_diff(ece15, c0[a], c0[b], y0, idx),
                                   "AURC": paired_metric_diff(aurc, c0[a], c0[b], y0, idx)}
    sig_cmp = {"S2star_vs_S2": {"AUROC": paired_metric_diff(auroc, sig0["S2star"], sig0["S2"], y0, idx)},
               "g_lex_vs_S2": {"AUROC": paired_metric_diff(auroc, sig0["g_lex"], sig0["S2"], y0, idx)},
               "g_nli_vs_S2": {"AUROC": paired_metric_diff(auroc, sig0["g_nli"], sig0["S2"], y0, idx)},
               "S2star_vs_S1": {"AUROC": paired_metric_diff(auroc, sig0["S2star"], sig0["S1"], y0, idx)}}
    sig_ci = {k: metric_ci(auroc, v, y0, idx) for k, v in sig0.items()}
    conf_ci = {v: {"AUROC": metric_ci(auroc, c0[v], y0, idx), "ECE": metric_ci(ece15, c0[v], y0, idx),
                   "AURC": metric_ci(aurc, c0[v], y0, idx)}
               for v in ("hand", "learned_orig", "gabrag", "gabrag_iso", "hand_s2star_rebal")}

    g, a = comparisons["gabrag_vs_abrag"], conf_cmp["gabrag_vs_hand"]
    print(f"[{dataset}/{backend}] n={test.n}  G-ABRAG vs AB-RAG: "
          f"dEM {g['EM']['diff']:+.2f} [{g['EM']['ci95'][0]:+.2f}, {g['EM']['ci95'][1]:+.2f}] "
          f"p={g['EM']['p_boot']:.3f} (McNemar p={g['mcnemar']['p_exact']:.3f}); "
          f"d iters {g['avg_iters']['diff']:+.3f}; "
          f"dAUROC@K5 {a['AUROC']['diff']:+.3f} [{a['AUROC']['ci95'][0]:+.3f}, {a['AUROC']['ci95'][1]:+.3f}] "
          f"p={a['AUROC']['p_boot']:.4f}")
    return {"n_test": test.n, "resamples": B, "seed": CONFIG["seed"], "methods": methods,
            "comparisons": comparisons, "confidence_first_iter": conf_cmp,
            "confidence_first_iter_ci": conf_ci, "signals_first_iter": sig_cmp,
            "signals_first_iter_ci": sig_ci}


def run_committed() -> dict:
    """Released traces: OOF fused confidence vs the logged hand-weighted confidence."""
    fc = read_json(RESULTS_DIR / "fusion_committed.json")
    from gabrag.io import read_jsonl
    out = {}
    for name, e in fc.items():
        y = np.array(e["correct_final"])
        idx = _boot_idx(len(y), CONFIG["seed"])
        c = {v: np.array(x) for v, x in e["oof_final"].items()}
        recs = read_jsonl(RESULTS_DIR / "traces" / f"{name}.jsonl")
        last = [r["iters"][-1] for r in recs]
        sig = {k: np.array([s[k] for s in last], dtype=float) for k in ("S1", "S2", "S2star", "g_lex", "g_nli")}
        ece15 = lambda s, yy: ece(s, yy, CONFIG["ece_bins"])
        out[name] = {
            "n": int(len(y)),
            "gabrag_vs_hand": {"AUROC": paired_metric_diff(auroc, c["gabrag"], c["hand"], y, idx),
                               "ECE": paired_metric_diff(ece15, c["gabrag"], c["hand"], y, idx),
                               "AURC": paired_metric_diff(aurc, c["gabrag"], c["hand"], y, idx)},
            "learned_orig_vs_hand": {"AUROC": paired_metric_diff(auroc, c["learned_orig"], c["hand"], y, idx)},
            "gabrag_vs_learned_orig": {"AUROC": paired_metric_diff(auroc, c["gabrag"], c["learned_orig"], y, idx)},
            "S2star_vs_S2": {"AUROC": paired_metric_diff(auroc, sig["S2star"], sig["S2"], y, idx)},
            "signal_auroc_ci": {k: metric_ci(auroc, v, y, idx) for k, v in sig.items()},
            "conf_auroc_ci": {v: metric_ci(auroc, c[v], y, idx) for v in ("hand", "learned_orig", "gabrag")},
        }
        d = out[name]["gabrag_vs_hand"]["AUROC"]
        s = out[name]["S2star_vs_S2"]["AUROC"]
        print(f"[{name}] dAUROC fused-vs-hand {d['diff']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}] "
              f"p={d['p_boot']:.4f}; S2* vs S2 {s['diff']:+.3f} [{s['ci95'][0]:+.3f}, {s['ci95'][1]:+.3f}]")
    return out


if __name__ == "__main__":
    stats = {"protocol": f"paired bootstrap over questions, {B} resamples, percentile 95% CI, "
                         "two-sided p = 2*min(P(d*<=0), P(d*>=0)); exact McNemar on correctness"}
    for p in sorted(RESULTS_DIR.glob("fusion_*_*.json")):
        if p.stem == "fusion_committed":
            continue
        _, dataset, backend = p.stem.split("_")
        stats[f"{dataset}_{backend}"] = run(dataset, backend)
    stats["committed"] = run_committed()
    write_json(RESULTS_DIR / "stats.json", stats)
    print(f"wrote {RESULTS_DIR / 'stats.json'}")
