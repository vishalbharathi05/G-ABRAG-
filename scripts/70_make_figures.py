"""
70_make_figures.py — Phase 6: all paper figures, generated from results/*.json only.

  fig1_pipeline         G-ABRAG pipeline (where S2* and the fusion slot in)
  fig2_signal_auroc     single-signal AUROC (S2 vs S2* highlighted)
  fig3_reliability      reliability diagram: hand-weighted vs calibrated fusion
  fig4_risk_coverage    risk-coverage curves
  fig5_pareto           EM vs average retrieval iterations (tau sweep)
  fig6_iterations       distribution of iterations used per question

Each figure is written as 300-dpi PDF and PNG to paper/figures/ with the
Okabe-Ito colour-blind-safe palette and one font configuration.
"""
import _common  # noqa: F401

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from gabrag.config import CONFIG, PAPER_DIR, RESULTS_DIR
from gabrag.io import read_json
from gabrag.metrics import risk_coverage
from gabrag.replay import load_traces

FIG = PAPER_DIR / "figures"
# Okabe-Ito palette
C = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
     "yellow": "#F0E442", "blue": "#0072B2", "red": "#D55E00", "purple": "#CC79A7", "grey": "#999999"}
COL_BASE, COL_OURS, COL_MID = C["red"], C["blue"], C["green"]
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6, "lines.linewidth": 1.3,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300, "figure.dpi": 150,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})
DS = {"hotpotqa": "HotpotQA", "triviaqa": "TriviaQA"}
COL_W, TEXT_W = 3.45, 7.1      # IEEE column / text width in inches


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=300)
    plt.close(fig)
    print(f"  wrote {name}.pdf / .png")


def combos():
    out = []
    for p in sorted(RESULTS_DIR.glob("main_*_*.json")):
        _, d, b = p.stem.split("_")
        out.append((d, b))
    order = {b: i for i, b in enumerate(CONFIG["backends"])}
    return sorted(out, key=lambda x: (order.get(x[1], 9), x[0]))


SHORT = {"qwen": "Qwen-1.5B", "llama": "Llama-3B"}


def title(d, b):
    return f"{SHORT.get(b, b)} / {DS[d]}"


def grid(n, height_per_row, sharey=False):
    """Single-column figure with a 2-column grid of panels (one panel per backbone/dataset)."""
    ncol = 2 if n > 1 else 1
    nrow = (n + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(COL_W, height_per_row * nrow), sharey=sharey, squeeze=False)
    flat = list(axes.ravel())
    for ax in flat[n:]:
        ax.axis("off")
    return fig, flat[:n], axes


# ---------------------------------------------------------------- fig 1
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(TEXT_W, 1.95))
    ax.set_xlim(0, 100); ax.set_ylim(0, 30); ax.axis("off")

    def box(x, y, w, h, text, fc="#FFFFFF", ec=C["black"], lw=0.8, fs=7, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8",
                                    fc=fc, ec=ec, lw=lw))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
                fontweight="bold" if bold else "normal", linespacing=1.15)

    def arrow(x0, y0, x1, y1, col=C["black"], style="-|>", ls="-", rad=0.0):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=7,
                                     lw=0.8, color=col, linestyle=ls,
                                     connectionstyle=f"arc3,rad={rad}"))

    grey, new = "#F2F2F2", "#DCEBF7"
    box(1, 17, 10, 7, "Question $q$", fc=grey)
    box(14, 17, 17, 7, "Hybrid retrieval\nBM25 $\\cup$ dense $\\rightarrow$ RRF\n$\\rightarrow$ cross-encoder", fc=grey, fs=6.3)
    box(34, 17, 12, 7, "Evidence\ntop-$K$", fc=grey)
    box(49, 17, 11, 7, "LLM\nanswer $a$", fc=grey)
    arrow(11.3, 20.5, 13.7, 20.5); arrow(31.3, 20.5, 33.7, 20.5)
    arrow(46.3, 20.5, 48.7, 20.5)
    # signals
    box(64, 24.3, 15, 4.2, "$S_1$ model certainty", fc=grey, fs=6.5)
    box(64, 18.6, 15, 4.6, "$S_2^{*}$ grounding\n$g_{\\mathrm{lex}}$, $g_{\\mathrm{nli}}$, exact",
        fc=new, ec=COL_OURS, lw=1.2, fs=6.3)
    box(64, 13.5, 15, 4.0, "$S_3$ rerank variance", fc=grey, fs=6.5)
    for y in (26.4, 20.9, 15.5):
        arrow(60.3, 20.5, 63.7, y)
        arrow(79.3, y, 82.7, 20.9)
    box(83, 17.4, 15.5, 7, "Calibrated fusion\n$\\hat p(\\mathrm{correct})$\n(logistic, 7 features)",
        fc=new, ec=COL_OURS, lw=1.2, fs=6.3)
    # decision
    box(83, 5.5, 15.5, 6.5, "$\\hat p \\geq \\tau$  or  $t = T_{\\max}$?", fc="#FFFFFF", fs=6.8)
    arrow(90.75, 17.1, 90.75, 12.3)
    box(64, 5.5, 15, 6.5, "STOP\nreturn $a$, $\\hat p$", fc="#E8F3EC", ec=COL_MID, fs=6.8)
    arrow(82.7, 8.75, 79.3, 8.75)
    ax.text(81, 9.8, "yes", fontsize=6, ha="center")
    box(34, 5.5, 12, 6.5, "$K \\leftarrow K + 5$\n$t \\leftarrow t + 1$", fc="#FFFFFF", fs=6.8)
    ax.add_patch(FancyArrowPatch((90.75, 5.2), (40, 5.2), arrowstyle="-|>", mutation_scale=7, lw=0.8,
                                 color=C["black"], connectionstyle="bar,fraction=-0.035"))
    ax.text(58, 1.4, "no: retrieve more", fontsize=6, ha="center")
    arrow(40, 12.3, 40, 16.7)
    # evidence feeds grounding + S3
    arrow(40, 24.3, 40, 28.3, style="-"); ax.plot([40, 62], [28.3, 28.3], color=C["grey"], lw=0.7, ls="--")
    ax.text(51, 29.0, "evidence and reranker scores also feed $S_2^{*}$ and $S_3$", fontsize=5.8,
            ha="center", color="#555555")
    ax.text(1, 1.2, "Blue: G-ABRAG confidence components.  Grey: retrieval and generation backbone.",
            fontsize=6, color="#333333")
    save(fig, "fig1_pipeline")


# ---------------------------------------------------------------- fig 2
def fig_signal_auroc():
    tab = read_json(RESULTS_DIR / "signal_auroc.json")
    groups = []
    for d, b in combos():
        groups.append((f"ext_{d}_{b}", f"{SHORT.get(b, b)}\n{DS[d]} (ours)"))
    for name, lab in [("committed_hotpotqa_claude", "Claude Haiku\nHotpotQA (released)"),
                      ("committed_triviaqa_claude", "Claude Haiku\nTriviaQA (released)"),
                      ("committed_hotpotqa_ollama", "Llama-3B/Ollama\nHotpotQA (released)")]:
        if name in tab:
            groups.append((name, lab))
    sigs = [("S1", "$S_1$ certainty", C["grey"], None), ("S2", "$S_2$ cosine (original)", COL_BASE, "//"),
            ("S2star", "$S_2^{*}$ grounding (ours)", COL_OURS, None), ("g_lex", "$g_{\\mathrm{lex}}$", C["sky"], None),
            ("g_nli", "$g_{\\mathrm{nli}}$", C["orange"], None), ("S3", "$S_3$ variance", C["purple"], None)]
    fig, ax = plt.subplots(figsize=(TEXT_W, 1.75))
    w = 0.13
    x = np.arange(len(groups))
    for j, (key, lab, col, hatch) in enumerate(sigs):
        vals = [tab[g]["final"][key] for g, _ in groups]
        ax.bar(x + (j - 2.5) * w, vals, w, label=lab, color=col, edgecolor="black", linewidth=0.4, hatch=hatch)
    ax.axhline(0.5, color="black", lw=0.6, ls="--")
    ax.text(-0.48, 0.505, "chance", fontsize=6, va="bottom", ha="left")
    ax.set_xticks(x); ax.set_xticklabels([g[1] for g in groups], fontsize=6)
    ax.set_ylabel("AUROC vs. correctness"); ax.set_ylim(0.1, 1.0)
    ax.legend(ncol=6, loc="upper center", bbox_to_anchor=(0.5, 1.2), frameon=False, columnspacing=1.0,
              handlelength=1.3)
    save(fig, "fig2_signal_auroc")


# ---------------------------------------------------------------- fig 3
def fig_reliability():
    cs = combos()
    fig, flat, axes = grid(len(cs), 1.22, sharey=True)
    for ax, (d, b) in zip(flat, cs):
        f = read_json(RESULTS_DIR / f"fusion_{d}_{b}.json")["heldout_test"]
        ax.plot([0, 1], [0, 1], color="black", lw=0.6, ls="--")
        for v, lab, col, mk in [("hand", "AB-RAG (hand-weighted)", COL_BASE, "s"),
                                ("gabrag", "G-ABRAG (calibrated)", COL_OURS, "o")]:
            bins = [x for x in f[v]["reliability_all_iters"] if x["n"] >= 5]
            ax.plot([x["conf"] for x in bins], [x["acc"] for x in bins], marker=mk, ms=2.5, color=col,
                    label=f"{lab}")
            ax.text(0.04, 0.93 if v == "hand" else 0.80, f"ECE {f[v]['all_iters']['ECE']:.3f}",
                    color=col, fontsize=6, ha="left", va="top", transform=ax.transAxes)
        ax.set_title(title(d, b), pad=2); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
    for ax in axes[-1]:
        ax.set_xlabel("confidence")
    for row in axes:
        row[0].set_ylabel("accuracy (EM)")
    h, l = flat[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    fig.tight_layout(w_pad=0.5, h_pad=0.6, rect=(0, 0, 1, 1 - 0.20 / fig.get_figheight()))
    save(fig, "fig3_reliability")


# ---------------------------------------------------------------- fig 4
def fig_risk_coverage():
    cs = combos()
    fig, flat, axes = grid(len(cs), 1.2)
    for ax, (d, b) in zip(flat, cs):
        preds = read_json(RESULTS_DIR / "fusion_preds" / f"{d}_{b}.json")
        test = load_traces(preds["trace"]).subset(preds["test_qids"])
        y = test.correct[:, 0]
        for v, lab, col, ls in [("hand", "AB-RAG", COL_BASE, "-"),
                                ("learned_orig", "learned weights, original signals", COL_MID, "--"),
                                ("gabrag", "G-ABRAG", COL_OURS, "-")]:
            cov, risk = risk_coverage(np.array(preds["conf_test"][v])[:, 0], y)
            m = cov >= 0.1                      # the first few answers are too few to be meaningful
            ax.plot(cov[m], 100 * risk[m], color=col, ls=ls, label=lab)
        ax.axhline(100 * (1 - y.mean()), color=C["grey"], lw=0.6, ls=":")
        ax.set_title(title(d, b), pad=2); ax.set_xlim(0.1, 1)
    for ax in axes[-1]:
        ax.set_xlabel("coverage")
    for row in axes:
        row[0].set_ylabel("risk (% wrong)")
    h, l = flat[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.0), frameon=False,
               columnspacing=1.0, handlelength=1.6)
    fig.tight_layout(w_pad=0.5, h_pad=0.6, rect=(0, 0, 1, 1 - 0.34 / fig.get_figheight()))
    save(fig, "fig4_risk_coverage")


# ---------------------------------------------------------------- fig 5
def _frontier(points):
    """Upper-left envelope: best EM achievable at each cost level."""
    pts = sorted({(round(p["avg_iters"], 6), p["EM"]) for p in points})
    out, best = [], -1.0
    for c, e in pts:
        if e > best:
            out.append((c, e)); best = e
    return out


def fig_pareto():
    sw = read_json(RESULTS_DIR / "sweep.json")
    cs = combos()
    fig, axes = plt.subplots(1, len(cs), figsize=(TEXT_W, 1.6), squeeze=False)
    for ax, (d, b) in zip(axes[0], cs):
        s = sw[f"{d}_{b}"]
        main = read_json(RESULTS_DIR / f"main_{d}_{b}.json")["methods"]
        for v, lab, col in [("hand", "AB-RAG ($\\tau$ sweep)", COL_BASE), ("gabrag", "G-ABRAG ($\\tau$ sweep)", COL_OURS)]:
            pts = sorted({(round(p["avg_iters"], 6), p["EM"]) for p in s["test"][v]})
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, lw=1.0, alpha=0.9, label=lab)
        st = s["static_test"]
        ax.scatter([v["avg_iters"] for v in st.values()], [v["EM"] for v in st.values()], marker="D", s=14,
                   color=C["black"], zorder=4, label="static $K{=}5/10/15$")
        ax.scatter([main["abrag"]["avg_iters"]], [main["abrag"]["EM"]], marker="s", s=26, facecolor="white",
                   edgecolor=COL_BASE, linewidth=1.2, zorder=5, label="AB-RAG, $\\tau{=}0.6$")
        ax.scatter([main["gabrag"]["avg_iters"]], [main["gabrag"]["EM"]], marker="o", s=26, facecolor="white",
                   edgecolor=COL_OURS, linewidth=1.2, zorder=5, label="G-ABRAG, dev-chosen $\\tau$")
        ax.set_title(title(d, b), pad=2); ax.set_xlabel("avg. retrieval iterations"); ax.set_xlim(0.95, 3.05)
        ax.set_xticks([1, 1.5, 2, 2.5, 3])
    axes[0][0].set_ylabel("Exact Match (%)")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.09), frameon=False,
               columnspacing=0.9, handletextpad=0.3)
    fig.tight_layout(w_pad=0.6)
    save(fig, "fig5_pareto")


# ---------------------------------------------------------------- fig 6
def fig_iterations():
    cs = combos()
    fig, flat, axes = grid(len(cs), 1.02, sharey=True)
    for ax, (d, b) in zip(flat, cs):
        m = read_json(RESULTS_DIR / f"main_{d}_{b}.json")["methods"]
        x = np.arange(1, CONFIG["T_max"] + 1)
        for j, (k, lab, col) in enumerate([("abrag", "AB-RAG", COL_BASE), ("gabrag", "G-ABRAG (iso-cost)", COL_OURS),
                                           ("gabrag_free", "G-ABRAG (free $\\tau$)", C["sky"])]):
            h = np.array(m[k]["iters_hist"]) / m[k]["n"] * 100
            ax.bar(x + (j - 1) * 0.27, h, 0.27, color=col, edgecolor="black", linewidth=0.4, label=lab)
        ax.set_xticks(x)
        ax.set_title(title(d, b), pad=2)
    for ax in axes[-1]:
        ax.set_xlabel("iterations used ($K = 5, 10, 15$)")
    for row in axes:
        row[0].set_ylabel("% of questions")
    h, l = flat[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.0), frameon=False,
               columnspacing=0.8, handlelength=1.2, handletextpad=0.4)
    fig.tight_layout(w_pad=0.5, h_pad=0.6, rect=(0, 0, 1, 1 - 0.20 / fig.get_figheight()))
    save(fig, "fig6_iterations")


if __name__ == "__main__":
    print("figures ->", FIG)
    fig_pipeline()
    fig_signal_auroc()
    fig_reliability()
    fig_risk_coverage()
    fig_pareto()
    fig_iterations()
