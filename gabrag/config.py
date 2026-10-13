"""
Central configuration for G-ABRAG.

The original AB-RAG hyperparameters are loaded *from the untouched baseline
file* (``baseline/configs/config.py``) so that the two systems can never drift
apart; G-ABRAG-specific settings are layered on top.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE_DIR = ROOT / "baseline"
DATA_DIR = BASELINE_DIR / "data"          # committed, prepared datasets of the original repo
BASELINE_LOGS = BASELINE_DIR / "logs"     # committed outputs backing the original paper
RESULTS_DIR = ROOT / "results"
CACHE_DIR = ROOT / "cache"
PAPER_DIR = ROOT / "paper"


def _load_baseline_config() -> dict:
    spec = importlib.util.spec_from_file_location(
        "abrag_baseline_config", BASELINE_DIR / "configs" / "config.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return dict(mod.CONFIG)


BASELINE_CONFIG = _load_baseline_config()

CONFIG = {
    **BASELINE_CONFIG,

    # ---- retrieval (values hard-coded inside the original scripts) ----
    "pool_depth": 100,            # candidate depth requested from each retriever
    "bge_query_prefix": "Represent this sentence for searching relevant passages: ",

    # ---- grounding signal S2* ----
    "nli_model": "cross-encoder/nli-deberta-v3-small",
    "nli_premise_max_tokens": 400,
    "nli_hypothesis_template": "The answer to the question '{q}' is {a}.",
    "glex_window_slack": 2,       # window lengths |a| .. |a|+slack
    "s2star_w_lex": 0.5,
    "s2star_w_nli": 0.5,

    # ---- calibrated fusion ----
    "fusion_features": ["S1", "S2star", "S3", "g_lex", "g_nli", "exact", "K"],
    "fusion_C_grid": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0],
    "fusion_inner_folds": 5,
    "dev_frac": 0.4,              # questions (not iterations) -> dev; rest -> test
    "crossfit_folds": 5,
    "tau_grid_step": 0.01,
    "ece_bins": 15,

    # ---- statistics ----
    "bootstrap_resamples": 10_000,

    # ---- backends available on a 4 GB GPU ----
    "backends": {
        # name -> generation spec
        "qwen": {"model": "Qwen/Qwen2.5-1.5B-Instruct", "quant": None,
                 "label": "Qwen2.5-1.5B"},
        "llama": {"model": "unsloth/Llama-3.2-3B-Instruct", "quant": "4bit",
                  "label": "Llama-3.2-3B"},
    },

    # ---- experimental settings ----
    # "paper": the original paper's setting (first 200 questions, pooled corpus of those 200)
    # "ext":   extended setting used for the G-ABRAG study (all prepared questions)
    "settings": {
        "paper": {"hotpotqa": 200, "triviaqa": 200},
        "ext": {"hotpotqa": 1000, "triviaqa": 600},
    },
}

K_SCHEDULE = [CONFIG["rerank_topk"] + i * CONFIG["k_step"] for i in range(CONFIG["T_max"])]  # [5, 10, 15]
