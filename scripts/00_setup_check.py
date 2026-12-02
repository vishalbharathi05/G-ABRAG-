"""
00_setup_check.py — Phase 0 gate.

Prints Python / torch / CUDA versions and VRAM, checks that every model used in
the project can be downloaded and loaded, and reports whether the optional API
backends (Anthropic, Ollama) are reachable. Writes results/setup_check.json.

Run:  python scripts/00_setup_check.py [--skip-models]
"""
import _common  # noqa: F401
import argparse
import os
import platform
import shutil
import sys

from gabrag.config import BASELINE_DIR, CONFIG, DATA_DIR, RESULTS_DIR
from gabrag.io import write_json


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-models", action="store_true", help="do not download/load models")
    args = ap.parse_args()
    rep: dict = {"python": sys.version.split()[0], "platform": platform.platform()}
    ok = True

    import torch
    rep["torch"] = torch.__version__
    rep["cuda_available"] = torch.cuda.is_available()
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        rep["cuda_version"] = torch.version.cuda
        rep["gpu"] = p.name
        rep["vram_gb"] = round(p.total_memory / 2**30, 2)
    for mod in ("transformers", "sentence_transformers", "faiss", "rank_bm25", "sklearn",
                "scipy", "numpy", "matplotlib", "bitsandbytes"):
        try:
            rep[mod] = getattr(__import__(mod), "__version__", "installed")
        except Exception as e:  # noqa: BLE001
            rep[mod] = f"MISSING ({type(e).__name__})"
            ok = ok and mod == "bitsandbytes"   # only needed for the 4-bit backbone

    rep["baseline_present"] = (BASELINE_DIR / "experiments" / "confidence.py").exists()
    rep["data"] = {d: (DATA_DIR / f"{d}.jsonl").exists() for d in ("hotpotqa", "triviaqa")}
    ok = ok and rep["baseline_present"] and all(rep["data"].values())

    # optional backends / tools
    rep["ANTHROPIC_API_KEY_present"] = bool(os.environ.get("ANTHROPIC_API_KEY"))
    rep["ollama_on_path"] = shutil.which("ollama") is not None
    rep["latex"] = {t: shutil.which(t) is not None for t in ("latexmk", "pdflatex", "tectonic")}
    rep["latex"]["tools/tectonic"] = (BASELINE_DIR.parent / "tools" / "tectonic.exe").exists()

    models: dict = {}
    if not args.skip_models:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        from sentence_transformers import CrossEncoder, SentenceTransformer
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        def attempt(name, fn, required=True):
            nonlocal ok
            try:
                fn()
                models[name] = "ok"
            except Exception as e:  # noqa: BLE001
                if required:
                    models[name] = f"FAILED: {type(e).__name__}: {str(e)[:200]}"
                    ok = False
                else:   # LLM tokenizers: only needed to regenerate answers (cache/gen is committed)
                    models[name] = (f"not available ({type(e).__name__}); only needed to regenerate "
                                    "answers without cache/gen")
            print(f"  {name:<45} {models[name]}", flush=True)

        print("model checks (downloads on first run):")
        attempt(CONFIG["embed_model"], lambda: SentenceTransformer(CONFIG["embed_model"], device=dev))
        attempt(CONFIG["reranker_model"], lambda: CrossEncoder(CONFIG["reranker_model"], device=dev))

        def nli():
            AutoTokenizer.from_pretrained(CONFIG["nli_model"])
            m = AutoModelForSequenceClassification.from_pretrained(CONFIG["nli_model"])
            assert {k.lower() for k in m.config.label2id} >= {"entailment", "contradiction", "neutral"}
        attempt(CONFIG["nli_model"], nli)
        for b in CONFIG["backends"].values():   # tokenizer only; weights load when first used
            attempt(b["model"] + " (tokenizer)", lambda b=b: AutoTokenizer.from_pretrained(b["model"]),
                    required=False)
    rep["models"] = models
    rep["ok"] = ok

    print("\n=== setup check ===")
    for k, v in rep.items():
        if k != "models":
            print(f"{k:<28} {v}")
    write_json(RESULTS_DIR / "setup_check.json", rep)
    print("\nSETUP OK" if ok else "\nSETUP FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
