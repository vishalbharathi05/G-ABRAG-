"""
make.py — cross-platform runner mirroring the Makefile targets (Windows has no `make`).

    python make.py <target> [<target> ...]

Targets: setup reproduce traces signals fusion run ablate stats figures tables web paper check test
         verify all
With the committed caches (cache/gen, cache/pools, cache/emb, cache/nli, cache/s2) every
target replays without loading an LLM.  `python make.py all verify` re-runs everything and then
checks every output against the submitted results in reference/.
"""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
BACKENDS = ["qwen", "llama"]
EXT = [("hotpotqa", b) for b in BACKENDS] + [("triviaqa", b) for b in BACKENDS]


def sh(*args: str) -> None:
    print("\n$ " + " ".join(args), flush=True)
    subprocess.run(list(args), cwd=ROOT, check=True)


def py(script: str, *args: str) -> None:
    sh(PY, f"scripts/{script}", *args)


def have_raw(dataset: str, backend: str) -> bool:
    return (ROOT / "cache" / "gen" / f"{backend}.jsonl").exists()


def tex_engine() -> list[str] | None:
    local = ROOT / "tools" / "tectonic.exe"
    if shutil.which("latexmk"):
        return ["latexmk", "-pdf", "-interaction=nonstopmode", "gabrag.tex"]
    if local.exists() or shutil.which("tectonic"):
        return [str(local) if local.exists() else "tectonic", "--keep-logs", "--keep-intermediates", "gabrag.tex"]
    return None


def t_setup():
    py("00_setup_check.py")


def t_reproduce():
    py("12_generate_traces.py", "--setting", "paper", "--dataset", "hotpotqa", "--backend", "qwen")
    py("10_reproduce_baseline.py", "--stage", "all")


def t_traces():
    for d, b in EXT:
        if have_raw(d, b):
            py("12_generate_traces.py", "--setting", "ext", "--dataset", d, "--backend", b)


def t_signals():
    py("20_compute_signals.py", "--verify-pools", "25")
    py("25_nli_templates.py")


def t_fusion():
    py("30_fit_fusion.py")


def t_run():
    py("40_run_gabrag.py")


def t_ablate():
    py("50_replay_and_sweep.py")
    py("55_error_analysis.py")


def t_stats():
    py("60_stats.py")


def t_figures():
    py("70_make_figures.py")


def t_tables():
    py("80_make_tables.py")
    py("85_check_macros.py")
    py("88_summary.py")


def t_check():
    py("90_check_paper_numbers.py")


def t_web():
    py("97_export_web.py")


def t_paper():
    eng = tex_engine()
    if eng is None:
        print("!! no TeX engine found (latexmk or tectonic). paper/gabrag.tex is ready but was not "
              "compiled; the submitted paper/gabrag.pdf is unchanged.")
    else:
        print("\n$ " + " ".join(eng), flush=True)
        if subprocess.run(eng, cwd=ROOT / "paper").returncode != 0:
            print("!! the TeX engine failed (Tectonic needs internet on its first run). "
                  "The results are unaffected; the submitted paper/gabrag.pdf is unchanged.")
    t_check()


def t_test():
    sh(PY, "-m", "pytest", "-q", "tests")


def t_verify():
    py("99_verify_reproduction.py")


TARGETS = {"setup": t_setup, "reproduce": t_reproduce, "traces": t_traces, "signals": t_signals,
           "fusion": t_fusion, "run": t_run, "ablate": t_ablate, "stats": t_stats,
           "figures": t_figures, "tables": t_tables, "web": t_web, "paper": t_paper, "check": t_check,
           "test": t_test, "verify": t_verify}
ALL = ["setup", "test", "reproduce", "traces", "signals", "fusion", "run", "ablate", "stats",
       "figures", "tables", "web", "paper"]

if __name__ == "__main__":
    wanted = sys.argv[1:] or ["all"]
    for t in wanted:
        for name in (ALL if t == "all" else [t]):
            if name not in TARGETS:
                sys.exit(f"unknown target '{name}'. Targets: {', '.join(TARGETS)} all")
            print(f"\n=================== {name} ===================", flush=True)
            TARGETS[name]()
    print("\ndone.")
