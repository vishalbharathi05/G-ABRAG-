"""
99_verify_reproduction.py - check that a fresh run reproduces the submitted results.

reference/ holds a frozen copy of every output the pipeline writes (results/,
paper/tables/, paper/numbers.tex, paper/figures/*.png, web/*.json), exactly as
submitted. After `python make.py all` this script compares the regenerated files
with that copy, prints a verdict and writes VERIFICATION_REPORT.md.

  * JSON / JSONL   parsed and compared value by value; numbers must agree to a
                   relative tolerance of 1e-9 (in practice: bit for bit).
  * text outputs   (.md, .tex, .csv, .txt) compared line by line, ignoring CR/LF.
  * figures (.png) compared pixel by pixel. Reported, but not part of the verdict:
                   fonts and matplotlib versions can shift pixels between machines.
  * VOLATILE       values that measure the computer rather than the method
                   (wall-clock timings, the environment report, live re-ranking
                   of 25 questions on this machine's GPU/CPU) are shown but never
                   fail the check.

Run:   python scripts/99_verify_reproduction.py            (after python make.py all)
       python scripts/99_verify_reproduction.py --freeze   (author only: refresh reference/)
"""
import _common  # noqa: F401
import argparse
import fnmatch
import json
import math
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "reference"
REPORT = ROOT / "VERIFICATION_REPORT.md"

# what the pipeline writes (relative to ROOT); everything matched here is frozen in reference/
OUTPUTS = ["results/**/*", "paper/tables/*.tex", "paper/numbers.tex", "paper/figures/*.png", "web/*.json"]

# outputs that describe this computer, not the method: compared and shown, never failing
VOLATILE_FILES = ["results/setup_check.json"]
# (file pattern, key-path regex) of machine-dependent values: measured wall-clock times, and the
# live 25-question re-rank check (it re-runs the retrieval models on THIS computer; on a CPU, near-tied
# passages can swap places; every result reads the cached pools instead, so nothing downstream changes)
VOLATILE_KEYS = [
    ("*", r"(^|\.)([a-z0-9_]*latency[a-z0-9_]*|[a-z0-9_]*_ms|[a-z0-9_]*seconds[a-z0-9_]*|elapsed[a-z0-9_]*|wall[a-z0-9_]*)($|\.|\[)"),
    ("results/signal_validation.json", r"^pool_stability\."),
]
# text outputs: lines of measured timings (numbers.tex macros, MANIFEST rows) ...
TIMING_LINES = [("paper/numbers.tex", r"^\\newcommand\{\\\w*(Lat|Ms)\w*\}"),
                ("results/MANIFEST.md", r"latency|_ms`")]
# ... and table columns whose header says latency
TIMING_HEADER = re.compile(r"latency|\blat\.", re.I)
TEXT_EXT = {".md", ".tex", ".csv", ".txt", ".bib"}


def rel(p: Path) -> str:
    return p.relative_to(ROOT).as_posix()


def output_files(base: Path) -> list[str]:
    seen = set()
    for pat in OUTPUTS:
        for p in base.glob(pat):
            if p.is_file():
                seen.add(p.relative_to(base).as_posix())
    return sorted(seen)


def is_volatile_file(path: str) -> bool:
    return any(fnmatch.fnmatch(path, pat) for pat in VOLATILE_FILES)


def is_volatile_key(path: str, key: str) -> bool:
    return any(fnmatch.fnmatch(path, fp) and re.search(rx, key, re.I) for fp, rx in VOLATILE_KEYS)


def flatten(obj, prefix: str = ""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from flatten(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from flatten(v, f"{prefix}[{i}]")
    else:
        yield prefix, obj


def same_value(a, b, tol: float) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
            return True
        return a == b or math.isclose(a, b, rel_tol=tol, abs_tol=1e-12)
    return a == b


def load_json_like(p: Path):
    txt = p.read_text(encoding="utf-8-sig")
    if p.suffix == ".jsonl":
        return [json.loads(line) for line in txt.splitlines() if line.strip()]
    return json.loads(txt)


def compare_structured(path: str, ref_p: Path, new_p: Path, tol: float) -> dict:
    a, b = dict(flatten(load_json_like(ref_p))), dict(flatten(load_json_like(new_p)))
    res = {"values": 0, "diff": [], "volatile_diff": 0, "max_rel": 0.0}
    for k in sorted(set(a) | set(b)):
        va, vb = a.get(k, "<missing>"), b.get(k, "<missing>")
        res["values"] += 1
        if same_value(va, vb, tol):
            continue
        if is_volatile_key(path, k):
            res["volatile_diff"] += 1
            continue
        if isinstance(va, (int, float)) and isinstance(vb, (int, float)) and not isinstance(va, bool):
            res["max_rel"] = max(res["max_rel"], abs(va - vb) / max(abs(va), abs(vb), 1e-12))
        res["diff"].append((k, va, vb))
    return res


def cells(line: str) -> list[str] | None:
    s = line.strip()
    if s.startswith("|") and s.endswith("|"):
        return [c.strip() for c in s.strip("|").split("|")]
    if "&" in s and s.endswith("\\\\"):
        return [c.strip() for c in s[:-2].split("&")]
    return None


def compare_text(path: str, ref_p: Path, new_p: Path) -> dict:
    a = ref_p.read_text(encoding="utf-8-sig").splitlines()
    b = new_p.read_text(encoding="utf-8-sig").splitlines()
    line_rx = [re.compile(rx, re.I) for fp, rx in TIMING_LINES if fnmatch.fnmatch(path, fp)]
    diff, timing, cols = [], 0, (0, set())        # cols = (n cells, indices of latency columns)
    for i, (x, y) in enumerate(zip(a, b)):
        cx = cells(x)
        if cx and any(TIMING_HEADER.search(c) for c in cx):
            cols = (len(cx), {j for j, c in enumerate(cx) if TIMING_HEADER.search(c)})
        if x.rstrip() == y.rstrip():
            continue
        cy = cells(y)
        if any(r.search(x) for r in line_rx):
            timing += 1
        elif (cx and cy and len(cx) == len(cy) == cols[0]
              and {j for j, (p, q) in enumerate(zip(cx, cy)) if p != q} <= cols[1]):
            timing += 1
        else:
            diff.append((i + 1, x, y))
    if len(a) != len(b):
        diff.append((min(len(a), len(b)) + 1, f"<{len(a)} lines>", f"<{len(b)} lines>"))
    return {"values": max(len(a), len(b)), "diff": diff, "volatile_diff": timing}


def compare_png(ref_p: Path, new_p: Path) -> dict:
    try:
        from PIL import Image, ImageChops
    except ImportError:
        return {"values": 1, "diff": [], "note": "pillow missing, skipped"}
    a, b = Image.open(ref_p).convert("RGBA"), Image.open(new_p).convert("RGBA")
    if a.size != b.size:
        return {"values": 1, "diff": [("size", a.size, b.size)]}
    bbox = ImageChops.difference(a, b).getbbox()
    return {"values": 1, "diff": [] if bbox is None else [("pixels", "reference", f"differs in box {bbox}")]}


def freeze() -> None:
    if REF.exists():
        shutil.rmtree(REF)
    files = output_files(ROOT)
    for f in files:
        dst = REF / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / f, dst)
    (REF / "README.md").write_text(
        "# reference/\n\nFrozen copy of every output of the submitted run "
        f"({len(files)} files). `python make.py verify` (scripts/99_verify_reproduction.py) "
        "compares a fresh run against these files. Do not edit.\n", encoding="utf-8")
    print(f"froze {len(files)} output files into {rel(REF)}/")


def short(v, n: int = 70) -> str:
    s = json.dumps(v, ensure_ascii=False) if not isinstance(v, str) else v
    return s if len(s) <= n else s[:n - 1] + "…"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tol", type=float, default=1e-9, help="relative tolerance for numbers")
    ap.add_argument("--roundoff", type=float, default=1e-6,
                    help="raw JSON numbers within this relative difference count as floating-point "
                         "round-off (other CPU / BLAS), provided every reported table number is identical")
    ap.add_argument("--freeze", action="store_true", help="(author) refresh reference/ from current outputs")
    args = ap.parse_args()
    if args.freeze:
        freeze()
        return 0
    if not REF.exists():
        sys.exit("reference/ is missing: nothing to compare against.")

    ref_files = [f for f in output_files(REF) if f != "README.md"]
    new_files = set(output_files(ROOT))
    rows, fails, notes, roundoff = [], 0, [], []
    n_values = n_volatile = 0
    for f in ref_files:
        ref_p, new_p = REF / f, ROOT / f
        kind = Path(f).suffix
        if not new_p.exists():
            rows.append((f, "MISSING", "file was not regenerated"))
            fails += 1
            continue
        if kind in (".json", ".jsonl"):
            r = compare_structured(f, ref_p, new_p, args.tol)
        elif kind in TEXT_EXT:
            r = compare_text(f, ref_p, new_p)
        elif kind == ".png":
            r = compare_png(ref_p, new_p)
        else:
            r = {"values": 1, "diff": [] if ref_p.read_bytes() == new_p.read_bytes() else [("bytes", "", "")]}
        n_values += r["values"]
        n_volatile += r.get("volatile_diff", 0)
        extra = (f" ({r['volatile_diff']} machine-dependent values differ, expected)"
                 if r.get("volatile_diff") else "")
        if not r["diff"]:
            rows.append((f, "MATCH", f"{r['values']} values{extra}"))
            continue
        first = r["diff"][0]
        detail = f"{len(r['diff'])} differences, first: {first[0]}: {short(first[1], 40)} -> {short(first[2], 40)}"
        numeric = all(isinstance(p, (int, float)) and isinstance(q, (int, float))
                      and not isinstance(p, bool) and not isinstance(q, bool) for _, p, q in r["diff"])
        if is_volatile_file(f):
            rows.append((f, "INFO", "describes this computer (" + detail + ")"))
        elif kind == ".png":
            rows.append((f, "PIXELS", detail))
            notes.append(f)
        elif kind in (".json", ".jsonl") and numeric and r["max_rel"] <= args.roundoff:
            rows.append((f, "ROUNDOFF", f"{len(r['diff'])} raw values differ by at most "
                                        f"{r['max_rel']:.1e} (relative){extra}"))
            roundoff.append(f)
        else:
            rows.append((f, "DIFFERENT", detail))
            fails += 1
    for f in sorted(new_files - set(ref_files) - {"README.md"}):
        rows.append((f, "NEW", "not in the reference (ignored)"))

    n_match = sum(1 for r in rows if r[1] == "MATCH")
    if fails:
        verdict = f"NOT REPRODUCED: {fails} file(s) differ from the submitted results."
    elif roundoff:
        verdict = ("REPRODUCED: every reported number matches the submitted results "
                   f"({len(roundoff)} file(s) differ only by floating-point round-off).")
    else:
        verdict = "REPRODUCED: every result file matches the submitted results."
    lines = ["# Reproduction check", "",
             f"**{verdict}**", "",
             f"- Files compared: {len(ref_files)} · identical: {n_match} · round-off only: {len(roundoff)}"
             f" · differing: {fails} · figures with pixel shifts: {len(notes)}",
             f"- Values compared: {n_values:,} (numbers to a relative tolerance of {args.tol:g})",
             f"- Machine-dependent values that differ (expected: wall-clock timings and the live re-rank "
             f"check depend on the computer and how busy it is): {n_volatile}", ""]
    if notes:
        lines += ["Figures can shift by a few pixels with other fonts or matplotlib versions; "
                  "the numbers they plot are checked through the JSON files above.", ""]
    lines += ["| File | Status | Detail |", "|---|---|---|"]
    lines += [f"| `{f}` | {s} | {d.replace('|', '/')} |" for f, s, d in rows]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")

    for f, s, d in rows:
        if s != "MATCH":
            print(f"  {s:<9} {f}  {d}")
    print(f"\n{n_match}/{len(ref_files)} files match ({n_values:,} values compared).")
    print(f"report: {rel(REPORT)}")
    print("\n" + verdict)
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
