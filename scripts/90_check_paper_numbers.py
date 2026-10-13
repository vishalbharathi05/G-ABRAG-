"""
90_check_paper_numbers.py — Gate 7: every number in the paper must exist in results/.

1. Collects every numeric value stored in results/**/*.json (and the config),
   in all the roundings a paper would print (0-4 decimals; fractions also as
   percentages).
2. Extracts every numeric literal from paper/gabrag.tex and from the
   auto-generated paper/tables/*.tex and paper/numbers.tex (comments, labels,
   citations, references, lengths and figure options are stripped first).
3. Fails if a literal is found in neither the results nor the explicit
   allow-list paper/number_allowlist.json (non-result numbers such as model
   sizes, years or hyperparameters, each with a reason).

Run:  python scripts/90_check_paper_numbers.py
"""
import _common  # noqa: F401
import json
import re
import sys

from gabrag.config import CONFIG, PAPER_DIR, RESULTS_DIR
from gabrag.io import read_json

# a thousands-separated integer (10,000) or a plain decimal; "5,10,15" is three numbers
NUM = re.compile(r"(?<![\w.])(?:\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)(?![\w])")


def variants(v) -> set[str]:
    out = set()
    if isinstance(v, bool):
        return out
    if isinstance(v, int):
        out.add(str(abs(v)))
        return out
    a = abs(float(v))
    if a != a or a == float("inf"):
        return out
    for nd in range(0, 5):
        out.add(f"{a:.{nd}f}")
    if a <= 1.0:                       # fractions are also printed as percentages
        for nd in range(0, 3):
            out.add(f"{100 * a:.{nd}f}")
    return out


def walk(obj, acc: set[str]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            walk(v, acc)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            walk(v, acc)
    elif isinstance(obj, (int, float)):
        acc |= variants(obj)


def strip_tex(s: str) -> str:
    s = re.sub(r"(?<!\\)%.*", "", s)                                   # comments
    s = s.replace("{,}", ",")                                          # 10{,}000 -> 10,000
    s = re.sub(r"\\begin\{(thebibliography)\}.*?\\end\{\1\}", "", s, flags=re.S)
    s = re.sub(r"\\(cite|ref|eqref|label|bibliography|bibliographystyle|input|includegraphics"
               r"|documentclass|usepackage|url|href)(\[[^\]]*\])?\{[^}]*\}", "", s)
    s = re.sub(r"\\(begin|end)\{[^}]*\}(\{[^}]*\})?(\[[^\]]*\])?", "", s)   # environments + col specs
    s = re.sub(r"\\(vspace|hspace|setlength|addtolength|renewcommand|newcommand|multicolumn|multirow"
               r"|cmidrule|rule|resizebox|scalebox|raisebox|arraystretch|tabcolsep)\*?"
               r"(\([^)]*\))?(\[[^\]]*\])?(\{[^}]*\}){0,2}", " ", s)
    s = re.sub(r"-?\d+(\.\d+)?\s*(pt|em|ex|cm|mm|in)\b", "", s)        # lengths
    s = re.sub(r"\d*\.?\d*\\(columnwidth|textwidth|linewidth)", "", s)
    s = re.sub(r"\\[A-Za-z]+\d*", " ", s)                              # remaining macro names
    return s


def main() -> int:
    known: set[str] = set()
    for p in RESULTS_DIR.rglob("*.json"):
        walk(read_json(p), known)
    walk({k: v for k, v in CONFIG.items()}, known)
    allow_path = PAPER_DIR / "number_allowlist.json"
    allow = read_json(allow_path) if allow_path.exists() else {}
    allowed = set(allow)

    files = [PAPER_DIR / "gabrag.tex", PAPER_DIR / "numbers.tex"] + sorted((PAPER_DIR / "tables").glob("*.tex"))
    bad, n_checked = [], 0
    for f in files:
        if not f.exists():
            continue
        text = f.read_text(encoding="utf-8")
        if f.name == "numbers.tex":      # \newcommand{\name}{value}: check the value
            body = "\n".join(m.group(1) for m in
                             re.finditer(r"\\newcommand\{\\[A-Za-z]+\}\{(.*)\}\s*$", text, flags=re.M))
            body = body.replace("{,}", ",")
        else:
            body = strip_tex(text)
        for i, line in enumerate(body.splitlines(), 1):
            for m in NUM.finditer(line):
                tok = m.group(0)
                norm = tok.replace(",", "") if re.fullmatch(r"\d{1,3}(,\d{3})+", tok) else tok
                n_checked += 1
                if norm in known or norm in allowed or tok in allowed:
                    continue
                # integers with leading context like "top-5" / "K=10" are config values
                bad.append((f.name, i, tok, line.strip()[:90]))
    print(f"checked {n_checked} numeric literals in {sum(f.exists() for f in files)} files "
          f"against {len(known)} result values and {len(allowed)} allow-listed constants")
    if bad:
        print(f"\n{len(bad)} number(s) NOT found in results/ or the allow-list:")
        for name, i, tok, ctx in bad:
            print(f"  {name}:{i}: {tok:<10} | {ctx}")
        return 1
    print("OK: every number in the paper is backed by results/ (or explicitly allow-listed).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
