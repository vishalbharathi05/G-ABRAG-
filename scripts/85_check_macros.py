"""85_check_macros.py — every result macro used in the paper must be defined in paper/numbers.tex."""
import _common  # noqa: F401
import re
import sys

from gabrag.config import PAPER_DIR

defined = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", (PAPER_DIR / "numbers.tex").read_text(encoding="utf-8")))
PREFIX = re.compile(r"^(HQ|TQ|HL|TL|Rel|Err|Nli|Repro|Corpus|NQuest|Recall|Rebuild|nHQ|nTQ|nHL|nTL)")
missing = set()
for name in ("gabrag.tex", "sec_method.tex"):
    text = re.sub(r"(?<!\\)%.*", "", (PAPER_DIR / name).read_text(encoding="utf-8"))
    for m in re.findall(r"\\([A-Za-z]+)", text):
        if PREFIX.match(m) and m not in defined:
            missing.add(m)
print(f"{len(defined)} macros defined; missing: {sorted(missing) or 'none'}")
sys.exit(1 if missing else 0)
