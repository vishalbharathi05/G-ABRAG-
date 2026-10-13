"""95_render_pdf.py — render paper/gabrag.pdf to PNG pages and a contact sheet (paper/preview/)."""
import _common  # noqa: F401
import sys

import pymupdf
from PIL import Image

from gabrag.config import PAPER_DIR

out = PAPER_DIR / "preview"
out.mkdir(exist_ok=True)
doc = pymupdf.open(PAPER_DIR / "gabrag.pdf")
dpi = int(sys.argv[1]) if len(sys.argv) > 1 else 70
for i, page in enumerate(doc, 1):
    page.get_pixmap(dpi=dpi).save(out / f"page{i}.png")
pix = [p.get_pixmap(dpi=42) for p in doc]
cols = 4
rows = (len(pix) + cols - 1) // cols
sheet = Image.new("RGB", (pix[0].width * cols, pix[0].height * rows), "white")
for i, p in enumerate(pix):
    sheet.paste(Image.frombytes("RGB", (p.width, p.height), p.samples),
                ((i % cols) * pix[0].width, (i // cols) * pix[0].height))
sheet.save(out / "sheet.png")
# how full is the last page? (fraction of the page height covered by text blocks)
last = doc[-1]
bottom = max((b[3] for b in last.get_text("blocks")), default=0)
print(f"{len(doc)} pages; last page filled to {100 * bottom / last.rect.height:.0f}% of its height -> {out}")
