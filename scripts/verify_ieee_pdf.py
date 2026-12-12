#!/usr/bin/env python3
"""Check the delivered PDF with the bundled document runtime (pypdf/pdfplumber).

This is a mechanical check. Record visual inspection separately after viewing
all six pages rendered from the same PDF hash.
"""
import hashlib
import json
from pathlib import Path
import re

import pdfplumber
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper/ieee_6page"
pdf = OUT / "fair_copy.pdf"
reader = PdfReader(pdf)
assert len(reader.pages) == 6, "The fair copy must have exactly six pages including references."
font_records, seen = [], set()
for page in reader.pages:
    assert tuple(float(x) for x in page.mediabox) == (0, 0, 612, 792)
    for ref in page["/Resources"].get("/Font", {}).values():
        f = ref.get_object()
        name = str(f.get("/BaseFont", ""))
        if name in seen:
            continue
        seen.add(name)
        descendant = f.get("/DescendantFonts", [f])[0].get_object()
        descriptor = descendant.get("/FontDescriptor")
        embedded = bool(descriptor and any(k in descriptor.get_object() for k in ("/FontFile", "/FontFile2", "/FontFile3")))
        font_records.append({"name": name, "embedded": embedded})
        assert embedded, f"Font is not embedded: {name}"

pages = []
with pdfplumber.open(pdf) as doc:
    for i, p in enumerate(doc.pages):
        chars = [c for c in p.chars if c["text"].strip()]
        assert chars, f"Empty page {i+1}"
        bounds = [min(c["x0"] for c in chars), min(c["top"] for c in chars),
                  max(c["x1"] for c in chars), max(c["bottom"] for c in chars)]
        assert bounds[0] >= 45 and bounds[2] <= 567 and bounds[1] >= 35 and bounds[3] <= 745, (i+1, bounds)
        pages.append({"page": i+1, "characters": len(chars), "text_bounds_points": bounds})

text = "\n".join(p.extract_text() for p in reader.pages)
for marker in ("INCOMPLETE LAYOUT PROOF", "Layout proof", "Pending", "completed neural evidence pending"):
    assert marker not in text, f"Unfinished placeholder: {marker}"
assert "REFERENCES" in text.upper()
assert not re.search(r"\[\?\]", text)
log = (OUT / "fair_copy.log").read_text()
for pattern in (r"Overfull \\[hv]box", r"Citation .* undefined", r"Reference .* undefined", r"Missing character", r"Font shape .* undefined"):
    assert not re.search(pattern, log), f"Unresolved typesetting warning: {pattern}"

result = {"passed": True, "pdf_sha256": hashlib.sha256(pdf.read_bytes()).hexdigest(),
          "pages": pages, "page_count": len(pages), "paper_size": "US Letter",
          "fonts": font_records, "visual_review_required": True,
          "scope": "Mechanical PDF checks only; visual inspection must match this hash."}
(OUT / "pdf_validation.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({"passed": True, "page_count": len(pages), "embedded_fonts": len(font_records)}))
