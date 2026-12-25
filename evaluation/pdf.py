"""Turns the plain-text corpus into simple PDFs, so page citations are real."""

from __future__ import annotations

import textwrap
from pathlib import Path
from typing import List

PAGE_BREAK = "=== page ==="
LINES_PER_PAGE = 48


def read_pages(path: Path) -> List[str]:
    """Return the text of each page of a corpus file."""
    return [p.strip() for p in path.read_text(encoding="ascii").split(PAGE_BREAK)]


def _page_stream(text: str) -> str:
    lines = [
        line
        for paragraph in text.split("\n")
        for line in (textwrap.wrap(paragraph, 90) or [""])
    ]
    if len(lines) > LINES_PER_PAGE:
        raise ValueError(f"Page has {len(lines)} lines; the limit is {LINES_PER_PAGE}")
    shown = []
    for line in lines:
        for char in "\\()":
            line = line.replace(char, "\\" + char)
        shown.append(f"({line}) Tj T*")
    return "BT /F1 11 Tf 14 TL 60 740 Td " + "\n".join(shown) + " ET"


def build_pdf(pages: List[str]) -> bytes:
    """Build a minimal PDF from a list of page texts (ASCII only)."""
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(len(pages)))
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for i, text in enumerate(pages):
        stream = _page_stream(text)
        objects.append(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * i} 0 R >>"
        )
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")

    body, offsets = "%PDF-1.4\n", []
    for number, obj in enumerate(objects, start=1):
        offsets.append(len(body))
        body += f"{number} 0 obj\n{obj}\nendobj\n"
    xref = len(body)
    body += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n"
    body += "".join(f"{offset:010d} 00000 n \n" for offset in offsets)
    body += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
    body += f"startxref\n{xref}\n%%EOF\n"
    return body.encode("ascii")
