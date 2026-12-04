"""Reading-order text from word boxes (works for both OCR and PDF text layers)."""

from __future__ import annotations

from itertools import pairwise
from statistics import median

from gst_recon.core.models import OcrWord, PageText


def group_lines(words: list[OcrWord]) -> list[list[OcrWord]]:
    """Cluster words into visual lines by vertical centre, then sort left to right."""
    if not words:
        return []
    heights = [w.bbox.y1 - w.bbox.y0 for w in words if w.bbox.y1 > w.bbox.y0]
    tol = 0.55 * (median(heights) if heights else 10.0)
    ordered = sorted(words, key=lambda w: (w.bbox.y0 + w.bbox.y1) / 2)
    lines: list[list[OcrWord]] = []
    centres: list[float] = []
    for w in ordered:
        c = (w.bbox.y0 + w.bbox.y1) / 2
        if lines and abs(c - centres[-1]) <= tol:
            lines[-1].append(w)
            n = len(lines[-1])
            centres[-1] = centres[-1] + (c - centres[-1]) / n
        else:
            lines.append([w])
            centres.append(c)
    return [sorted(line, key=lambda w: w.bbox.x0) for line in lines]


def line_text(line: list[OcrWord]) -> str:
    """Join words; a wide horizontal gap becomes a column separator ('  ')."""
    if not line:
        return ""
    widths = [(w.bbox.x1 - w.bbox.x0) / max(1, len(w.text)) for w in line]
    char_w = median(widths) if widths else 5.0
    parts = [line[0].text]
    for prev, cur in pairwise(line):
        gap = cur.bbox.x0 - prev.bbox.x1
        parts.append("   " if gap > 2.5 * char_w else " ")
        parts.append(cur.text)
    return "".join(parts)


def page_to_text(page: PageText) -> str:
    return "\n".join(line_text(line) for line in group_lines(page.words))


def document_text(pages: list[PageText]) -> str:
    return "\n\n".join(
        f"--- page {p.page_no} ---\n{page_to_text(p)}" if len(pages) > 1 else page_to_text(p)
        for p in pages
    )
