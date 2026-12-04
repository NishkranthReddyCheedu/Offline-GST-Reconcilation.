"""RapidOCR adapter (optional): PP-OCR models on onnxruntime.

Install with `pip install rapidocr-onnxruntime` and set `ocr.engine: rapidocr`.
Not installed by default to keep the setup small; see the README.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from gst_recon.core.models import BBox, OcrWord, PageText, TextSource


class RapidOcrEngine:
    name = "rapidocr"

    def __init__(self, options: dict[str, Any] | None = None) -> None:
        try:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - depends on optional package
            raise RuntimeError(
                "RapidOCR is not installed. Run `pip install rapidocr-onnxruntime` "
                "or set ocr.engine to 'tesseract'."
            ) from exc
        self._ocr = RapidOCR(**(options or {}))

    def recognize(self, image: np.ndarray, page_no: int = 1) -> PageText:
        result, _ = self._ocr(image)
        return to_page_text(result or [], image.shape[1], image.shape[0], page_no)


def to_page_text(result: list[Any], width: int, height: int, page_no: int) -> PageText:
    """Convert RapidOCR line results ([box, text, score]) to word-level `PageText`.

    RapidOCR returns text lines; each line is split on spaces and the line box is
    divided proportionally by character count, so downstream code sees words.
    """
    words: list[OcrWord] = []
    for line_no, (box, text, score) in enumerate(result, start=1):
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        tokens = str(text).split()
        n_chars = max(1, sum(len(t) for t in tokens) + len(tokens) - 1)
        cursor = x0
        for tok in tokens:
            w = (x1 - x0) * len(tok) / n_chars
            words.append(
                OcrWord(
                    text=tok,
                    confidence=float(score) * 100,
                    bbox=BBox(x0=cursor, y0=y0, x1=cursor + w, y1=y1),
                    line_no=line_no,
                )
            )
            cursor += w + (x1 - x0) / n_chars
    return PageText(page_no=page_no, source=TextSource.OCR, width=width, height=height, words=words)
