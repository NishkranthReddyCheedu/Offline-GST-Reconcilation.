"""Tesseract adapter (default engine) using pytesseract's word-level output."""

from __future__ import annotations

import numpy as np
import pytesseract

from gst_recon.core.config import TesseractConfig
from gst_recon.core.models import BBox, OcrWord, PageText, TextSource


class TesseractEngine:
    name = "tesseract"

    def __init__(self, cfg: TesseractConfig) -> None:
        self.cfg = cfg
        self._config = f"--oem {cfg.oem} --psm {cfg.psm} -c preserve_interword_spaces=1"

    def recognize(self, image: np.ndarray, page_no: int = 1) -> PageText:
        data = pytesseract.image_to_data(
            image,
            lang=self.cfg.lang,
            config=self._config,
            output_type=pytesseract.Output.DICT,
        )
        words: list[OcrWord] = []
        for i, text in enumerate(data["text"]):
            text = (text or "").strip()
            conf = float(data["conf"][i])
            if not text or conf < 0:  # conf -1 marks layout rows, not words
                continue
            x, y, w, h = (data[k][i] for k in ("left", "top", "width", "height"))
            words.append(
                OcrWord(
                    text=text,
                    confidence=max(0.0, min(100.0, conf)),
                    bbox=BBox(x0=x, y0=y, x1=x + w, y1=y + h),
                    line_no=int(data["line_num"][i]) + 1000 * int(data["par_num"][i]),
                    block_no=int(data["block_num"][i]),
                )
            )
        h, w = image.shape[:2]
        return PageText(page_no=page_no, source=TextSource.OCR, width=w, height=h, words=words)
