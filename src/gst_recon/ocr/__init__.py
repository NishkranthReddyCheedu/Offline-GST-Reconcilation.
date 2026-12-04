"""OCR engines behind one interface; pick with `ocr.engine` in the config."""

from __future__ import annotations

from gst_recon.core.config import OcrConfig
from gst_recon.ocr.base import OcrEngine


def get_engine(cfg: OcrConfig) -> OcrEngine:
    if cfg.engine == "tesseract":
        from gst_recon.ocr.tesseract import TesseractEngine

        return TesseractEngine(cfg.tesseract)
    if cfg.engine == "rapidocr":
        from gst_recon.ocr.rapidocr import RapidOcrEngine

        return RapidOcrEngine(cfg.rapidocr)
    raise ValueError(f"unknown OCR engine {cfg.engine!r}")  # pragma: no cover


__all__ = ["OcrEngine", "get_engine"]
