"""Load a PDF or image and produce `PageText` for every page.

PDF pages with a usable text layer are read directly (no OCR). Scanned PDF
pages and photos are rasterised, preprocessed and sent to the OCR engine.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pdfplumber
import pypdfium2 as pdfium
from PIL import Image, ImageOps

from gst_recon.core.config import Settings
from gst_recon.core.logging import get_logger
from gst_recon.core.models import BBox, OcrWord, PageText, TextSource
from gst_recon.ingest.preprocess import (
    PreprocessResult,
    apply_rotation,
    detect_orientation,
    preprocess,
)
from gst_recon.ocr.base import OcrEngine

log = get_logger("ingest")

PDF_SUFFIXES = {".pdf"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".bmp"}


class UnsupportedFileError(ValueError):
    pass


@dataclass
class IngestedPage:
    text: PageText
    image: np.ndarray | None = None  # preprocessed image that was OCR'd (None for text layer)
    preprocess: PreprocessResult | None = None


@dataclass
class IngestedDocument:
    path: Path
    sha256: str
    media_type: str  # pdf | image
    pages: list[IngestedPage] = field(default_factory=list)
    seconds: float = 0.0

    @property
    def page_texts(self) -> list[PageText]:
        return [p.text for p in self.pages]

    @property
    def used_ocr(self) -> bool:
        return any(p.text.source == TextSource.OCR for p in self.pages)


MIN_WORDS = 25
MIN_MEAN_CONF = 70.0


def mean_confidence(page: PageText) -> float:
    return sum(w.confidence for w in page.words) / len(page.words) if page.words else 0.0


def looks_misoriented(page: PageText) -> bool:
    return len(page.words) < MIN_WORDS or mean_confidence(page) < MIN_MEAN_CONF


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def media_type_of(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in PDF_SUFFIXES:
        return "pdf"
    if suffix in IMAGE_SUFFIXES:
        return "image"
    raise UnsupportedFileError(f"unsupported file type: {path.name}")


def text_layer_words(page: pdfplumber.page.Page) -> list[OcrWord]:
    words = page.extract_words(keep_blank_chars=False, use_text_flow=False)
    return [
        OcrWord(
            text=w["text"],
            confidence=100.0,
            bbox=BBox(x0=w["x0"], y0=w["top"], x1=w["x1"], y1=w["bottom"]),
        )
        for w in words
        if w["text"].strip()
    ]


def render_pdf_page(path: Path, index: int, dpi: int) -> np.ndarray:
    pdf = pdfium.PdfDocument(str(path))
    try:
        return np.asarray(pdf[index].render(scale=dpi / 72).to_pil().convert("RGB"))
    finally:
        pdf.close()


def load_image(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)  # honour phone camera orientation tags
        return np.asarray(im.convert("RGB"))


def ingest_file(path: Path, settings: Settings, engine: OcrEngine | None) -> IngestedDocument:
    """Extract text for every page of a PDF or image file."""
    start = time.perf_counter()
    media = media_type_of(path)
    doc = IngestedDocument(path=path, sha256=file_sha256(path), media_type=media)
    cfg = settings.ingest

    # Orientation detection costs ~2 s per page, so it only runs when the first
    # OCR pass looks wrong (an upside-down or sideways page reads as junk).
    first_pass_cfg = cfg.model_copy(update={"correct_rotation": False})

    def ocr(img: np.ndarray, page_no: int, is_photo: bool | None) -> IngestedPage:
        if engine is None:
            raise RuntimeError(f"{path.name} page {page_no} needs OCR but no engine is set")
        pre = preprocess(img, first_pass_cfg, is_photo=is_photo)
        page = engine.recognize(pre.image, page_no)
        if cfg.correct_rotation and looks_misoriented(page):
            rot = detect_orientation(pre.image, min_conf=0.0)  # verified below
            if rot:
                rotated = apply_rotation(pre.image, rot)
                retry = engine.recognize(rotated, page_no)
                if mean_confidence(retry) > mean_confidence(page):
                    pre.image, pre.rotation = rotated, rot
                    pre.steps.append(f"rotate {rot}")
                    page = retry
        return IngestedPage(page, pre.image, pre)

    if media == "pdf":
        with pdfplumber.open(path) as pdf:
            for i, page in enumerate(pdf.pages):
                words = text_layer_words(page)
                n_chars = sum(len(w.text) for w in words)
                if n_chars >= cfg.min_text_layer_chars:
                    doc.pages.append(
                        IngestedPage(
                            PageText(
                                page_no=i + 1,
                                source=TextSource.TEXT_LAYER,
                                width=float(page.width),
                                height=float(page.height),
                                words=words,
                            )
                        )
                    )
                else:
                    img = render_pdf_page(path, i, cfg.pdf_render_dpi)
                    doc.pages.append(ocr(img, i + 1, is_photo=False))
    else:
        doc.pages.append(ocr(load_image(path), 1, is_photo=None))
    doc.seconds = time.perf_counter() - start
    log.debug(
        "ingested %s: %d pages, ocr=%s, %.2fs", path.name, len(doc.pages), doc.used_ocr, doc.seconds
    )
    return doc
