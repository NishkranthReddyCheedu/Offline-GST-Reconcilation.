"""OCR engine interface. Adapters turn an image into a `PageText` with word boxes."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from gst_recon.core.models import PageText


@runtime_checkable
class OcrEngine(Protocol):
    name: str

    def recognize(self, image: np.ndarray, page_no: int = 1) -> PageText:
        """OCR one page image (greyscale or RGB uint8)."""
        ...
