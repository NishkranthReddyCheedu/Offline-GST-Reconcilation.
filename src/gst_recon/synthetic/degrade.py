"""Turn clean rendered pages into realistic scans and phone photos.

All randomness comes from a `numpy.random.Generator` seeded by the caller,
so a dataset is byte-for-byte reproducible for a given seed and config.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pypdfium2 as pdfium
from PIL import Image

from gst_recon.core.config import NoiseConfig


@dataclass
class DegradeParams:
    """What was applied, saved alongside the ground truth."""

    rotation_deg: float = 0.0
    blur_sigma: float = 0.0
    jpeg_quality: int = 95
    shadow: bool = False
    perspective: float = 0.0
    upside_down: bool = False


def render_pdf_pages(pdf_path: Path, dpi: int = 200) -> list[np.ndarray]:
    """Rasterise each page to an RGB uint8 array."""
    pdf = pdfium.PdfDocument(str(pdf_path))
    try:
        pages = []
        for i in range(len(pdf)):
            bitmap = pdf[i].render(scale=dpi / 72)
            pages.append(np.asarray(bitmap.to_pil().convert("RGB")))
        return pages
    finally:
        pdf.close()


def _rotate(img: np.ndarray, angle: float, border: tuple[int, int, int]) -> np.ndarray:
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(
        img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=border
    )


def _jpeg(img: np.ndarray, quality: int) -> np.ndarray:
    ok, buf = cv2.imencode(
        ".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality]
    )
    if not ok:  # pragma: no cover - opencv failure
        raise RuntimeError("JPEG encode failed")
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def _blur(img: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(img, (0, 0), sigma) if sigma > 0.05 else img


def scan(
    img: np.ndarray, rng: np.random.Generator, noise: NoiseConfig
) -> tuple[np.ndarray, DegradeParams]:
    """Flatbed-scanner look: greyscale, slight skew, speckle, blur, JPEG."""
    p = DegradeParams(
        rotation_deg=float(rng.uniform(-noise.max_rotation_deg, noise.max_rotation_deg) / 2),
        blur_sigma=float(rng.uniform(0, noise.max_blur_sigma * 0.7)),
        jpeg_quality=int(rng.integers(*noise.jpeg_quality_range, endpoint=True)),
    )
    grey = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    grey = grey * rng.uniform(0.85, 1.0) + rng.uniform(0, 25)  # contrast / paper tone
    grey += rng.normal(0, 6, grey.shape)  # sensor noise
    speck = rng.random(grey.shape)
    grey[speck < 0.0008] = 0
    grey[speck > 0.9995] = 255
    out = cv2.cvtColor(np.clip(grey, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
    out = _rotate(out, p.rotation_deg, (255, 255, 255))
    out = _blur(out, p.blur_sigma)
    return _jpeg(out, p.jpeg_quality), p


def phone_photo(
    img: np.ndarray, rng: np.random.Generator, noise: NoiseConfig
) -> tuple[np.ndarray, DegradeParams]:
    """Phone-photo look: page on a darker surface, perspective, shadow, blur, JPEG."""
    p = DegradeParams(
        rotation_deg=float(rng.uniform(-noise.max_rotation_deg, noise.max_rotation_deg)),
        blur_sigma=float(rng.uniform(0.2, noise.max_blur_sigma)),
        jpeg_quality=int(rng.integers(*noise.jpeg_quality_range, endpoint=True)),
        shadow=bool(rng.random() < noise.shadow_probability),
        perspective=float(rng.uniform(0, noise.perspective_strength)),
        upside_down=bool(rng.random() < 0.05),
    )
    h, w = img.shape[:2]
    pad = int(0.08 * max(h, w))
    bg_colour = rng.integers(40, 110, size=3)
    canvas_h, canvas_w = h + 2 * pad, w + 2 * pad
    bg = np.ones((canvas_h, canvas_w, 3), np.float32) * bg_colour
    bg += rng.normal(0, 8, bg.shape)  # table texture

    s = p.perspective
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    jitter = rng.uniform(-s, s, size=(4, 2)) * np.array([w, h])
    dst = (src + pad + jitter).astype(np.float32)
    m = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(img.astype(np.float32), m, (canvas_w, canvas_h))
    mask = cv2.warpPerspective(np.ones((h, w), np.float32), m, (canvas_w, canvas_h))[..., None]
    out = warped * mask + bg * (1 - mask)

    # Warm white balance and uneven lighting.
    out *= np.array([1.0, rng.uniform(0.95, 1.0), rng.uniform(0.85, 0.97)], np.float32)
    yy, xx = np.mgrid[0:canvas_h, 0:canvas_w].astype(np.float32)
    light = 1 - 0.18 * (
        (xx / canvas_w - rng.uniform(0.3, 0.7)) ** 2 + (yy / canvas_h - rng.uniform(0.3, 0.7)) ** 2
    )
    out *= light[..., None]
    if p.shadow:
        angle = rng.uniform(0, np.pi)
        proj = xx * np.cos(angle) + yy * np.sin(angle)
        cut = rng.uniform(proj.min(), proj.max())
        soft = 1 / (1 + np.exp(-(proj - cut) / (0.02 * max(canvas_h, canvas_w))))
        out *= (1 - 0.35 * soft)[..., None]
    out += rng.normal(0, 4, out.shape)
    out = np.clip(out, 0, 255).astype(np.uint8)
    out = _rotate(out, p.rotation_deg, tuple(int(c) for c in bg_colour))  # type: ignore[arg-type]
    if p.upside_down:
        out = cv2.rotate(out, cv2.ROTATE_180)
    out = _blur(out, p.blur_sigma)
    scale = 0.75  # phone images are typically smaller than a 200-dpi scan
    out = cv2.resize(out, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return out, p  # JPEG compression happens once, in save_jpeg(quality=p.jpeg_quality)


def save_image_pdf(pages: list[np.ndarray], path: Path, dpi: int = 200) -> None:
    """Write an image-only PDF (no text layer), like a scanner would."""
    path.parent.mkdir(parents=True, exist_ok=True)
    images = [Image.fromarray(p) for p in pages]
    images[0].save(path, "PDF", resolution=float(dpi), save_all=True, append_images=images[1:])


def save_jpeg(img: np.ndarray, path: Path, quality: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(path, "JPEG", quality=quality)
