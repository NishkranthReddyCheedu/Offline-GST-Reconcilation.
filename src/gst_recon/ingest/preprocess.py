"""Image preprocessing for OCR: page crop, orientation, deskew, denoise, binarise, resize.

Each step is optional (see `ingest` in the config) and records what it did, so
the review UI and the benchmark can show why a page looks the way it does.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from gst_recon.core.config import IngestConfig
from gst_recon.core.logging import get_logger

log = get_logger("ingest.preprocess")

TARGET_MIN_WIDTH = 1600  # px; Tesseract reads best with ~25-35 px capital height


@dataclass
class PreprocessResult:
    image: np.ndarray  # greyscale (or binary) uint8
    steps: list[str] = field(default_factory=list)
    rotation: int = 0  # degrees applied by orientation correction (0/90/180/270)
    skew_deg: float = 0.0
    cropped: bool = False


def to_grey(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_RGBA2GRAY)
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def _order_corners(pts: np.ndarray) -> np.ndarray:
    pts = pts.reshape(4, 2).astype(np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array(
        [pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]],
        dtype=np.float32,
    )


def find_page_quad(grey: np.ndarray, min_area_frac: float = 0.25) -> np.ndarray | None:
    """Locate a bright page on a darker background; return its 4 corners or None."""
    scale = 800 / max(grey.shape)
    small = cv2.resize(grey, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (5, 5), 0)
    _, mask = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    biggest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(biggest)
    img_area = small.shape[0] * small.shape[1]
    if area < min_area_frac * img_area or area > 0.97 * img_area:
        return None  # no distinct page (e.g. a flat scan that fills the frame)
    peri = cv2.arcLength(biggest, True)
    for eps in (0.02, 0.03, 0.05):
        approx = cv2.approxPolyDP(biggest, eps * peri, True)
        if len(approx) == 4:
            return _order_corners(approx) / scale
    rect = cv2.boxPoints(cv2.minAreaRect(biggest))
    return _order_corners(rect) / scale


def warp_page(img: np.ndarray, quad: np.ndarray) -> np.ndarray:
    tl, tr, br, bl = quad
    w = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
    h = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    m = cv2.getPerspectiveTransform(quad.astype(np.float32), dst)
    return cv2.warpPerspective(
        img, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )


def estimate_skew(grey: np.ndarray, max_angle: float = 8.0, step: float = 0.2) -> float:
    """Projection-profile deskew: the angle that makes text rows sharpest.

    Returns the rotation (degrees, counter-clockwise positive as in OpenCV)
    to apply so that text lines become horizontal.
    """
    scale = 1000 / max(grey.shape)
    small = cv2.resize(grey, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    _, binary = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    h, w = binary.shape
    centre = (w / 2, h / 2)
    best_angle, best_score = 0.0, -1.0
    for angle in np.arange(-max_angle, max_angle + 1e-9, step):
        m = cv2.getRotationMatrix2D(centre, float(angle), 1.0)
        rotated = cv2.warpAffine(binary, m, (w, h), flags=cv2.INTER_NEAREST)
        profile = rotated.sum(axis=1, dtype=np.float64)
        score = float(np.sum(np.diff(profile) ** 2))
        if score > best_score:
            best_angle, best_score = float(angle), score
    return best_angle


def rotate(img: np.ndarray, angle: float) -> np.ndarray:
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    m[0, 2] += nw / 2 - w / 2
    m[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(
        img, m, (nw, nh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=255
    )


def detect_orientation(grey: np.ndarray, min_conf: float = 2.0) -> int:
    """Clockwise rotation (0/90/180/270) Tesseract OSD says the page needs.

    Callers that verify the result (e.g. by re-running OCR and comparing
    confidence) can pass a low ``min_conf``.
    """
    import pytesseract

    try:
        osd = pytesseract.image_to_osd(grey, output_type=pytesseract.Output.DICT, config="--psm 0")
    except pytesseract.TesseractError as exc:  # too little text, etc.
        log.debug("OSD failed: %s", exc)
        return 0
    if float(osd.get("orientation_conf", 0)) < min_conf:
        return 0
    return int(osd.get("rotate", 0)) % 360


def apply_rotation(img: np.ndarray, clockwise: int) -> np.ndarray:
    codes = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
    return cv2.rotate(img, codes[clockwise]) if clockwise in codes else img


def normalise_illumination(grey: np.ndarray) -> np.ndarray:
    """Divide by a blurred background estimate to remove shadows and gradients."""
    k = max(31, (min(grey.shape) // 20) | 1)
    background = cv2.morphologyEx(grey, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    norm = cv2.divide(grey, background, scale=255)
    return cv2.normalize(norm, None, 0, 255, cv2.NORM_MINMAX)


def preprocess(
    img: np.ndarray, cfg: IngestConfig, *, is_photo: bool | None = None
) -> PreprocessResult:
    """Run the configured preprocessing chain on an RGB or greyscale page image."""
    grey = to_grey(img)
    res = PreprocessResult(image=grey)

    quad = find_page_quad(grey) if is_photo is not False else None
    if quad is not None:
        grey = warp_page(grey, quad)
        res.cropped = True
        res.steps.append("perspective_crop")

    long_side = max(grey.shape)
    if long_side > cfg.max_image_side_px:
        f = cfg.max_image_side_px / long_side
        grey = cv2.resize(grey, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        res.steps.append(f"downscale x{f:.2f}")
    if grey.shape[1] < TARGET_MIN_WIDTH and grey.shape[1] < grey.shape[0] * 1.5:
        f = min(2.5, TARGET_MIN_WIDTH / grey.shape[1])
        grey = cv2.resize(grey, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
        res.steps.append(f"upscale x{f:.2f}")

    if cfg.correct_rotation:
        rot = detect_orientation(grey)
        if rot:
            grey = apply_rotation(grey, rot)
            res.rotation = rot
            res.steps.append(f"rotate {rot}")

    if cfg.denoise:
        grey = cv2.medianBlur(grey, 3)
        res.steps.append("median_denoise")
    grey = normalise_illumination(grey)
    res.steps.append("illumination")

    if cfg.deskew:
        angle = estimate_skew(grey)
        if abs(angle) >= 0.2:
            grey = rotate(grey, angle)
            res.skew_deg = angle
            res.steps.append(f"deskew {angle:+.1f}")

    if cfg.binarize:
        grey = cv2.adaptiveThreshold(
            grey, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15
        )
        res.steps.append("adaptive_binarise")
    res.image = grey
    return res
