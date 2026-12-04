import cv2
import numpy as np
import pytest

from gst_recon.core.config import load_settings
from gst_recon.ingest.loader import render_pdf_page
from gst_recon.ingest.preprocess import (
    apply_rotation,
    estimate_skew,
    find_page_quad,
    normalise_illumination,
    preprocess,
    rotate,
    to_grey,
    warp_page,
)
from tests.fixtures import sample_pdf


@pytest.fixture(scope="module")
def page(tmp_path_factory):
    path, _ = sample_pdf(tmp_path_factory.mktemp("pp"))
    return to_grey(render_pdf_page(path, 0, 100))


@pytest.mark.parametrize("angle", [-4.0, -1.5, 0.0, 2.0, 5.0])
def test_estimate_skew_recovers_rotation(page, angle):
    h, w = page.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    tilted = cv2.warpAffine(page, m, (w, h), borderValue=255)
    assert estimate_skew(tilted) == pytest.approx(-angle, abs=0.3)
    assert abs(estimate_skew(rotate(tilted, estimate_skew(tilted)))) <= 0.3


def test_find_page_quad_on_dark_background(page):
    h, w = page.shape
    canvas = np.full((h + 200, w + 200), 60, np.uint8)
    canvas[100 : 100 + h, 100 : 100 + w] = page
    quad = find_page_quad(canvas)
    assert quad is not None
    assert quad[0] == pytest.approx([100, 100], abs=8)
    assert quad[2] == pytest.approx([100 + w, 100 + h], abs=8)
    warped = warp_page(canvas, quad)
    assert abs(warped.shape[0] - h) < 15 and abs(warped.shape[1] - w) < 15


def test_no_quad_for_full_frame_scan(page):
    assert find_page_quad(page) is None


def test_apply_rotation_and_grey():
    img = np.zeros((10, 20), np.uint8)
    assert apply_rotation(img, 90).shape == (20, 10)
    assert apply_rotation(img, 180).shape == (10, 20)
    assert apply_rotation(img, 0) is img
    rgb = np.zeros((4, 4, 3), np.uint8)
    rgba = np.zeros((4, 4, 4), np.uint8)
    assert to_grey(rgb).shape == (4, 4) and to_grey(rgba).shape == (4, 4)


def test_illumination_flattens_gradient():
    grad = np.tile(np.linspace(120, 250, 400).astype(np.uint8), (300, 1))
    flat = normalise_illumination(grad)
    assert flat.std() < grad.std()


def test_preprocess_steps_follow_config(page):
    cfg = load_settings().ingest.model_copy(update={"binarize": True, "correct_rotation": False})
    res = preprocess(page, cfg, is_photo=False)
    assert "adaptive_binarise" in res.steps and "median_denoise" in res.steps
    assert set(np.unique(res.image)) <= {0, 255}
    assert res.image.shape[1] >= 1600  # upscaled for OCR
