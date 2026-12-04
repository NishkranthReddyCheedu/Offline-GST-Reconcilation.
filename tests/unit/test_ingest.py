import json

import numpy as np
import pytest
from PIL import Image

from gst_recon.core.models import PageText, TextSource
from gst_recon.ingest.gstr2b import Gstr2bFormatError, load_gstr2b, parse_date, parse_gstr2b
from gst_recon.ingest.loader import (
    UnsupportedFileError,
    ingest_file,
    looks_misoriented,
    media_type_of,
)
from tests.fixtures import sample_pdf


class FakeEngine:
    name = "fake"

    def __init__(self):
        self.calls = 0

    def recognize(self, image, page_no=1):
        self.calls += 1
        return PageText(
            page_no=page_no,
            source=TextSource.OCR,
            width=image.shape[1],
            height=image.shape[0],
            words=[],
        )


def test_media_type(tmp_path):
    assert media_type_of(tmp_path / "a.PDF") == "pdf"
    assert media_type_of(tmp_path / "a.jpeg") == "image"
    with pytest.raises(UnsupportedFileError):
        media_type_of(tmp_path / "a.docx")


def test_text_layer_pdf_skips_ocr(tmp_path, settings):
    path, si = sample_pdf(tmp_path)
    engine = FakeEngine()
    doc = ingest_file(path, settings, engine)
    assert engine.calls == 0 and not doc.used_ocr
    words = " ".join(w.text for w in doc.pages[0].text.words)
    assert si.invoice.supplier_gstin in words
    assert doc.pages[0].text.source is TextSource.TEXT_LAYER
    assert len(doc.sha256) == 64


def test_image_goes_through_ocr(tmp_path, settings):
    img = tmp_path / "photo.png"
    Image.fromarray(np.full((400, 300, 3), 255, np.uint8)).save(img)
    engine = FakeEngine()
    s = settings.model_copy(
        update={"ingest": settings.ingest.model_copy(update={"correct_rotation": False})}
    )
    doc = ingest_file(img, s, engine)
    assert engine.calls == 1 and doc.used_ocr and doc.pages[0].image is not None


def test_ocr_without_engine_fails(tmp_path, settings):
    img = tmp_path / "photo.png"
    Image.fromarray(np.full((50, 50, 3), 255, np.uint8)).save(img)
    with pytest.raises(RuntimeError, match="needs OCR"):
        ingest_file(img, settings, None)


def test_looks_misoriented():
    empty = PageText(page_no=1, source=TextSource.OCR, width=1, height=1)
    assert looks_misoriented(empty)


@pytest.mark.tesseract
def test_tesseract_reads_scanned_page(tmp_path, settings):
    """Real OCR on a rasterised, rotated, upside-down render of a synthetic invoice."""
    import cv2

    from gst_recon.ingest.loader import render_pdf_page
    from gst_recon.ocr import get_engine

    path, si = sample_pdf(tmp_path, layout="modern")
    img = render_pdf_page(path, 0, 200)
    img = cv2.rotate(img, cv2.ROTATE_180)
    photo = tmp_path / "upside_down.png"
    Image.fromarray(img).save(photo)
    doc = ingest_file(photo, settings, get_engine(settings.ocr))
    text = " ".join(w.text for w in doc.pages[0].text.words)
    assert "rotate 180" in doc.pages[0].preprocess.steps
    assert si.invoice.invoice_number in text


def _portal(**inv_over):
    inv = {
        "inum": "A/1",
        "dt": "15-07-2024",
        "val": 1180.0,
        "pos": "29",
        "rev": "N",
        "itcavl": "Y",
        "items": [
            {"num": 1, "rt": 18, "txval": 1000, "igst": 0, "cgst": 90, "sgst": 90, "cess": 0}
        ],
    }
    inv.update(inv_over)
    return {
        "data": {
            "gstin": "29ZZAAA0000A1Z0",
            "rtnprd": "072024",
            "docdata": {
                "b2b": [{"ctin": "29zzbbb1111b1z1", "trdnm": "X", "inv": [inv]}],
                "cdnr": [{"ctin": "x", "nt": []}],
            },
        }
    }


def test_parse_gstr2b():
    f = parse_gstr2b(_portal())
    assert f.return_period == "072024" and f.skipped_sections == {"cdnr": 1}
    (inv,) = f.invoices
    assert inv.supplier_gstin == "29ZZBBB1111B1Z1"
    assert str(inv.taxable_value) == "1000.00" and str(inv.cgst) == "90.00"
    assert inv.total_tax == inv.cgst + inv.sgst
    assert inv.itc_available and not inv.reverse_charge


def test_parse_gstr2b_flags_and_errors(tmp_path):
    f = parse_gstr2b(_portal(itcavl="N", rev="Y", pos=7))
    assert not f.invoices[0].itc_available and f.invoices[0].reverse_charge
    assert f.invoices[0].place_of_supply == "07"
    with pytest.raises(Gstr2bFormatError):
        parse_gstr2b({"data": {}})
    with pytest.raises(Gstr2bFormatError):
        parse_date("2024/07/15")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    with pytest.raises(Gstr2bFormatError):
        load_gstr2b(bad)
    good = tmp_path / "good.json"
    good.write_text(json.dumps(_portal()))
    assert len(load_gstr2b(good).sha256) == 64


def test_synthetic_2b_round_trips(settings, tmp_path):
    """The generator's JSON parses back to the same numbers."""
    import datetime as dt

    from gst_recon.synthetic.generate import plan_dataset
    from gst_recon.synthetic.gstr2b import to_portal_json

    s = settings.model_copy(
        update={"synthetic": settings.synthetic.model_copy(update={"n_invoices": 40})}
    )
    plan = plan_dataset(s)
    portal = to_portal_json(plan["rows"], "29ZZAAA0000A1Z0", "072024", dt.date(2024, 8, 14))
    parsed = parse_gstr2b(json.loads(json.dumps(portal)))
    assert len(parsed.invoices) == len(plan["rows"])
    by_key = {(i.supplier_gstin, i.invoice_number): i for i in parsed.invoices}
    for r in plan["rows"]:
        inv = by_key[(r.ctin, r.inum)]
        assert inv.taxable_value == r.taxable and inv.total_tax == r.tax
        assert inv.invoice_date == r.date
