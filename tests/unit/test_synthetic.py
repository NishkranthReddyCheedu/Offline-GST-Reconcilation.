import datetime as dt
import json
from decimal import Decimal

import pypdfium2 as pdfium
import pytest

from gst_recon.core.models import MatchStatus
from gst_recon.synthetic.entities import SYNTHETIC_PAN_PREFIX
from gst_recon.synthetic.generate import generate_dataset, plan_dataset
from gst_recon.synthetic.gstr2b import reformat_invoice_number
from gst_recon.synthetic.invoices import fiscal_year_short, format_invoice_number
from gst_recon.synthetic.render import format_inr
from gst_recon.validate.gstin import is_valid_gstin, pan_of


def _with(settings, **kw):
    return settings.model_copy(update={"synthetic": settings.synthetic.model_copy(update=kw)})


def test_format_inr():
    assert format_inr(Decimal("1234567.5")) == "12,34,567.50"
    assert format_inr(Decimal("999")) == "999.00"
    assert format_inr(Decimal("-100000")) == "-1,00,000.00"
    assert format_inr(Decimal("12345")) == "12,345.00"


def test_fiscal_year_and_numbers():
    assert fiscal_year_short(dt.date(2024, 7, 1)) == "24-25"
    assert fiscal_year_short(dt.date(2025, 3, 31)) == "24-25"
    assert fiscal_year_short(dt.date(2025, 4, 1)) == "25-26"
    d = dt.date(2024, 7, 9)
    assert format_invoice_number(0, "ABC", 42, d) == "ABC/24-25/0042"
    assert format_invoice_number(1, "ABC", 42, d) == "ABC-00042"
    assert format_invoice_number(2, "ABC", 42, d) == "INV2407042"
    assert format_invoice_number(3, "ABC", 42, d) == "42"
    assert format_invoice_number(4, "ABC", 42, d) == "2024-25/ABC/042"


@pytest.mark.parametrize(
    "inum", ["ABC/24-25/0042", "ABC-00042", "INV2407042", "42", "2024-25/ABC/042"]
)
def test_reformat_changes_number(inum):
    import random

    for seed in range(5):
        assert reformat_invoice_number(inum, random.Random(seed)) != inum


def test_plan_is_deterministic(settings):
    s = _with(settings, n_invoices=60)
    a, b = plan_dataset(s), plan_dataset(s)
    assert [x.invoice for x in a["books"]] == [x.invoice for x in b["books"]]
    assert [r.inum for r in a["rows"]] == [r.inum for r in b["rows"]]
    c = plan_dataset(_with(settings, n_invoices=60, seed=7))
    assert [x.invoice for x in a["books"]] != [x.invoice for x in c["books"]]


def test_plan_invariants(settings):
    s = _with(settings, n_invoices=120)
    plan = plan_dataset(s)
    books, rows, labels = plan["books"], plan["rows"], plan["labels"]
    assert len(books) == 120
    assert {lb.doc_id for lb in labels} == {b.doc_id for b in books}

    period_first = dt.date(2024, 7, 1)
    for b in books:
        inv = b.invoice
        for g in (inv.supplier_gstin, inv.buyer_gstin):
            assert is_valid_gstin(g) and pan_of(g).startswith(SYNTHETIC_PAN_PREFIX)
        assert inv.invoice_date.month == period_first.month
        intra = inv.supplier_gstin[:2] == inv.place_of_supply
        for li in inv.line_items:
            if intra:
                assert li.cgst == li.sgst and li.igst is None
            else:
                assert li.igst is not None and li.cgst is None
            expected = li.taxable_value * li.gst_rate / 100
            line_tax = (li.cgst or 0) + (li.sgst or 0) + (li.igst or 0)
            assert abs(line_tax - expected) <= Decimal("0.02")
        assert inv.taxable_value == sum(li.taxable_value for li in inv.line_items)
        exact = inv.taxable_value + inv.total_tax
        assert inv.total - exact == b.round_off
        assert abs(b.round_off) <= Decimal("0.50")

    rates = s.synthetic.mismatch_rates
    planted = [lb.planted for lb in labels]
    for kind in ("missing_in_2b", "taxable_value_diff", "wrong_gstin", "duplicate_in_books"):
        assert planted.count(kind) == round(rates[kind] * 120)
    n_extra = sum(1 for r in rows if r.planted == "extra_in_2b")
    assert n_extra == round(rates["extra_in_2b"] * 120)
    n_missing = planted.count("missing_in_2b")
    n_dup = planted.count("duplicate_in_books")
    assert len(rows) == 120 - n_dup - n_missing + n_extra


def test_labels_are_consistent(settings):
    plan = plan_dataset(_with(settings, n_invoices=120))
    rows = {r.row_id: r for r in plan["rows"]}
    books = {b.doc_id: b for b in plan["books"]}
    for lb in plan["labels"]:
        inv = books[lb.doc_id].invoice
        if lb.expected_status is MatchStatus.MISSING_IN_2B:
            assert lb.expected_2b_row is None and lb.expected_itc_at_risk == inv.total_tax
        elif lb.expected_status is MatchStatus.DUPLICATE:
            assert lb.duplicate_of in books and books[lb.duplicate_of].invoice == inv
        else:
            row = rows[lb.expected_2b_row]
            if lb.planted == "wrong_gstin":
                assert row.ctin != inv.supplier_gstin
                assert pan_of(row.ctin) == pan_of(inv.supplier_gstin)
                assert is_valid_gstin(row.ctin)
            elif lb.planted == "invoice_number_format":
                assert row.inum != inv.invoice_number and row.ctin == inv.supplier_gstin
            elif lb.planted == "date_diff":
                assert 1 <= abs((row.date - inv.invoice_date).days) <= 3
            elif lb.planted in ("taxable_value_diff", "tax_amount_diff"):
                assert row.tax != inv.total_tax
                assert lb.expected_itc_at_risk == max(Decimal(0), inv.total_tax - row.tax)
            elif lb.planted is None:
                assert row.inum == inv.invoice_number and row.taxable == inv.taxable_value
                assert lb.expected_status is MatchStatus.MATCHED


@pytest.mark.slow
def test_generate_dataset_on_disk(settings, tmp_path):
    s = _with(
        settings, n_invoices=10, capture_mix={"digital_pdf": 1, "scanned_pdf": 1, "phone_photo": 1}
    )
    out = tmp_path / "syn"
    manifest = generate_dataset(s, out_dir=out)
    assert manifest["n_documents"] == 10
    truths = sorted((out / "truth").glob("*.json"))
    assert len(truths) == 10
    for t in truths:
        d = json.loads(t.read_text())
        f = out / d["file"]
        assert f.is_file()
        if d["capture"] == "phone_photo":
            assert f.suffix == ".jpg"
            assert len(d["degrade"]) == 1
            continue
        pdf = pdfium.PdfDocument(str(f))
        text = pdf[0].get_textpage().get_text_range()
        pdf.close()
        if d["capture"] == "digital_pdf":
            assert d["invoice"]["invoice_number"] in text
            assert d["degrade"] is None
        else:
            assert text.strip() == ""  # scans have no text layer
            assert len(d["degrade"]) == d["pages"]  # params recorded for every page
    portal = json.loads((out / "gstr2b.json").read_text())
    b2b = portal["data"]["docdata"]["b2b"]
    assert all({"ctin", "inv"} <= set(s_) for s_ in b2b)
    first = b2b[0]["inv"][0]
    assert {"inum", "dt", "val", "pos", "rev", "itcavl", "items"} <= set(first)
    assert {"rt", "txval", "igst", "cgst", "sgst", "cess"} <= set(first["items"][0])

    # Same seed -> identical ground truth; and refuse to delete a foreign directory.
    before = {t.name: t.read_text() for t in truths}
    generate_dataset(s, out_dir=out)
    assert before == {t.name: t.read_text() for t in sorted((out / "truth").glob("*.json"))}
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    (foreign / "keep.txt").write_text("x")
    with pytest.raises(FileExistsError):
        generate_dataset(s, out_dir=foreign)
    assert (foreign / "keep.txt").exists()
