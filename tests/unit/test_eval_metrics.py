from decimal import Decimal

from gst_recon.core.models import Invoice, LineItem
from gst_recon.eval.metrics import Counts, FieldScores

TRUTH = Invoice(
    invoice_number="A/1",
    total="100.00",
    cgst="9",
    sgst="9",
    line_items=[
        LineItem(taxable_value="50", gst_rate=Decimal("18")),
        LineItem(taxable_value="32", gst_rate=Decimal("18")),
    ],
)


def test_counts_math():
    c = Counts(tp=8, fp=2, fn=2)
    assert c.precision == 0.8 and c.recall == 0.8 and round(c.f1, 3) == 0.8
    assert Counts().f1 == 0.0


def test_perfect_prediction():
    s = FieldScores()
    assert s.add(TRUTH, TRUTH) == []
    assert s.overall.f1 == 1.0 and s.lines.f1 == 1.0 and s.docs_all_correct == 1


def test_wrong_missing_and_extra_fields():
    s = FieldScores()
    pred = TRUTH.model_copy(
        update={
            "invoice_number": "a / 1",
            "total": Decimal("10.00"),
            "cgst": None,
            "igst": Decimal("5.00"),
            "line_items": [TRUTH.line_items[0]],
        }
    )
    wrong = s.add(pred, TRUTH)
    assert set(wrong) == {"total", "cgst", "igst"}  # 'a / 1' equals 'A/1' after squashing
    assert s.per_field["total"].as_dict()["fp"] == 1 and s.per_field["total"].fn == 1
    assert s.per_field["cgst"].fn == 1 and s.per_field["cgst"].fp == 0
    assert s.per_field["igst"].fp == 1 and s.per_field["igst"].fn == 0
    assert (s.lines.tp, s.lines.fp, s.lines.fn) == (1, 0, 1)
    d = s.as_dict()
    assert d["documents"] == 1 and d["documents_all_fields_correct"] == 0
