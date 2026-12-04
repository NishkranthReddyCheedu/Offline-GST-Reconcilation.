import datetime as dt
from decimal import Decimal

import pytest

from gst_recon.core.models import Invoice, LineItem, Severity
from gst_recon.validate.gstin import make_gstin
from gst_recon.validate.rules import field_validity, validate_invoice

KA_SUP = make_gstin("29", "ZZQCD1234E")
DL_SUP = make_gstin("07", "ZZQCD1234E")
BUYER = make_gstin("29", "ZZACX4506H")
TODAY = dt.date(2024, 8, 1)


def intra(**over) -> Invoice:
    base = dict(
        supplier_name="S",
        supplier_gstin=KA_SUP,
        buyer_gstin=BUYER,
        invoice_number="A/1",
        invoice_date=dt.date(2024, 7, 15),
        place_of_supply="29",
        taxable_value="1000.00",
        cgst="90.00",
        sgst="90.00",
        total="1180.00",
        line_items=[
            LineItem(
                description="x",
                quantity=Decimal(10),
                rate="100",
                taxable_value="1000.00",
                gst_rate=Decimal(18),
                cgst="90.00",
                sgst="90.00",
            )
        ],
    )
    base.update(over)
    return Invoice(**base)


def inter(**over) -> Invoice:
    base = dict(
        supplier_gstin=DL_SUP,
        cgst=None,
        sgst=None,
        igst="180.00",
        line_items=[LineItem(taxable_value="1000.00", gst_rate=Decimal(18), igst="180.00")],
    )
    base.update(over)
    return intra(**base)


def codes(inv, settings, **kw):
    return {i.code for i in validate_invoice(inv, settings, today=TODAY, **kw)}


def test_clean_invoices_pass(settings):
    assert codes(intra(), settings) == set()
    assert codes(inter(), settings) == set()


def test_round_off_within_tolerance(settings):
    assert codes(intra(total="1180.49"), settings) == set()
    assert codes(intra(total="1181.50"), settings) == {"totals_mismatch"}


@pytest.mark.parametrize(
    ("over", "expected"),
    [
        ({"supplier_gstin": None}, {"supplier_gstin_missing"}),
        (
            {"supplier_gstin": KA_SUP[:14] + ("0" if KA_SUP[14] != "0" else "1")},
            {"supplier_gstin_invalid"},
        ),
        ({"buyer_gstin": "29ZZACX4506H1Z"}, {"buyer_gstin_invalid"}),
        ({"buyer_gstin": KA_SUP}, {"same_gstin"}),
    ],
)
def test_gstin_rules(settings, over, expected):
    assert expected <= codes(intra(**over), settings)


def test_buyer_must_be_business_when_configured(settings):
    s = settings.model_copy(
        update={
            "business": settings.business.model_copy(
                update={"gstin": make_gstin("29", "ZZOTH0000Q")}
            )
        }
    )
    assert "buyer_not_business" in codes(intra(), s)


def test_intra_state_must_use_cgst_sgst(settings):
    bad = intra(
        cgst=None,
        sgst=None,
        igst="180.00",
        line_items=[LineItem(taxable_value="1000", gst_rate=Decimal(18), igst="180")],
    )
    got = codes(bad, settings)
    assert {"intra_state_has_igst", "intra_state_missing_cgst_sgst"} <= got


def test_cgst_sgst_must_be_equal(settings):
    got = codes(intra(cgst="100.00", sgst="80.00", line_items=[]), settings)
    assert got == {"cgst_sgst_unequal"}


def test_inter_state_must_use_igst(settings):
    bad = inter(
        cgst="90.00",
        sgst="90.00",
        igst=None,
        line_items=[LineItem(taxable_value="1000", gst_rate=Decimal(18))],
    )
    assert "inter_state_has_cgst_sgst" in codes(bad, settings)
    no_tax = inter(
        igst=None,
        total="1000.00",
        line_items=[LineItem(taxable_value="1000", gst_rate=Decimal(18))],
    )
    assert "inter_state_missing_igst" in codes(no_tax, settings)


def test_place_of_supply(settings):
    assert codes(intra(place_of_supply=None), settings) == {"pos_missing"}
    assert codes(intra(place_of_supply="00"), settings) == {"pos_unknown"}
    issues = validate_invoice(intra(place_of_supply=None), settings, today=TODAY)
    assert issues[0].severity is Severity.WARNING


def test_line_rules(settings):
    wrong_tax = intra(
        line_items=[LineItem(taxable_value="1000", gst_rate=Decimal(18), cgst="80", sgst="80")]
    )
    assert "line_tax_mismatch" in codes(wrong_tax, settings)
    short = intra(line_items=[LineItem(taxable_value="900", gst_rate=Decimal(18))])
    assert {"lines_taxable_mismatch", "lines_tax_mismatch"} <= codes(short, settings)
    odd_rate = intra(line_items=[LineItem(taxable_value="1000", gst_rate=Decimal(17))])
    assert "rate_not_allowed" in codes(odd_rate, settings)
    qty = intra(
        line_items=[
            LineItem(quantity=Decimal(3), rate="100", taxable_value="1000", gst_rate=Decimal(18))
        ]
    )
    assert "line_qty_rate_mismatch" in codes(qty, settings)


def test_line_tax_within_tolerance(settings):
    ok = intra(
        line_items=[
            LineItem(taxable_value="1000", gst_rate=Decimal(18), cgst="90.40", sgst="90.40")
        ],
        cgst="90.40",
        sgst="90.40",
        total="1180.80",
    )
    assert codes(ok, settings) == set()


def test_dates_and_missing(settings):
    assert codes(intra(invoice_date=None), settings) == {"date_missing"}
    assert codes(intra(invoice_date=dt.date(2024, 8, 2)), settings) == {"date_in_future"}
    assert "invoice_number_missing" in codes(intra(invoice_number=None), settings)
    assert "total_missing" in codes(intra(total=None), settings)
    assert "taxable_missing" in codes(intra(taxable_value=None, line_items=[]), settings)
    assert "negative_amount" in codes(intra(cess="-1.00", total="1179.00"), settings)


def test_field_validity(settings):
    inv = intra(total="1500.00")
    v = field_validity(inv, validate_invoice(inv, settings, today=TODAY))
    assert v["total"] is False and v["taxable_value"] is False  # totals_mismatch blames all
    assert v["supplier_gstin"] is True
    assert v["igst"] is None  # absent value
    assert "invoice_number" not in v  # no correctness rule for it


def test_all_synthetic_ground_truth_is_valid(settings):
    """The generator and the rules agree: 300 synthetic invoices raise no errors."""
    from gst_recon.synthetic.generate import plan_dataset

    s = settings.model_copy(
        update={"synthetic": settings.synthetic.model_copy(update={"n_invoices": 300})}
    )
    for si in plan_dataset(s)["books"]:
        errors = [
            i
            for i in validate_invoice(si.invoice, s, today=dt.date(2025, 1, 1))
            if i.severity is Severity.ERROR
        ]
        assert errors == [], (si.doc_id, errors)


@pytest.mark.parametrize(
    ("mutation", "code"),
    [
        (lambda i: i.model_copy(update={"total": i.total + 5}), "totals_mismatch"),
        (
            lambda i: i.model_copy(
                update={"taxable_value": i.taxable_value + 100, "total": i.total + 100}
            ),
            "lines_taxable_mismatch",
        ),
        (lambda i: i.model_copy(update={"invoice_date": dt.date(2030, 1, 1)}), "date_in_future"),
        (
            lambda i: i.model_copy(
                update={
                    "supplier_gstin": i.supplier_gstin[:14]
                    + ("0" if i.supplier_gstin[14] != "0" else "1")
                }
            ),
            "supplier_gstin_invalid",
        ),
    ],
)
def test_mutated_ground_truth_is_caught(settings, mutation, code):
    from gst_recon.synthetic.generate import plan_dataset

    s = settings.model_copy(
        update={"synthetic": settings.synthetic.model_copy(update={"n_invoices": 20})}
    )
    inv = plan_dataset(s)["books"][0].invoice
    got = {i.code for i in validate_invoice(mutation(inv), s, today=dt.date(2025, 1, 1))}
    assert code in got


def test_incomplete_or_negative_lines(settings):
    partial = intra(line_items=[LineItem(taxable_value="1000", gst_rate=None)])
    assert codes(partial, settings) == set()  # cannot check sums without every rate
    neg = intra(line_items=[LineItem(taxable_value="-5", gst_rate=Decimal(18))])
    assert "negative_amount" in codes(neg, settings)
