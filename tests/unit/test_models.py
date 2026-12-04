import datetime as dt
from decimal import Decimal

import pytest
from pydantic import ValidationError

from gst_recon.core.models import (
    ExtractionResult,
    Invoice,
    LineItem,
    MatchStatus,
    PageText,
    Severity,
    TextSource,
    ValidationIssue,
    money_to_paise,
    paise_to_money,
    to_money,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (100, "100.00"),
        ("1,23,456.789", "123456.79"),  # Indian digit grouping
        (0.1 + 0.2, "0.30"),
        (2.675, "2.68"),  # float repr, half-up (binary float would give 2.67)
        (Decimal("0.005"), "0.01"),
        (" 42 ", "42.00"),
    ],
)
def test_to_money(raw, expected):
    assert to_money(raw) == Decimal(expected)


@pytest.mark.parametrize("raw", ["abc", float("nan"), float("inf"), True, [1]])
def test_to_money_rejects(raw):
    with pytest.raises(ValueError):
        to_money(raw)


def test_paise_round_trip():
    for v in ["0.00", "0.01", "99999999.99", "-12.34"]:
        assert paise_to_money(money_to_paise(Decimal(v))) == Decimal(v)


def test_invoice_money_fields_validate_and_allow_none():
    inv = Invoice(taxable_value="1,000", cgst=90, sgst=90.0, igst=None)
    assert inv.taxable_value == Decimal("1000.00")
    assert inv.total_tax == Decimal("180.00")
    with pytest.raises(ValidationError):
        Invoice(total="twelve")
    with pytest.raises(ValidationError):
        Invoice(unknown_field=1)


def test_invoice_json_round_trip():
    inv = Invoice(
        invoice_number="INV/24-25/001",
        invoice_date=dt.date(2024, 7, 1),
        line_items=[LineItem(description="x", taxable_value=10, gst_rate=Decimal("18"))],
        total="11.80",
    )
    again = Invoice.model_validate_json(inv.model_dump_json())
    assert again == inv
    assert '"total":"11.80"' in inv.model_dump_json()


def test_needs_review_only_on_errors():
    inv = Invoice()
    warn = ValidationIssue(code="w", message="m", severity=Severity.WARNING)
    err = ValidationIssue(code="e", message="m")
    assert not ExtractionResult(invoice=inv, issues=[warn]).needs_review
    assert ExtractionResult(invoice=inv, issues=[warn, err]).needs_review


def test_page_text_and_enums():
    p = PageText(page_no=1, source=TextSource.OCR, width=10, height=10)
    assert p.text == ""
    assert MatchStatus("missing_in_2b") is MatchStatus.MISSING_IN_2B
    assert {s.value for s in MatchStatus} == {
        "matched",
        "matched_with_differences",
        "missing_in_2b",
        "in_2b_not_in_books",
        "wrong_gstin",
        "duplicate",
    }
