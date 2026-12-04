"""Candidate-pair features for the ML matcher (book invoice vs GSTR-2B row)."""

from __future__ import annotations

from decimal import Decimal

from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

from gst_recon.core.models import Gstr2bInvoice, Invoice
from gst_recon.match.normalize import (
    digits_of,
    normalize_invoice_number,
    normalize_name,
    ocr_fold,
)

FEATURE_NAMES: tuple[str, ...] = (
    "gstin_equal",
    "gstin_edit_distance",
    "same_pan",
    "same_state",
    "inv_raw_equal",
    "inv_norm_equal",
    "inv_ratio",
    "inv_partial_ratio",
    "inv_digits_equal",
    "inv_ocr_folded_equal",
    "date_delta_days",
    "date_missing",
    "taxable_rel_diff",
    "tax_rel_diff",
    "total_rel_diff",
    "taxable_abs_diff_log",
    "name_similarity",
)


def _rel(a: Decimal | None, b: Decimal | None) -> float:
    if a is None or b is None:
        return 1.0
    denom = max(abs(a), abs(b), Decimal(1))
    return float(min(Decimal(1), abs(a - b) / denom))


def _log_abs(a: Decimal | None, b: Decimal | None) -> float:
    import math

    if a is None or b is None:
        return 10.0
    return math.log10(1 + float(abs(a - b)))


def pair_features(book: Invoice, row: Gstr2bInvoice, strip_fy: bool = True) -> list[float]:
    bg = (book.supplier_gstin or "").upper()
    rg = row.supplier_gstin.upper()
    nb = normalize_invoice_number(book.invoice_number, strip_fy, book.invoice_date)
    nr = normalize_invoice_number(row.invoice_number, strip_fy, row.invoice_date)
    if book.invoice_date is None:
        delta, missing = 60.0, 1.0
    else:
        delta, missing = float(min(60, abs((book.invoice_date - row.invoice_date).days))), 0.0
    book_tax = (
        book.total_tax
        if any(v is not None for v in (book.cgst, book.sgst, book.igst, book.cess))
        else None
    )
    return [
        float(bg == rg),
        float(Levenshtein.distance(bg, rg)) if bg else 15.0,
        float(len(bg) == 15 and bg[2:12] == rg[2:12]),
        float(bg[:2] == rg[:2]),
        float((book.invoice_number or "").strip().upper() == row.invoice_number.strip().upper()),
        float(bool(nb) and nb == nr),
        fuzz.ratio(nb, nr) / 100 if nb and nr else 0.0,
        fuzz.partial_ratio(nb, nr) / 100 if nb and nr else 0.0,
        float(bool(digits_of(nb)) and digits_of(nb) == digits_of(nr)),
        float(bool(nb) and ocr_fold(nb) == ocr_fold(nr)),
        delta,
        missing,
        _rel(book.taxable_value, row.taxable_value),
        _rel(book_tax, row.total_tax),
        _rel(book.total, row.invoice_value),
        _log_abs(book.taxable_value, row.taxable_value),
        fuzz.token_set_ratio(normalize_name(book.supplier_name), normalize_name(row.supplier_name))
        / 100
        if book.supplier_name and row.supplier_name
        else 0.5,
    ]
