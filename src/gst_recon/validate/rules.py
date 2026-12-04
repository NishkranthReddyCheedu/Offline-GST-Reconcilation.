"""Deterministic invoice validation. The LLM never decides any of this.

Rules (tolerances from `validate` in the config):

* GSTINs: present, 15-character format, mod-36 check digit, known state code;
  supplier and buyer differ; buyer matches `business.gstin` when configured.
* Tax type: supplier state (GSTIN digits 1-2) equal to the place of supply means
  an intra-state supply, charged as CGST + SGST in equal halves with no IGST;
  otherwise IGST only. (Simplified: SEZ, export, deemed-export and
  bill-to-ship-to cases are out of scope; see README limitations.)
* Lines: rate in the allowed list; line tax = rate x taxable value within
  `line_tax_tolerance_rupees`; line taxable values add up to the invoice
  taxable value; rate x taxable summed over lines matches the invoice tax.
* Totals: taxable + CGST + SGST + IGST + cess = total within
  `total_tolerance_rupees` (absorbs round-off).
* Dates: present, a real date, not after today (+ `max_future_days`).
"""

from __future__ import annotations

import datetime as dt
from decimal import Decimal

from gst_recon.core.config import Settings
from gst_recon.core.models import Invoice, LineItem, Severity, ValidationIssue
from gst_recon.validate.gstin import gstin_errors, state_of
from gst_recon.validate.states import STATE_CODES

ZERO = Decimal("0.00")
TAX_FIELDS = ("cgst", "sgst", "igst", "cess")
AMOUNT_FIELDS = ("taxable_value", *TAX_FIELDS, "total")

# Which fields an issue code casts doubt on (used for per-field confidence).
CODE_FIELDS: dict[str, tuple[str, ...]] = {
    "totals_mismatch": AMOUNT_FIELDS,
    "lines_taxable_mismatch": ("taxable_value",),
    "lines_tax_mismatch": ("cgst", "sgst", "igst"),
    "intra_state_has_igst": ("igst", "place_of_supply"),
    "intra_state_missing_cgst_sgst": ("cgst", "sgst", "place_of_supply"),
    "cgst_sgst_unequal": ("cgst", "sgst"),
    "inter_state_has_cgst_sgst": ("cgst", "sgst", "place_of_supply"),
    "inter_state_missing_igst": ("igst", "place_of_supply"),
}

# Which fields the rule set checks at all (a field with no error among these passed).
# (Invoice number and supplier name have no correctness rule: presence is not proof.)
CHECKED_FIELDS = (
    "supplier_gstin",
    "buyer_gstin",
    "invoice_date",
    "place_of_supply",
    *AMOUNT_FIELDS,
)


def _d(value: float) -> Decimal:
    return Decimal(str(value))


def _nz(v: Decimal | None) -> Decimal:
    return v if v is not None else ZERO


def _err(
    code: str,
    msg: str,
    field: str | None = None,
    line: int | None = None,
    severity: Severity = Severity.ERROR,
) -> ValidationIssue:
    return ValidationIssue(code=code, message=msg, field=field, line_no=line, severity=severity)


def check_gstins(inv: Invoice, business_gstin: str | None) -> list[ValidationIssue]:
    issues = []
    for field in ("supplier_gstin", "buyer_gstin"):
        value = getattr(inv, field)
        label = field.split("_")[0]
        if not value:
            issues.append(_err(f"{label}_gstin_missing", f"{label} GSTIN is missing", field))
            continue
        for problem in gstin_errors(value):
            issues.append(_err(f"{label}_gstin_invalid", f"{label} GSTIN: {problem}", field))
    if inv.supplier_gstin and inv.supplier_gstin == inv.buyer_gstin:
        issues.append(_err("same_gstin", "supplier and buyer GSTIN are the same", "supplier_gstin"))
    if business_gstin and inv.buyer_gstin and inv.buyer_gstin != business_gstin:
        issues.append(
            _err(
                "buyer_not_business",
                f"invoice is addressed to {inv.buyer_gstin}, not your GSTIN "
                f"{business_gstin}: ITC may not be available to you",
                "buyer_gstin",
            )
        )
    return issues


def check_tax_type(inv: Invoice, tol: Decimal) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    pos = inv.place_of_supply
    if not pos:
        return [
            _err(
                "pos_missing",
                "place of supply is missing",
                "place_of_supply",
                severity=Severity.WARNING,
            )
        ]
    if pos not in STATE_CODES:
        return [_err("pos_unknown", f"unknown place-of-supply state code {pos}", "place_of_supply")]
    if not inv.supplier_gstin or gstin_errors(inv.supplier_gstin):
        return issues  # cannot tell intra/inter without a valid supplier state
    cgst, sgst, igst = _nz(inv.cgst), _nz(inv.sgst), _nz(inv.igst)
    taxed = cgst + sgst + igst > 0
    if state_of(inv.supplier_gstin) == pos:
        if igst > 0:
            issues.append(
                _err(
                    "intra_state_has_igst",
                    "intra-state supply (supplier state = place of supply) should not charge IGST",
                    "igst",
                )
            )
        if taxed and (cgst == 0 or sgst == 0):
            issues.append(
                _err(
                    "intra_state_missing_cgst_sgst",
                    "intra-state supply should charge CGST and SGST",
                    "cgst",
                )
            )
        if abs(cgst - sgst) > tol:
            issues.append(
                _err(
                    "cgst_sgst_unequal",
                    f"CGST {cgst} and SGST {sgst} should be equal halves",
                    "sgst",
                )
            )
    else:
        if cgst > 0 or sgst > 0:
            issues.append(
                _err(
                    "inter_state_has_cgst_sgst",
                    "inter-state supply should charge IGST, not CGST/SGST",
                    "cgst",
                )
            )
        if (
            taxed is False
            and inv.taxable_value
            and any((li.gst_rate or 0) > 0 for li in inv.line_items)
        ):
            issues.append(
                _err(
                    "inter_state_missing_igst",
                    "inter-state supply with taxable lines but no IGST",
                    "igst",
                )
            )
    return issues


def _line_tax(li: LineItem) -> Decimal | None:
    parts = [li.cgst, li.sgst, li.igst]
    return (
        sum((p for p in parts if p is not None), ZERO)
        if any(p is not None for p in parts)
        else None
    )


def check_lines(inv: Invoice, settings: Settings) -> list[ValidationIssue]:
    cfg = settings.validate_
    line_tol = _d(cfg.line_tax_tolerance_rupees)
    total_tol = _d(cfg.total_tolerance_rupees)
    allowed = {_d(r) for r in cfg.allowed_gst_rates}
    issues = []
    expected_tax = ZERO
    complete = bool(inv.line_items)
    for n, li in enumerate(inv.line_items, start=1):
        if li.taxable_value is None or li.gst_rate is None:
            complete = False
            continue
        if li.taxable_value < 0:
            issues.append(
                _err("negative_amount", "line taxable value is negative", "taxable_value", n)
            )
        if li.gst_rate not in allowed:
            issues.append(
                _err(
                    "rate_not_allowed",
                    f"GST rate {li.gst_rate}% is not in the allowed list",
                    None,
                    n,
                    Severity.WARNING,
                )
            )
        tax = li.taxable_value * li.gst_rate / 100
        expected_tax += tax
        printed = _line_tax(li)
        if printed is not None and abs(printed - tax) > line_tol:
            issues.append(
                _err(
                    "line_tax_mismatch",
                    f"line {n}: tax {printed} != {li.gst_rate}% of {li.taxable_value} ({tax:.2f})",
                    None,
                    n,
                )
            )
        qty_tol = max(line_tol, li.taxable_value * Decimal("0.001"))
        if (
            li.quantity is not None
            and li.rate is not None
            and abs(li.quantity * li.rate - li.taxable_value) > qty_tol
        ):
            issues.append(
                _err(
                    "line_qty_rate_mismatch",
                    f"line {n}: qty x rate != taxable value",
                    None,
                    n,
                    Severity.WARNING,
                )
            )
    if complete and inv.taxable_value is not None:
        lines_total = sum((li.taxable_value for li in inv.line_items), ZERO)  # type: ignore[misc]
        if abs(lines_total - inv.taxable_value) > total_tol:
            issues.append(
                _err(
                    "lines_taxable_mismatch",
                    f"line items add up to {lines_total}, invoice taxable value "
                    f"is {inv.taxable_value}",
                    "taxable_value",
                )
            )
        invoice_tax = _nz(inv.cgst) + _nz(inv.sgst) + _nz(inv.igst)
        tol = total_tol + Decimal("0.01") * len(inv.line_items)
        if abs(expected_tax - invoice_tax) > tol:
            issues.append(
                _err(
                    "lines_tax_mismatch",
                    f"rate x taxable over lines is {expected_tax:.2f}, invoice "
                    f"GST is {invoice_tax}",
                    "cgst",
                )
            )
    return issues


def check_totals(inv: Invoice, tol: Decimal) -> list[ValidationIssue]:
    issues = []
    for f in AMOUNT_FIELDS:
        v = getattr(inv, f)
        if v is not None and v < 0:
            issues.append(_err("negative_amount", f"{f} is negative", f))
    if inv.total is None:
        issues.append(_err("total_missing", "invoice total is missing", "total"))
        return issues
    if inv.taxable_value is None:
        issues.append(_err("taxable_missing", "taxable value is missing", "taxable_value"))
        return issues
    computed = inv.taxable_value + sum((_nz(getattr(inv, f)) for f in TAX_FIELDS), ZERO)
    if abs(computed - inv.total) > tol:
        issues.append(
            _err(
                "totals_mismatch",
                f"taxable + taxes = {computed}, but total is {inv.total}",
                "total",
            )
        )
    return issues


def check_date(inv: Invoice, today: dt.date, max_future_days: int) -> list[ValidationIssue]:
    if inv.invoice_date is None:
        return [_err("date_missing", "invoice date is missing or unreadable", "invoice_date")]
    if inv.invoice_date > today + dt.timedelta(days=max_future_days):
        return [
            _err(
                "date_in_future",
                f"invoice date {inv.invoice_date} is in the future",
                "invoice_date",
            )
        ]
    return []


def validate_invoice(
    inv: Invoice, settings: Settings, today: dt.date | None = None
) -> list[ValidationIssue]:
    cfg = settings.validate_
    today = today or dt.date.today()
    issues: list[ValidationIssue] = []
    if not inv.invoice_number:
        issues.append(_err("invoice_number_missing", "invoice number is missing", "invoice_number"))
    issues += check_gstins(inv, settings.business.gstin)
    issues += check_tax_type(inv, _d(cfg.line_tax_tolerance_rupees))
    issues += check_lines(inv, settings)
    issues += check_totals(inv, _d(cfg.total_tolerance_rupees))
    issues += check_date(inv, today, cfg.max_future_days)
    return issues


def field_validity(inv: Invoice, issues: list[ValidationIssue]) -> dict[str, bool | None]:
    """Per header field: False if an error points at it, True if checked and clean,
    None if no rule covers it (or its value is absent)."""
    bad: set[str] = set()
    for i in issues:
        if i.severity is not Severity.ERROR:
            continue
        bad.update(CODE_FIELDS.get(i.code, ()))
        if i.field and i.line_no is None:
            bad.add(i.field)
    out: dict[str, bool | None] = {}
    for f in CHECKED_FIELDS:
        if getattr(inv, f) is None:
            out[f] = None
        else:
            out[f] = f not in bad
    return out
