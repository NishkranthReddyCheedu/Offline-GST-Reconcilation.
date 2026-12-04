"""Combine LLM and regex proposals into one invoice with per-field confidence.

Decision rules (deterministic):
* both sources agree               -> take it, agreement = 1.0
* only one source has a value      -> take it, agreement = 0.5
* sources disagree                 -> pick by evidence, agreement = 0.0
    - GSTIN: the checksum-valid one (repairing OCR confusions)
    - amounts: the one that makes taxable + taxes = total hold
    - text: the one that appears verbatim in the document text
Confidence = w_ocr * ocr + w_agreement * agreement + w_validation * validation,
weights from `extract.confidence_weights`. When no validation rule applies to a
field, the other two terms are re-weighted to sum to 1.
"""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass
from decimal import Decimal
from difflib import SequenceMatcher
from itertools import product
from typing import Any

from gst_recon.core.config import Settings
from gst_recon.core.models import (
    INVOICE_FIELDS,
    FieldEvidence,
    FieldSource,
    Invoice,
    LineItem,
    PageText,
    TextSource,
    to_money,
)
from gst_recon.extract.regex import RegexFields, parse_date
from gst_recon.extract.schema import LlmInvoice
from gst_recon.validate import rules
from gst_recon.validate.gstin import is_valid_gstin, normalize_gstin, repair_gstin
from gst_recon.validate.states import state_code_from_text

AMOUNT_FIELDS = ("taxable_value", "cgst", "sgst", "igst", "cess", "total")
ROUND_TOLERANCE = Decimal("1.00")


def squash(text: str) -> str:
    return re.sub(r"[\s,]", "", text).upper()


def _alnum(text: str) -> str:
    return re.sub(r"[^0-9A-Za-z]", "", text).upper()


# ---------------------------------------------------------------- normalising LLM values


def _llm_amount(v: float | None) -> Decimal | None:
    if v is None:
        return None
    try:
        return to_money(v)
    except ValueError:
        return None


def _llm_gstin(v: str | None) -> str | None:
    """A model-read GSTIN counts only if it passes the check digit (after OCR repair).
    The model cannot verify a checksum, so an invalid one is treated as not found."""
    if not v:
        return None
    g = normalize_gstin(v)
    return g if is_valid_gstin(g) else repair_gstin(g)


TAX_ONLY_FIELDS = ("cgst", "sgst", "igst", "cess")


def normalise_llm(llm: LlmInvoice) -> dict[str, Any]:
    return {
        "supplier_name": (llm.supplier_name or "").strip() or None,
        "supplier_gstin": _llm_gstin(llm.supplier_gstin),
        "buyer_gstin": _llm_gstin(llm.buyer_gstin),
        "invoice_number": (llm.invoice_number or "").strip() or None,
        "invoice_date": parse_date(llm.invoice_date) if llm.invoice_date else None,
        "place_of_supply": state_code_from_text(llm.place_of_supply),
        **{f: _llm_amount(getattr(llm, f)) for f in AMOUNT_FIELDS},
        # The model writes 0 for a tax the invoice does not charge; that is "absent".
        **{f: _llm_amount(getattr(llm, f)) or None for f in TAX_ONLY_FIELDS},
    }


def llm_line_items(llm: LlmInvoice) -> list[LineItem]:
    items = []
    for li in llm.line_items:
        try:
            items.append(
                LineItem(
                    description=li.description,
                    hsn_sac=(li.hsn_sac or "").strip() or None,
                    quantity=Decimal(str(li.qty)) if li.qty is not None else None,
                    rate=_llm_amount(li.rate),
                    taxable_value=_llm_amount(li.taxable_value),
                    gst_rate=Decimal(str(li.gst_rate)) if li.gst_rate is not None else None,
                )
            )
        except (ValueError, ArithmeticError):
            continue
    return items


# ---------------------------------------------------------------- comparing


def same(field: str, a: Any, b: Any) -> bool:
    if a is None or b is None:
        return False
    if field == "supplier_name":
        return SequenceMatcher(None, a.lower(), b.lower()).ratio() >= 0.9
    if field == "invoice_number":
        return squash(a) == squash(b)
    if field in AMOUNT_FIELDS:
        return abs(a - b) <= Decimal("0.01")
    return bool(a == b)


def _in_text(value: Any, text_squashed: str) -> bool:
    return value is not None and squash(str(value)) in text_squashed


def arithmetic_residual(vals: dict[str, Decimal | None]) -> Decimal | None:
    """|taxable + taxes - total|, or None when taxable/total are missing."""
    if vals.get("taxable_value") is None or vals.get("total") is None:
        return None
    taxes = sum((vals.get(k) or Decimal(0) for k in ("cgst", "sgst", "igst", "cess")), Decimal(0))
    return abs(vals["taxable_value"] + taxes - vals["total"])  # type: ignore[operator]


@dataclass
class Choice:
    value: Any
    source: FieldSource
    agreement: float
    notes: list[str]


def choose(
    field: str, llm_v: Any, rx_v: Any, text_sq: str, business_gstin: str | None = None
) -> Choice:
    if llm_v is None and rx_v is None:
        return Choice(None, FieldSource.LLM, 0.0, ["not found"])
    if rx_v is None:
        return Choice(llm_v, FieldSource.LLM, 0.5, ["regex found nothing"])
    if llm_v is None:
        return Choice(rx_v, FieldSource.REGEX, 0.5, ["LLM returned null"])
    if same(field, llm_v, rx_v):
        return Choice(llm_v, FieldSource.LLM, 1.0, [])
    note = [f"LLM {llm_v!s} vs regex {rx_v!s}"]
    if field in ("supplier_gstin", "buyer_gstin"):
        lv, rv = is_valid_gstin(llm_v), is_valid_gstin(rx_v)
        if lv and not rv:
            return Choice(llm_v, FieldSource.LLM, 0.0, note)
        if business_gstin:
            # The buyer is you; the supplier is anyone else. The model sometimes swaps them.
            want_business = field == "buyer_gstin"
            if (llm_v == business_gstin) != want_business:
                return Choice(rx_v, FieldSource.REGEX, 0.0, [*note, "LLM value fails buyer rule"])
        # Both valid (or both invalid): the label-anchored regex read wins.
        return Choice(rx_v, FieldSource.REGEX, 0.0, note)
    if field == "invoice_date":
        return Choice(rx_v, FieldSource.REGEX, 0.0, note)  # printed text, parsed day-first
    if _in_text(llm_v, text_sq) or not _in_text(rx_v, text_sq):
        return Choice(llm_v, FieldSource.LLM, 0.0, note)
    return Choice(rx_v, FieldSource.REGEX, 0.0, note)


def resolve_amounts(llm_vals: dict[str, Any], rx: RegexFields, choices: dict[str, Choice]) -> None:
    """For disputed amounts, pick the combination that best satisfies the arithmetic."""
    disputed = [
        f
        for f in AMOUNT_FIELDS
        if choices[f].agreement == 0.0 and llm_vals[f] is not None and getattr(rx, f) is not None
    ]
    if not disputed:
        return
    best: tuple[Decimal, tuple[str, ...]] | None = None
    for combo in product(("llm", "regex"), repeat=len(disputed)):
        vals = {f: choices[f].value for f in AMOUNT_FIELDS}
        for f, src in zip(disputed, combo, strict=True):
            vals[f] = llm_vals[f] if src == "llm" else getattr(rx, f)
        res = arithmetic_residual(vals)
        if res is not None and (best is None or res < best[0]):
            best = (res, combo)
    if best is None:
        return
    for f, src in zip(disputed, best[1], strict=True):
        ch = choices[f]
        ch.value = llm_vals[f] if src == "llm" else getattr(rx, f)
        ch.source = FieldSource.LLM if src == "llm" else FieldSource.REGEX
        ch.notes.append(f"chosen {src} by arithmetic (residual {best[0]})")


def lines_sum(lines: list[LineItem]) -> Decimal | None:
    if not lines or any(li.taxable_value is None for li in lines):
        return None
    return sum((li.taxable_value for li in lines), Decimal("0.00"))  # type: ignore[misc]


def choose_lines(
    llm_lines: list[LineItem], table_lines: list[LineItem], taxable: Decimal | None
) -> list[LineItem]:
    """Prefer the set of rows whose amounts add up to the invoice taxable value."""

    def fits(lines: list[LineItem]) -> bool:
        total = lines_sum(lines)
        return taxable is not None and total is not None and abs(total - taxable) <= ROUND_TOLERANCE

    for lines in (table_lines, llm_lines):
        if fits(lines) and all(li.gst_rate is not None for li in lines):
            return lines
    for lines in (table_lines, llm_lines):
        if fits(lines):
            return lines
    return llm_lines or table_lines


# ---------------------------------------------------------------- OCR evidence


def field_ocr_confidence(value: Any, pages: list[PageText]) -> float | None:
    """Mean OCR confidence (0-1) of the words that spell the value; None if not located."""
    if value is None:
        return None
    if all(p.source is TextSource.TEXT_LAYER for p in pages):
        return 1.0
    target = _alnum(value.strftime("%d%m%Y") if isinstance(value, dt.date) else str(value))
    if len(target) < 2:
        return None
    hits = []
    for p in pages:
        for w in p.words:
            ws = _alnum(w.text)
            if len(ws) >= 2 and ws in target:
                hits.append(w.confidence)
    return (sum(hits) / len(hits) / 100) if hits else None


def page_confidence(pages: list[PageText]) -> float:
    words = [w.confidence for p in pages for w in p.words]
    return (sum(words) / len(words) / 100) if words else 0.0


def merge(
    llm: LlmInvoice | None,
    rx: RegexFields,
    pages: list[PageText],
    text: str,
    settings: Settings,
    validity: dict[str, bool | None] | None = None,
    table_lines: list[LineItem] | None = None,
    consistent: bool = False,
) -> tuple[Invoice, dict[str, FieldEvidence]]:
    """`consistent`: the rules-only result passed every cross-check, which
    corroborates single-source fields (only applies when `llm` is None)."""
    text_sq = squash(text)
    llm_vals = normalise_llm(llm) if llm else dict.fromkeys(INVOICE_FIELDS)
    business = settings.business.gstin
    choices = {
        f: choose(f, llm_vals.get(f), getattr(rx, f), text_sq, business) for f in INVOICE_FIELDS
    }
    if llm is not None:
        for f in ("supplier_gstin", "buyer_gstin"):
            raw = getattr(llm, f)
            if raw and llm_vals[f] is None:
                choices[f].notes.append(f"LLM read {raw!r}: fails the GSTIN check digit")
    resolve_amounts(llm_vals, rx, choices)
    if llm is None and consistent:
        boost = settings.extract.consistent_single_source_agreement
        for c in choices.values():
            if c.value is not None and c.agreement == 0.5:
                c.agreement = boost
                c.notes = ["rules only; invoice passes all consistency checks"]

    inv = Invoice(
        **{f: c.value for f, c in choices.items()},
        line_items=choose_lines(
            llm_line_items(llm) if llm else [], table_lines or [], choices["taxable_value"].value
        ),
    )
    if validity is None:
        validity = rules.field_validity(inv, rules.validate_invoice(inv, settings))
    checks = validity
    w = settings.extract.confidence_weights
    fallback_ocr = page_confidence(pages)
    evidence: dict[str, FieldEvidence] = {}
    for f, c in choices.items():
        if c.value is None:
            evidence[f] = FieldEvidence(field=f, confidence=0.0, source=c.source, notes=c.notes)
            continue
        ocr = field_ocr_confidence(c.value, pages)
        ocr_used = ocr if ocr is not None else fallback_ocr
        ok = checks.get(f)
        if ok is None:  # no rule applies: weigh only the evidence we have
            conf = (w.ocr * ocr_used + w.agreement * c.agreement) / (w.ocr + w.agreement)
        else:
            conf = w.ocr * ocr_used + w.agreement * c.agreement + w.validation * float(ok)
        evidence[f] = FieldEvidence(
            field=f,
            confidence=round(min(1.0, max(0.0, conf)), 4),
            source=c.source,
            ocr_confidence=round(ocr_used, 4),
            regex_agrees=None if 0 < c.agreement < 1 else c.agreement == 1.0,
            validation_ok=ok,
            notes=c.notes,
        )
    return inv, evidence
