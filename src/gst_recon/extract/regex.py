"""Deterministic extractors: GSTINs, invoice number, date, place of supply, amounts.

These run on the reading-order text and serve as an independent cross-check
on the LLM. Disagreement lowers confidence; a checksum-valid GSTIN or an
arithmetically consistent amount can override the LLM.
"""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation

from gst_recon.core.models import to_money
from gst_recon.validate.gstin import is_valid_gstin, normalize_gstin, repair_gstin
from gst_recon.validate.states import state_code_from_text

# 15 characters of GSTIN-ish material, allowing OCR to put spaces inside.
_GSTIN_LOOSE = re.compile(
    r"(?<![A-Z0-9])([0-9OIlSZB]{2}(?:\s?[A-Z0-9]){13})(?![A-Z0-9])", re.IGNORECASE
)
_AMOUNT = re.compile(
    r"(?<![\d.])-?\d{1,3}(?:,\d{2,3})*(?:\.\d{1,2})?(?![\d])|"
    r"(?<![\d.,])-?\d+\.\d{2}(?!\d)"
)
_BUYER_HINT = re.compile(
    r"bill(ed)?\s*to|buyer|receiver|consignee|ship\s*to|customer", re.IGNORECASE
)

MONTHS = {
    m: i
    for i, m in enumerate(
        ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1
    )
}


@dataclass
class RegexFields:
    supplier_name: str | None = None
    supplier_gstin: str | None = None
    buyer_gstin: str | None = None
    invoice_number: str | None = None
    invoice_date: dt.date | None = None
    place_of_supply: str | None = None
    taxable_value: Decimal | None = None
    cgst: Decimal | None = None
    sgst: Decimal | None = None
    igst: Decimal | None = None
    cess: Decimal | None = None
    total: Decimal | None = None
    all_gstins: list[str] = field(default_factory=list)


# ---------------------------------------------------------------- primitives


def parse_amount(text: str) -> Decimal | None:
    """'1,23,456.78' -> Decimal('123456.78'); None if not a number."""
    cleaned = text.replace(",", "").replace(" ", "").strip()
    cleaned = cleaned.removeprefix("Rs.").removeprefix("INR").removeprefix("₹")
    try:
        return to_money(Decimal(cleaned))
    except (InvalidOperation, ValueError):
        return None


def amounts_in(line: str) -> list[Decimal]:
    out = []
    for m in _AMOUNT.finditer(line):
        v = parse_amount(m.group(0))
        if v is not None:
            out.append(v)
    return out


def parse_date(text: str) -> dt.date | None:
    """Parse the date formats seen on Indian invoices; day-first by convention."""
    t = text.strip().rstrip(".,")
    patterns = [
        (r"(\d{4})-(\d{1,2})-(\d{1,2})", ("y", "m", "d")),
        (r"(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{4})", ("d", "m", "y")),
        (r"(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{2})(?!\d)", ("d", "m", "yy")),
        (r"(\d{1,2})[\s\-/]*([A-Za-z]{3,9})[\s\-/,]*(\d{4})", ("d", "mon", "y")),
        (r"([A-Za-z]{3,9})\s+(\d{1,2}),?\s+(\d{4})", ("mon", "d", "y")),
    ]
    for pattern, order in patterns:
        m = re.search(pattern, t)
        if not m:
            continue
        parts = dict(zip(order, m.groups(), strict=True))
        try:
            if "mon" in parts:
                month = MONTHS.get(parts["mon"][:3].lower())
                if month is None:
                    continue
            else:
                month = int(parts["m"])
            year = int(parts["y"]) if "y" in parts else 2000 + int(parts["yy"])
            return dt.date(year, month, int(parts["d"]))
        except ValueError:
            continue
    return None


def find_gstins(text: str) -> list[str]:
    """All checksum-valid GSTINs in order of appearance (OCR errors repaired)."""
    found: list[str] = []
    for m in _GSTIN_LOOSE.finditer(text):
        cand = normalize_gstin(m.group(1))
        g = cand if is_valid_gstin(cand) else repair_gstin(cand)
        if g and g not in found:
            found.append(g)
    return found


def _after_label(lines: list[str], label: re.Pattern[str]) -> str | None:
    """Text following a label on the same line (up to a column gap)."""
    for line in lines:
        m = label.search(line)
        if m:
            rest = line[m.end() :].strip(" :#.-\t")
            rest = re.split(r"\s{3,}", rest)[0].strip()
            if rest:
                return rest
    return None


_INV_NO = re.compile(
    r"\b(?:invoice|inv|bill)\.?\s*(?:no|number|#)\.?\s*[:#]?|invoice\s*#", re.IGNORECASE
)
_DATE_LABEL = re.compile(
    r"\b(?:invoice\s*date|inv\.?\s*date|dated|date|dt)\b\s*[:.]?", re.IGNORECASE
)
_POS = re.compile(r"\b(?:place\s*of\s*supply|pos)\b\s*[:.]?", re.IGNORECASE)


def find_invoice_number(lines: list[str]) -> str | None:
    value = _after_label(lines, _INV_NO)
    if not value:
        return None
    token = value.split()[0] if " " in value and not re.search(r"\s/\s", value) else value
    token = re.split(r"\s+(?:dt|date|dated)\b", token, flags=re.IGNORECASE)[0]
    token = token.strip(" :.,")
    return token if re.search(r"[0-9A-Za-z]", token) else None  # not a bare dash


def find_date(lines: list[str]) -> dt.date | None:
    for line in lines:
        m = _DATE_LABEL.search(line)
        if m:
            d = parse_date(line[m.end() :])
            if d:
                return d
    for line in lines:  # fall back to the first date anywhere
        d = parse_date(line)
        if d:
            return d
    return None


def find_place_of_supply(lines: list[str]) -> str | None:
    for line in lines:
        m = _POS.search(line)
        if m:
            rest = re.split(r"\s{3,}", line[m.end() :].strip())[0]
            code = state_code_from_text(rest)
            if code:
                return code
    return None


_LABELS: dict[str, re.Pattern[str]] = {
    "total": re.compile(
        r"grand\s*total|total\s*amount|invoice\s*total|total\s*invoice\s*value|"
        r"amount\s*payable|net\s*amount",
        re.IGNORECASE,
    ),
    "taxable_value": re.compile(r"taxable\s*(?:value|amount)|sub\s*-?\s*total", re.IGNORECASE),
    "cgst": re.compile(r"\bc\s*gst\b", re.IGNORECASE),
    "sgst": re.compile(r"\b[su]\s*gst\b|\butgst\b", re.IGNORECASE),
    "igst": re.compile(r"\bi\s*gst\b", re.IGNORECASE),
    "cess": re.compile(r"\bcess\b", re.IGNORECASE),
}


def find_amount(lines: list[str], key: str) -> Decimal | None:
    """Last amount on the last line carrying the label (totals sit at the bottom).

    Lines that look like table headers (several labels, no amounts) are skipped.
    For tax labels, the rate (e.g. '9%') is removed first so it is not read as an amount.
    """
    label = _LABELS[key]
    value = None
    for line in lines:
        m = label.search(line)
        if not m:
            continue
        rest = re.sub(r"@?\s*[\d.]+\s*%(\s*/\s*[\d.]+\s*%)*", " ", line[m.end() :])
        nums = amounts_in(rest)
        if nums:
            value = nums[-1]
    return value


def find_supplier_name(lines: list[str]) -> str | None:
    """'For <Supplier>' above the signature is printed on most invoices."""
    for line in reversed(lines):
        m = re.search(r"\b(?i:for)\s+([A-Z][\w&.,'()\- ]{2,80})$", line.strip())
        if m and "signator" not in m.group(1).lower():
            return m.group(1).strip()
    return None


def classify_gstins(
    lines: list[str], gstins: list[str], business_gstin: str | None
) -> tuple[str | None, str | None]:
    """Decide which GSTIN is the supplier's and which the buyer's."""
    if not gstins:
        return None, None
    if business_gstin and business_gstin in gstins:
        others = [g for g in gstins if g != business_gstin]
        return (others[0] if others else None), business_gstin
    buyer = None
    for i, line in enumerate(lines):
        if _BUYER_HINT.search(line):
            window = " ".join(lines[i : i + 4])
            near = find_gstins(window)
            if near:
                buyer = near[0]
                break
    supplier = next((g for g in gstins if g != buyer), None)
    return supplier, buyer


def extract_regex(text: str, business_gstin: str | None = None) -> RegexFields:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    gstins = find_gstins(text)
    supplier, buyer = classify_gstins(lines, gstins, business_gstin)
    return RegexFields(
        supplier_name=find_supplier_name(lines),
        supplier_gstin=supplier,
        buyer_gstin=buyer,
        invoice_number=find_invoice_number(lines),
        invoice_date=find_date(lines),
        place_of_supply=find_place_of_supply(lines),
        taxable_value=find_amount(lines, "taxable_value"),
        cgst=find_amount(lines, "cgst"),
        sgst=find_amount(lines, "sgst"),
        igst=find_amount(lines, "igst"),
        cess=find_amount(lines, "cess"),
        total=find_amount(lines, "total"),
        all_gstins=gstins,
    )
