"""Deterministic line-item parser for invoice tables.

A row is a text line with an HSN/SAC code (4, 6 or 8 digits) and at least two
money amounts. Within a row, the parser looks for numbers that satisfy the
invoice arithmetic instead of trusting column positions, which differ by
layout:

1. qty x rate = taxable (within 1 paisa per unit, or 0.1%), or
2. a tax amount that is taxable x (allowed rate) or half of it (CGST/SGST).

The GST rate comes from a 'NN%' token, or is inferred from the tax amount and
snapped to an allowed rate.
"""

from __future__ import annotations

import re
from decimal import Decimal
from itertools import permutations

from gst_recon.core.models import LineItem, to_money
from gst_recon.extract.regex import parse_amount

_HSN = re.compile(r"^\d{4}(?:\d{2}){0,2}$")
_PCT = re.compile(r"^(\d{1,2}(?:\.\d{1,2})?)%$")
_NUM = re.compile(r"^-?[\d,]*\d(?:\.\d+)?$")
_TOTAL_WORDS = re.compile(r"total|taxable value|round|cgst @|sgst @|igst @", re.IGNORECASE)


def _close(a: Decimal, b: Decimal) -> bool:
    return abs(a - b) <= max(Decimal("0.02"), abs(b) * Decimal("0.001"))


def _infer_rate(taxable: Decimal, others: list[Decimal], allowed: list[Decimal]) -> Decimal | None:
    """Rate implied by tax amounts after the taxable value.

    Two equal amounts are a CGST + SGST pair (each is half the rate); a single
    amount is IGST or the line's total tax (the full rate).
    """
    if taxable <= 0:
        return None
    paired = {x for x in others if others.count(x) >= 2 and x > 0}
    candidates = [(x, Decimal(200)) for x in paired] or [(x, Decimal(100)) for x in others]
    for x, scale in candidates:
        for rate in allowed:
            if rate > 0 and _close(x, to_money(taxable * rate / scale)):
                return rate
    return None


def parse_row(line: str, allowed_rates: list[Decimal]) -> LineItem | None:
    if _TOTAL_WORDS.search(line):
        return None
    tokens = line.split()
    hsn_idx = next((i for i, t in enumerate(tokens) if _HSN.match(t)), None)
    if hsn_idx is None:
        return None
    rate_pct: Decimal | None = None
    numbers: list[tuple[int, Decimal, bool]] = []  # (index, value, has_decimals)
    for i, t in enumerate(tokens):
        if i == hsn_idx:
            continue
        m = _PCT.match(t)
        if m:
            rate_pct = Decimal(m.group(1))
            continue
        if _NUM.match(t):
            v = parse_amount(t)
            if v is not None:
                numbers.append((i, v, "." in t))
    if sum(1 for _, _, dec in numbers if dec) < 2:
        return None
    # A leading small integer before the description is a serial number, not a quantity.
    if numbers and numbers[0][0] == 0 and not numbers[0][2] and hsn_idx > 1:
        numbers = numbers[1:]
    values = [v for _, v, _ in numbers]

    qty = rate = taxable = None
    degenerate = None
    for (_qi, q), (ri, r), (ti, t) in permutations(list(enumerate(values)), 3):
        if not (q > 0 and r > 0 and t > 0 and ti > ri and _close(q * r, t)):
            continue
        if (q == 1 and r == t) or (r == 1 and q == t):
            # 1 x amount = amount: real for a one-unit service line, but also
            # matches a CGST/SGST pair. Only accept it if nothing better exists
            # and the amount is the row's largest (taxable value dominates tax).
            degenerate = degenerate or (q, r, t)
            continue
        qty, rate, taxable = q, r, t
        break
    if taxable is None and degenerate and degenerate[2] == max(values):
        qty, rate, taxable = Decimal(1), degenerate[2], degenerate[2]  # one unit at the amount
    if taxable is None:  # no rate column: find the taxable value via a tax amount
        for i, t in enumerate(values):
            others = [v for j, v in enumerate(values) if j > i]
            inferred = _infer_rate(t, others, allowed_rates)
            if inferred is not None:
                taxable = t
                rate_pct = rate_pct or inferred
                before = [v for j, v in enumerate(values) if j < i]
                qty = before[-1] if before else None
                break
    if taxable is None:
        return None
    if rate_pct is None:
        later = [v for v in values if v != taxable and v not in (qty, rate)]
        rate_pct = _infer_rate(taxable, later, allowed_rates)

    words = [
        t for i, t in enumerate(tokens) if i != hsn_idx and not _NUM.match(t) and not _PCT.match(t)
    ]
    desc = " ".join(words).strip(" |") or None
    return LineItem(
        description=desc,
        hsn_sac=tokens[hsn_idx],
        quantity=Decimal(str(qty.normalize())) if qty is not None else None,
        rate=rate,
        taxable_value=taxable,
        gst_rate=rate_pct,
    )


def parse_line_items(text: str, allowed_rates: list[float]) -> list[LineItem]:
    rates = [Decimal(str(r)) for r in allowed_rates]
    items = []
    for line in text.splitlines():
        item = parse_row(line, rates)
        if item is not None:
            items.append(item)
    return items
