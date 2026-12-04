"""Ground-truth invoice generation (the "books" side)."""

from __future__ import annotations

import datetime as dt
import random
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal

from gst_recon.core.models import Invoice, LineItem, to_money
from gst_recon.synthetic.entities import CATALOGUE, Party

ONE = Decimal("1")


def fiscal_year_short(d: dt.date) -> str:
    """'24-25' for any date between 1 April 2024 and 31 March 2025."""
    start = d.year if d.month >= 4 else d.year - 1
    return f"{start % 100:02d}-{(start + 1) % 100:02d}"


def format_invoice_number(style: int, prefix: str, seq: int, d: dt.date) -> str:
    fy = fiscal_year_short(d)
    match style:
        case 0:
            return f"{prefix}/{fy}/{seq:04d}"
        case 1:
            return f"{prefix}-{seq:05d}"
        case 2:
            return f"INV{d:%y%m}{seq:03d}"
        case 3:
            return str(seq)
        case _:
            return f"20{fy}/{prefix}/{seq:03d}"


@dataclass
class SyntheticInvoice:
    doc_id: str
    invoice: Invoice
    supplier: Party
    buyer: Party
    layout: str
    round_off: Decimal
    terms: str


def _qty(rng: random.Random, unit: str, unit_price: int) -> Decimal:
    """Quantities shrink as the unit price grows, keeping line values realistic."""
    if unit in {"Job", "Trip"}:
        return ONE
    cap = max(1, min(60, 120_000 // max(unit_price, 1)))
    if unit in {"Kg", "Mtr"}:
        return Decimal(f"{rng.uniform(1, max(cap, 2)):.2f}")
    return Decimal(rng.randint(1, cap))


def make_line(rng: random.Random, intra_state: bool) -> LineItem:
    product = rng.choice(CATALOGUE)
    lo, hi = product.unit_price_range
    rate = to_money(Decimal(f"{rng.uniform(lo, hi):.2f}"))
    qty = _qty(rng, product.unit, int(rate))
    taxable = to_money(qty * rate)
    tax = to_money(taxable * product.gst_rate / 100)
    cess = to_money(taxable * product.cess_rate / 100) if product.cess_rate else None
    if intra_state:
        half = to_money(taxable * product.gst_rate / 200)
        cgst, sgst, igst = half, half, None
    else:
        cgst, sgst, igst = None, None, tax
    return LineItem(
        description=product.description,
        hsn_sac=product.hsn_sac,
        quantity=qty,
        rate=rate,
        taxable_value=taxable,
        gst_rate=product.gst_rate,
        cgst=cgst,
        sgst=sgst,
        igst=igst,
        cess=cess,
    )


def _sum(values: list[Decimal | None]) -> Decimal | None:
    present = [v for v in values if v is not None]
    return to_money(sum(present, Decimal("0"))) if present else None


def make_invoice(
    rng: random.Random,
    doc_id: str,
    supplier: Party,
    buyer: Party,
    seq: int,
    date: dt.date,
    layout: str,
) -> SyntheticInvoice:
    intra = supplier.state_code == buyer.state_code
    n_lines = rng.randint(18, 30) if layout == "multipage" else rng.randint(1, 6)
    lines = [make_line(rng, intra) for _ in range(n_lines)]
    taxable = _sum([li.taxable_value for li in lines]) or Decimal("0.00")
    cgst = _sum([li.cgst for li in lines])
    sgst = _sum([li.sgst for li in lines])
    igst = _sum([li.igst for li in lines])
    cess = _sum([li.cess for li in lines])
    exact_total = taxable + sum((v for v in (cgst, sgst, igst, cess) if v), Decimal("0"))
    # Most suppliers round the invoice total to the rupee and print a round-off line.
    if supplier.invoice_style != 3:
        total = exact_total.quantize(ONE, rounding=ROUND_HALF_UP).quantize(Decimal("0.01"))
    else:
        total = exact_total
    inv = Invoice(
        supplier_name=supplier.name,
        supplier_gstin=supplier.gstin,
        buyer_gstin=buyer.gstin,
        invoice_number=format_invoice_number(
            supplier.invoice_style, supplier.invoice_prefix, seq, date
        ),
        invoice_date=date,
        place_of_supply=buyer.state_code,
        line_items=lines,
        taxable_value=taxable,
        cgst=cgst,
        sgst=sgst,
        igst=igst,
        cess=cess,
        total=total,
    )
    terms = rng.choice(
        [
            "Payment due in 30 days.",
            "Payment due in 15 days.",
            "Advance received. Thank you.",
            "Goods once sold will not be taken back.",
        ]
    )
    return SyntheticInvoice(doc_id, inv, supplier, buyer, layout, total - exact_total, terms)
