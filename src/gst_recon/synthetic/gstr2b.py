"""Synthetic GSTR-2B JSON with planted, labelled mismatches.

The JSON follows the GSTR-2B download structure as closely as could be
confirmed from public GSTN material (see the README, "Unconfirmed formats"):

    {"data": {"gstin": ..., "rtnprd": "MMYYYY", "gendt": "DD-MM-YYYY",
              "docdata": {"b2b": [{"ctin": ..., "trdnm": ..., "supfildt": ...,
                                   "supprd": ..., "inv": [{"inum", "dt", "val", "pos",
                                   "rev", "itcavl", "rsn", "typ", "items": [{"num", "rt",
                                   "txval", "igst", "cgst", "sgst", "cess"}]}]}]}}}

UNCONFIRMED (generated with plausible values, not relied on by the parser):
"version", "chksum", "gendt", "supfildt", "supprd", "typ", "rsn", "srctyp",
"diffprcnt", "irn", "irngendate", and the "itcsumm" section (omitted).
"""

from __future__ import annotations

import datetime as dt
import random
from collections import defaultdict
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from gst_recon.core.models import Invoice, MatchStatus, to_money
from gst_recon.synthetic.invoices import SyntheticInvoice

MISMATCH_TYPES = (
    "missing_in_2b",
    "taxable_value_diff",
    "tax_amount_diff",
    "wrong_gstin",
    "invoice_number_format",
    "date_diff",
    "duplicate_in_books",
    "extra_in_2b",
)


@dataclass
class Gstr2bRow:
    """One invoice as the supplier reported it (before JSON encoding)."""

    row_id: str
    ctin: str
    trdnm: str
    inum: str
    date: dt.date
    pos: str
    items: list[dict[str, Any]]
    val: Decimal
    planted: str | None = None
    source_doc: str | None = None

    @property
    def taxable(self) -> Decimal:
        return to_money(sum((Decimal(str(i["txval"])) for i in self.items), Decimal(0)))

    @property
    def tax(self) -> Decimal:
        return to_money(
            sum(
                (Decimal(str(i[k])) for i in self.items for k in ("igst", "cgst", "sgst", "cess")),
                Decimal(0),
            )
        )


@dataclass
class BookLabel:
    """Expected reconciliation outcome for one document in the books."""

    doc_id: str
    planted: str | None
    expected_status: MatchStatus
    expected_2b_row: str | None
    expected_diff_fields: list[str] = field(default_factory=list)
    expected_itc_at_risk: Decimal = Decimal("0.00")
    duplicate_of: str | None = None


def items_by_rate(inv: Invoice) -> list[dict[str, Any]]:
    """GSTR-2B reports one item per tax rate (not per invoice line)."""
    groups: dict[Decimal, dict[str, Decimal]] = defaultdict(
        lambda: {k: Decimal(0) for k in ("txval", "igst", "cgst", "sgst", "cess")}
    )
    for li in inv.line_items:
        g = groups[li.gst_rate or Decimal(0)]
        g["txval"] += li.taxable_value or 0
        g["igst"] += li.igst or 0
        g["cgst"] += li.cgst or 0
        g["sgst"] += li.sgst or 0
        g["cess"] += li.cess or 0
    return [
        {"num": n, "rt": float(rate), **{k: float(to_money(v)) for k, v in vals.items()}}
        for n, (rate, vals) in enumerate(sorted(groups.items()), start=1)
    ]


def reformat_invoice_number(inum: str, rng: random.Random) -> str:
    """A different rendering of the same number, as suppliers' software often produces."""
    options = [
        inum.replace("/", "-"),
        inum.replace("/", "").replace("-", ""),
        inum.lower(),
        inum.replace("/", " / "),
    ]
    digits = "".join(ch for ch in inum if ch.isdigit())
    if inum.isdigit():
        options.append(f"{int(inum):06d}")  # zero-padded
    elif "/" in inum:
        parts = inum.split("/")
        # Drop a fiscal-year part such as '24-25' or '2024-25'.
        kept = [p for p in parts if not any(c == "-" for c in p) or not p[:2].isdigit()]
        if 0 < len(kept) < len(parts):
            options.append("/".join(kept))
    elif digits:
        options.append(
            inum.replace(digits, str(int(digits))) if digits.startswith("0") else inum.lower()
        )
    choices = [o for o in options if o != inum]
    return rng.choice(choices) if choices else inum + "A"


def _scale_items(items: list[dict[str, Any]], factor: Decimal, which: tuple[str, ...]) -> None:
    for it in items:
        for k in which:
            it[k] = float(to_money(Decimal(str(it[k])) * factor))


def _row_value(items: list[dict[str, Any]]) -> Decimal:
    return to_money(
        sum(
            (Decimal(str(i[k])) for i in items for k in ("txval", "igst", "cgst", "sgst", "cess")),
            Decimal(0),
        )
    )


def build_2b(
    books: list[SyntheticInvoice],
    duplicate_docs: dict[str, str],
    planted: dict[str, str],
    extra_rows: list[Gstr2bRow],
    rng: random.Random,
) -> tuple[list[Gstr2bRow], list[BookLabel]]:
    """Create 2B rows from the books and label every book document.

    ``planted`` maps doc_id -> mismatch type for the original documents.
    ``duplicate_docs`` maps duplicate doc_id -> original doc_id.
    """
    rows: list[Gstr2bRow] = []
    labels: list[BookLabel] = []
    for si in books:
        if si.doc_id in duplicate_docs:
            continue
        inv = si.invoice
        kind = planted.get(si.doc_id)
        book_tax = inv.total_tax
        if kind == "missing_in_2b":
            labels.append(
                BookLabel(
                    si.doc_id, kind, MatchStatus.MISSING_IN_2B, None, expected_itc_at_risk=book_tax
                )
            )
            continue
        items = items_by_rate(inv)
        row = Gstr2bRow(
            row_id=f"2B-{si.doc_id}",
            ctin=inv.supplier_gstin or "",
            trdnm=inv.supplier_name or "",
            inum=inv.invoice_number or "",
            date=inv.invoice_date,  # type: ignore[arg-type]
            pos=inv.place_of_supply or "",
            items=items,
            val=inv.total or Decimal(0),
            planted=kind,
            source_doc=si.doc_id,
        )
        status, diffs, risk = MatchStatus.MATCHED, [], Decimal("0.00")
        if kind == "taxable_value_diff":
            factor = Decimal(
                str(round(rng.choice([rng.uniform(0.80, 0.97), rng.uniform(1.03, 1.15)]), 4))
            )
            _scale_items(items, factor, ("txval", "igst", "cgst", "sgst", "cess"))
            row.val = _row_value(items)
            status = MatchStatus.MATCHED_WITH_DIFFERENCES
            diffs = ["taxable_value", "tax", "invoice_value"]
            risk = max(Decimal("0.00"), book_tax - row.tax)
        elif kind == "tax_amount_diff":
            # Supplier reported tax at a lower (or higher) amount on the same taxable value.
            factor = Decimal(str(rng.choice([0.5, 0.6666, 0.8, 1.25])))
            _scale_items(items, factor, ("igst", "cgst", "sgst"))
            row.val = _row_value(items)
            status = MatchStatus.MATCHED_WITH_DIFFERENCES
            diffs = ["tax", "invoice_value"]
            risk = max(Decimal("0.00"), book_tax - row.tax)
        elif kind == "wrong_gstin":
            row.ctin = rng.choice(si.supplier.other_gstins)
            status = MatchStatus.WRONG_GSTIN
            diffs = ["supplier_gstin"]
            risk = book_tax
        elif kind == "invoice_number_format":
            row.inum = reformat_invoice_number(row.inum, rng)
        elif kind == "date_diff":
            row.date = row.date + dt.timedelta(days=rng.choice([-3, -2, -1, 1, 2, 3]))
            status = MatchStatus.MATCHED_WITH_DIFFERENCES
            diffs = ["invoice_date"]
        rows.append(row)
        labels.append(BookLabel(si.doc_id, kind, status, row.row_id, diffs, to_money(risk)))

    for dup_id, orig_id in duplicate_docs.items():
        dup = next(b for b in books if b.doc_id == dup_id)
        labels.append(
            BookLabel(
                dup_id,
                "duplicate_in_books",
                MatchStatus.DUPLICATE,
                None,
                expected_itc_at_risk=dup.invoice.total_tax,
                duplicate_of=orig_id,
            )
        )
    rows.extend(extra_rows)
    rng.shuffle(rows)
    return rows, labels


def to_portal_json(
    rows: list[Gstr2bRow], buyer_gstin: str, return_period: str, generated: dt.date
) -> dict[str, Any]:
    """Encode rows in the GSTR-2B JSON structure (grouped by supplier)."""
    by_supplier: dict[str, list[Gstr2bRow]] = defaultdict(list)
    for r in rows:
        by_supplier[r.ctin].append(r)
    b2b = []
    for ctin, invs in sorted(by_supplier.items()):
        b2b.append(
            {
                "ctin": ctin,
                "trdnm": invs[0].trdnm,
                "supfildt": generated.strftime("%d-%m-%Y"),
                "supprd": return_period,
                "inv": [
                    {
                        "inum": r.inum,
                        "typ": "R",
                        "dt": r.date.strftime("%d-%m-%Y"),
                        "val": float(r.val),
                        "pos": r.pos,
                        "rev": "N",
                        "itcavl": "Y",
                        "rsn": "",
                        "diffprcnt": 1,
                        "srctyp": "",
                        "irn": "",
                        "irngendate": "",
                        "items": r.items,
                    }
                    for r in invs
                ],
            }
        )
    return {
        "chksum": "SYNTHETIC",
        "data": {
            "gstin": buyer_gstin,
            "rtnprd": return_period,
            "version": "SYNTHETIC",
            "gendt": generated.strftime("%d-%m-%Y"),
            "docdata": {"b2b": b2b},
        },
    }
