"""ITC at risk per reconciliation outcome, and the DRC-01C indicator.

These are the tool's flagging conventions, not legal determinations:

* missing in 2B            full tax on the invoice (Rule 36(4): no ITC without 2B)
* wrong GSTIN              full tax (credit sits under another registration)
* duplicate in books       full tax of the duplicate entry (risk of double claim)
* matched with differences tax in books above tax in 2B (only 2B tax is creditable)
* 2B says ITC not available (itcavl = N) full tax
* matched                  nothing
* in 2B but not in books   nothing at risk; shown separately as unclaimed ITC

The DRC-01C check compares total ITC in the books with ITC available in 2B
against the thresholds in `itc` (tagged VERIFY in the config).
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from gst_recon.core.config import ItcConfig
from gst_recon.core.models import Gstr2bInvoice, Invoice, MatchResult, MatchStatus, to_money

ZERO = Decimal("0.00")
FULL_RISK = {MatchStatus.MISSING_IN_2B, MatchStatus.WRONG_GSTIN, MatchStatus.DUPLICATE}


def itc_at_risk(status: MatchStatus, book: Invoice, row: Gstr2bInvoice | None = None) -> Decimal:
    book_tax = book.total_tax
    if status in FULL_RISK:
        return to_money(book_tax)
    if row is None or status is MatchStatus.IN_2B_NOT_IN_BOOKS:
        return ZERO
    if not row.itc_available:
        return to_money(book_tax)
    return to_money(max(ZERO, book_tax - row.total_tax))


@dataclass
class ItcSummary:
    at_risk_by_status: dict[str, Decimal]
    total_at_risk: Decimal
    count_by_status: dict[str, int]
    books_itc: Decimal
    gstr2b_itc_available: Decimal
    unclaimed_in_2b: Decimal
    excess_over_2b: Decimal
    excess_percent: float | None
    drc01c_indicated: bool

    def as_dict(self) -> dict[str, object]:
        return {
            "at_risk_by_status": {k: str(v) for k, v in self.at_risk_by_status.items()},
            "total_at_risk": str(self.total_at_risk),
            "count_by_status": self.count_by_status,
            "books_itc": str(self.books_itc),
            "gstr2b_itc_available": str(self.gstr2b_itc_available),
            "unclaimed_in_2b": str(self.unclaimed_in_2b),
            "excess_over_2b": str(self.excess_over_2b),
            "excess_percent": self.excess_percent,
            "drc01c_indicated": self.drc01c_indicated,
        }


def summarise(
    results: list[MatchResult],
    books: dict[str, Invoice],
    rows: dict[str, Gstr2bInvoice],
    cfg: ItcConfig,
) -> ItcSummary:
    risk: dict[str, Decimal] = {s.value: ZERO for s in MatchStatus}
    count: dict[str, int] = {s.value: 0 for s in MatchStatus}
    unclaimed = ZERO
    for r in results:
        risk[r.status.value] += r.itc_at_risk
        count[r.status.value] += 1
        if r.status is MatchStatus.IN_2B_NOT_IN_BOOKS and r.gstr2b_key in rows:
            row = rows[r.gstr2b_key]
            if row.itc_available:
                unclaimed += row.total_tax
    # ITC as it would be claimed from the books (duplicates included: that is the risk).
    books_itc = sum((b.total_tax for b in books.values()), ZERO)
    available = sum((r.total_tax for r in rows.values() if r.itc_available), ZERO)
    excess = max(ZERO, books_itc - available)
    pct = float(excess / available * 100) if available > 0 else None
    drc = excess > Decimal(str(cfg.drc01c_threshold_rupees)) and (
        pct is None or pct > cfg.drc01c_threshold_percent
    )
    return ItcSummary(
        risk,
        to_money(sum(risk.values(), ZERO)),
        count,
        to_money(books_itc),
        to_money(available),
        to_money(unclaimed),
        to_money(excess),
        None if pct is None else round(pct, 2),
        drc,
    )
