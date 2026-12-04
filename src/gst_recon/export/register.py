"""Rows for the exception register, shared by the Excel and email exports."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal

from gst_recon.core.models import Gstr2bInvoice, Invoice, MatchResult, MatchStatus
from gst_recon.db.repository import Repository

STATUS_LABEL = {
    MatchStatus.MATCHED: "Matched",
    MatchStatus.MATCHED_WITH_DIFFERENCES: "Matched with differences",
    MatchStatus.MISSING_IN_2B: "Missing in GSTR-2B",
    MatchStatus.IN_2B_NOT_IN_BOOKS: "In GSTR-2B, not in books",
    MatchStatus.WRONG_GSTIN: "Wrong GSTIN",
    MatchStatus.DUPLICATE: "Duplicate in books",
}

# What to check next. Factual follow-ups for the accountant, not tax advice.
NEXT_STEP = {
    MatchStatus.MATCHED_WITH_DIFFERENCES: "Compare the invoice with the supplier's GSTR-1 "
    "details and ask the supplier to amend whichever is wrong.",
    MatchStatus.MISSING_IN_2B: "Ask the supplier whether this invoice was reported in "
    "GSTR-1/IFF and, if not, to report it.",
    MatchStatus.IN_2B_NOT_IN_BOOKS: "Find the invoice and record it, or ask the supplier "
    "about it if it is not yours.",
    MatchStatus.WRONG_GSTIN: "The supplier reported this under a different GSTIN of the "
    "same PAN. Confirm which registration is correct.",
    MatchStatus.DUPLICATE: "The same supplier invoice appears twice in the books. "
    "Remove the duplicate entry.",
}


@dataclass
class RegisterRow:
    status: MatchStatus
    invoice_id: int | None
    gstr2b_id: int | None
    book: Invoice | None
    row: Gstr2bInvoice | None
    itc_at_risk: Decimal
    stage: str | None
    score: float | None
    differences: dict[str, tuple[str | None, str | None]] = field(default_factory=dict)
    note: str | None = None
    book_status: str | None = None  # extracted | needs_review | reviewed

    @property
    def needs_review(self) -> bool:
        return self.book_status == "needs_review"

    @property
    def supplier_gstin(self) -> str | None:
        if self.book and self.book.supplier_gstin:
            return self.book.supplier_gstin
        return self.row.supplier_gstin if self.row else None

    @property
    def supplier_name(self) -> str | None:
        if self.book and self.book.supplier_name:
            return self.book.supplier_name
        return self.row.supplier_name if self.row else None

    @property
    def invoice_number(self) -> str | None:
        if self.book and self.book.invoice_number:
            return self.book.invoice_number
        return self.row.invoice_number if self.row else None

    @property
    def next_step(self) -> str:
        return NEXT_STEP.get(self.status, "")

    def describe_differences(self) -> str:
        return "; ".join(f"{k}: books {a} / 2B {b}" for k, (a, b) in self.differences.items())


def register_rows(repo: Repository, matches: list[MatchResult]) -> list[RegisterRow]:
    out = []
    for m in matches:
        out.append(
            RegisterRow(
                status=m.status,
                invoice_id=None if m.book_key is None else int(m.book_key),
                gstr2b_id=None if m.gstr2b_key is None else int(m.gstr2b_key),
                book=None if m.book_key is None else repo.get_invoice(int(m.book_key)),
                row=None if m.gstr2b_key is None else repo.get_gstr2b_invoice(int(m.gstr2b_key)),
                itc_at_risk=m.itc_at_risk,
                stage=None if m.stage is None else m.stage.value,
                score=m.score,
                differences=m.differences,
                note=m.note,
                book_status=None
                if m.book_key is None
                else repo.invoice_row(int(m.book_key))["status"],
            )
        )
    return out
