"""Plain-text email drafts to suppliers, one per supplier GSTIN with open items.

Drafts only: nothing is sent. The accountant reviews, edits and sends them
from their own mail client. Invoices still waiting for review are left out, so
a misread value is never quoted to a supplier.
"""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

from gst_recon.core.models import MatchStatus, format_inr
from gst_recon.export.register import RegisterRow

# Statuses worth raising with the supplier (a duplicate in our books is our own fix).
SUPPLIER_STATUSES = (
    MatchStatus.MISSING_IN_2B,
    MatchStatus.MATCHED_WITH_DIFFERENCES,
    MatchStatus.WRONG_GSTIN,
)
ASK = {
    MatchStatus.MISSING_IN_2B: "does not appear in our GSTR-2B. Could you confirm whether it "
    "was reported in your GSTR-1/IFF, and report it if not?",
    MatchStatus.MATCHED_WITH_DIFFERENCES: "appears in our GSTR-2B with details that differ "
    "from the invoice we received. Could you check and amend whichever is incorrect?",
    MatchStatus.WRONG_GSTIN: "appears in our GSTR-2B under a different GSTIN of your business. "
    "Could you confirm which registration issued it?",
}


def _line(r: RegisterRow) -> list[str]:
    b = r.book
    head = f"- Invoice {r.invoice_number}"
    if b and b.invoice_date:
        head += f" dated {b.invoice_date:%d-%m-%Y}"
    if b and b.total is not None:
        head += f", value Rs {format_inr(b.total)}"
    lines = [f"{head} {ASK[r.status]}"]
    for name, (ours, theirs) in r.differences.items():
        lines.append(f"    {name}: our invoice {ours}, GSTR-2B {theirs}")
    return lines


def draft_emails(
    rows: list[RegisterRow], buyer_name: str | None, period: str | None = None
) -> dict[str, str]:
    """Supplier GSTIN -> draft text."""
    by_supplier: dict[str, list[RegisterRow]] = defaultdict(list)
    for r in rows:
        if r.status in SUPPLIER_STATUSES and r.supplier_gstin and not r.needs_review:
            gstin = r.book.supplier_gstin if r.book and r.book.supplier_gstin else r.supplier_gstin
            by_supplier[gstin].append(r)
    drafts = {}
    for gstin, items in sorted(by_supplier.items()):
        name = items[0].supplier_name or gstin
        when = f" for return period {period[:2]}/{period[2:]}" if period else ""
        body = [
            "To: <supplier email>",
            f"Subject: GST invoice reconciliation{when}: {len(items)} invoice(s) to check",
            "",
            f"Dear {name} team,",
            "",
            f"While reconciling our purchase records with GSTR-2B{when}, we found the "
            f"following invoice(s) from GSTIN {gstin} that need your attention:",
            "",
        ]
        for r in sorted(items, key=lambda x: x.invoice_number or ""):
            body.extend(_line(r))
        body += [
            "",
            "Please let us know once this is checked, or if our records are wrong.",
            "",
            "Regards,",
            buyer_name or "<your name>",
            "",
        ]
        drafts[gstin] = "\n".join(body)
    return drafts


def write_emails(out_dir: Path, drafts: dict[str, str]) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for gstin, text in drafts.items():
        safe = re.sub(r"[^0-9A-Z]", "_", gstin.upper())
        p = out_dir / f"{safe}.txt"
        p.write_text(text, encoding="utf-8")
        paths.append(p)
    return paths
