"""Excel exception register (openpyxl)."""

from __future__ import annotations

import datetime as dt
from decimal import Decimal
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.worksheet import Worksheet

from gst_recon.core.models import MatchStatus, ValidationIssue
from gst_recon.export.register import STATUS_LABEL, RegisterRow
from gst_recon.match.itc import ItcSummary

# Indian digit grouping (12,34,567.89) as an Excel number format.
INR_FORMAT = "[>=10000000]##\\,##\\,##\\,##0.00;[>=100000]##\\,##\\,##0.00;##,##0.00"
HEADER_FILL = PatternFill("solid", fgColor="DDE4EE")
DISCLAIMER = (
    "Generated offline by gst-recon from your own data. It flags possible issues for an "
    "accountant to decide on; it is not tax advice and does not file returns."
)


def _money(v: Decimal | None) -> float | None:
    return None if v is None else float(v)


def _header(ws: Worksheet, names: list[str]) -> None:
    ws.append(names)
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.fill = HEADER_FILL
        cell.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "A2"


def _widths(ws: Worksheet, widths: list[int]) -> None:
    for i, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(i)].width = w


def _summary(ws: Worksheet, summary: ItcSummary, generated: dt.datetime) -> None:
    ws.title = "Summary"
    ws.append(["GST reconciliation: exception register"])
    ws["A1"].font = Font(bold=True, size=14)
    ws.append([DISCLAIMER])
    ws.append([f"Generated {generated:%Y-%m-%d %H:%M}"])
    ws.append([])
    ws.append(["Status", "Invoices", "ITC at risk (Rs)"])
    for cell in ws[5]:
        cell.font = Font(bold=True)
        cell.fill = HEADER_FILL
    for status in MatchStatus:
        ws.append(
            [
                STATUS_LABEL[status],
                summary.count_by_status.get(status.value, 0),
                float(summary.at_risk_by_status.get(status.value, Decimal(0))),
            ]
        )
    ws.append(["Total", sum(summary.count_by_status.values()), float(summary.total_at_risk)])
    ws[ws.max_row][0].font = Font(bold=True)
    ws.append([])
    rows = [
        ("ITC in books (Rs)", summary.books_itc),
        ("ITC available in GSTR-2B (Rs)", summary.gstr2b_itc_available),
        ("ITC in GSTR-2B not in books (Rs)", summary.unclaimed_in_2b),
        ("Books exceed GSTR-2B by (Rs)", summary.excess_over_2b),
    ]
    for label, value in rows:
        ws.append([label, None, float(value)])
    ws.append(["Excess as % of GSTR-2B ITC", None, summary.excess_percent])
    ws.append(
        [
            "DRC-01C thresholds exceeded (see config; verify current notification)",
            None,
            "YES" if summary.drc01c_indicated else "no",
        ]
    )
    for row in ws.iter_rows(min_row=6, max_col=3):
        if isinstance(row[2].value, float):
            row[2].number_format = INR_FORMAT
    _widths(ws, [62, 12, 20])


EXC_COLUMNS = [
    "Status",
    "Supplier GSTIN",
    "Supplier name",
    "Invoice no (books)",
    "Invoice date (books)",
    "Taxable (books)",
    "Tax (books)",
    "Total (books)",
    "Invoice no (2B)",
    "Invoice date (2B)",
    "Taxable (2B)",
    "Tax (2B)",
    "Total (2B)",
    "Differences",
    "ITC at risk",
    "Matched by",
    "Score",
    "Next step",
    "Invoice id",
    "2B row id",
    "Book entry",
]
MONEY_COLS = {6, 7, 8, 11, 12, 13, 15}


def _exceptions(ws: Worksheet, rows: list[RegisterRow]) -> None:
    _header(ws, EXC_COLUMNS)
    for r in rows:
        b, g = r.book, r.row
        ws.append(
            [
                STATUS_LABEL[r.status],
                r.supplier_gstin,
                r.supplier_name,
                b.invoice_number if b else None,
                b.invoice_date if b else None,
                _money(b.taxable_value) if b else None,
                _money(b.total_tax) if b else None,
                _money(b.total) if b else None,
                g.invoice_number if g else None,
                g.invoice_date if g else None,
                _money(g.taxable_value) if g else None,
                _money(g.total_tax) if g else None,
                _money(g.invoice_value) if g else None,
                r.describe_differences() or r.note,
                float(r.itc_at_risk),
                r.stage,
                r.score,
                r.next_step,
                r.invoice_id,
                r.gstr2b_id,
                "NEEDS REVIEW" if r.needs_review else r.book_status,
            ]
        )
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            if cell.column in MONEY_COLS and cell.value is not None:
                cell.number_format = INR_FORMAT
            if cell.column in (5, 10) and cell.value is not None:
                cell.number_format = "DD-MM-YYYY"
    ws.auto_filter.ref = ws.dimensions
    _widths(ws, [24, 18, 28, 18, 12, 14, 12, 14, 18, 12, 14, 12, 14, 44, 14, 10, 7, 60, 9, 9, 14])


def _issues(
    ws: Worksheet, issues: dict[int, list[ValidationIssue]], labels: dict[int, str]
) -> None:
    _header(ws, ["Invoice id", "Invoice", "Severity", "Rule", "Field", "Line", "Message"])
    for invoice_id, items in sorted(issues.items()):
        for i in items:
            ws.append(
                [
                    invoice_id,
                    labels.get(invoice_id),
                    i.severity.value,
                    i.code,
                    i.field,
                    i.line_no,
                    i.message,
                ]
            )
    ws.auto_filter.ref = ws.dimensions
    _widths(ws, [10, 30, 10, 28, 16, 6, 80])


def write_register(
    path: Path,
    rows: list[RegisterRow],
    summary: ItcSummary,
    issues: dict[int, list[ValidationIssue]],
    generated: dt.datetime | None = None,
) -> Path:
    """Summary, Exceptions (everything not plainly matched), All results, Validation."""
    wb = Workbook()
    _summary(wb.active, summary, generated or dt.datetime.now())
    exceptions = [r for r in rows if r.status is not MatchStatus.MATCHED]
    exceptions.sort(key=lambda r: (-r.itc_at_risk, r.status.value, r.supplier_gstin or ""))
    _exceptions(wb.create_sheet("Exceptions"), exceptions)
    _exceptions(wb.create_sheet("All results"), rows)
    labels = {
        r.invoice_id: f"{r.supplier_gstin} {r.invoice_number}"
        for r in rows
        if r.invoice_id is not None
    }
    _issues(wb.create_sheet("Validation issues"), issues, labels)
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    return path
