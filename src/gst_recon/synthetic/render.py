"""Render synthetic invoices to PDF with ReportLab: five distinct layouts.

Layouts vary column order, header style, fonts, number and date formats, logo
and page count, so that extraction cannot overfit one template. Every page
carries a "SYNTHETIC TEST DOCUMENT" footer.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

from reportlab.lib.colors import Color, HexColor, black, white
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen.canvas import Canvas

from gst_recon.core.models import LineItem
from gst_recon.synthetic.invoices import SyntheticInvoice
from gst_recon.validate.states import STATE_CODES

LAYOUTS = ("classic", "modern", "compact", "letterhead", "multipage")
PAGE_W, PAGE_H = A4
MARGIN = 40
FOOTER = "SYNTHETIC TEST DOCUMENT - NOT A REAL INVOICE"


# ---------------------------------------------------------------- formatting helpers


def format_inr(amount: Decimal) -> str:
    """Indian digit grouping: 1,23,45,678.90."""
    sign = "-" if amount < 0 else ""
    whole, frac = f"{abs(amount):.2f}".split(".")
    if len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        groups = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        if head:
            groups.insert(0, head)
        whole = ",".join([*groups, tail])
    return f"{sign}{whole}.{frac}"


def format_western(amount: Decimal) -> str:
    return f"{amount:,.2f}"


def format_plain(amount: Decimal) -> str:
    return f"{amount:.2f}"


def _fmt_qty(q: Decimal | None) -> str:
    if q is None:
        return ""
    return f"{q:.2f}" if q != q.to_integral_value() else f"{int(q)}"


def _fmt_rate(r: Decimal | None) -> str:
    if r is None:
        return ""
    return f"{r.normalize():f}%"


DATE_FORMATS: dict[str, Callable[[dt.date], str]] = {
    "classic": lambda d: d.strftime("%d/%m/%Y"),
    "modern": lambda d: d.strftime("%d-%b-%Y"),
    "compact": lambda d: d.strftime("%d.%m.%Y"),
    "letterhead": lambda d: d.strftime("%B %d, %Y"),
    "multipage": lambda d: d.strftime("%d-%m-%Y"),
}


def _pos_text(code: str, style: str) -> str:
    name = STATE_CODES.get(code, code)
    return {
        "classic": f"{name} ({code})",
        "modern": f"{code}-{name}",
        "compact": f"{code}-{name}",
        "letterhead": name,
        "multipage": f"{name} ({code})",
    }[style]


# ---------------------------------------------------------------- table model


@dataclass
class Column:
    header: str
    width: float
    align: str  # "l" | "r" | "c"
    value: Callable[[int, LineItem], str]


def _line_tax(li: LineItem) -> Decimal:
    return sum((v for v in (li.cgst, li.sgst, li.igst) if v is not None), Decimal("0.00"))


def _columns(style: str, money: Callable[[Decimal], str]) -> list[Column]:
    m = lambda v: money(v) if v is not None else ""  # noqa: E731
    if style in {"classic", "multipage"}:
        return [
            Column("S.No", 30, "c", lambda i, li: str(i)),
            Column("Description of Goods", 150, "l", lambda i, li: li.description or ""),
            Column("HSN/SAC", 50, "c", lambda i, li: li.hsn_sac or ""),
            Column("Qty", 40, "r", lambda i, li: _fmt_qty(li.quantity)),
            Column("Rate", 60, "r", lambda i, li: m(li.rate)),
            Column("Taxable Value", 75, "r", lambda i, li: m(li.taxable_value)),
            Column("GST %", 40, "r", lambda i, li: _fmt_rate(li.gst_rate)),
            Column("Tax Amt", 70, "r", lambda i, li: m(_line_tax(li))),
        ]
    if style == "modern":
        return [
            Column("Item & Description", 190, "l", lambda i, li: li.description or ""),
            Column("HSN", 50, "c", lambda i, li: li.hsn_sac or ""),
            Column("Qty", 45, "r", lambda i, li: _fmt_qty(li.quantity)),
            Column("Unit Price", 75, "r", lambda i, li: m(li.rate)),
            Column("GST", 45, "r", lambda i, li: _fmt_rate(li.gst_rate)),
            Column("Amount", 110, "r", lambda i, li: m(li.taxable_value)),
        ]
    if style == "compact":
        return [
            Column("#", 20, "c", lambda i, li: str(i)),
            Column("Item", 135, "l", lambda i, li: li.description or ""),
            Column("HSN", 40, "c", lambda i, li: li.hsn_sac or ""),
            Column("Qty", 35, "r", lambda i, li: _fmt_qty(li.quantity)),
            Column("Taxable", 75, "r", lambda i, li: m(li.taxable_value)),
            Column("CGST", 60, "r", lambda i, li: m(li.cgst)),
            Column("SGST", 60, "r", lambda i, li: m(li.sgst)),
            Column("IGST", 70, "r", lambda i, li: m(li.igst)),
        ]
    # letterhead
    return [
        Column("HSN/SAC", 55, "c", lambda i, li: li.hsn_sac or ""),
        Column("Particulars", 170, "l", lambda i, li: li.description or ""),
        Column("Rate", 70, "r", lambda i, li: m(li.rate)),
        Column("Quantity", 55, "r", lambda i, li: _fmt_qty(li.quantity)),
        Column("Taxable Amount", 95, "r", lambda i, li: m(li.taxable_value)),
        Column("GST Rate", 50, "r", lambda i, li: _fmt_rate(li.gst_rate)),
    ]


# ---------------------------------------------------------------- renderer


@dataclass(frozen=True)
class Style:
    font: str
    bold: str
    size: float
    accent: Color
    money: Callable[[Decimal], str]
    total_label: str
    row_h: float


STYLES: dict[str, Style] = {
    "classic": Style("Helvetica", "Helvetica-Bold", 9, black, format_inr, "Grand Total", 16),
    "modern": Style(
        "Helvetica", "Helvetica-Bold", 9.5, HexColor("#1f4e79"), format_western, "Total Amount", 18
    ),
    "compact": Style("Courier", "Courier-Bold", 8, black, format_plain, "INVOICE TOTAL", 13),
    "letterhead": Style(
        "Times-Roman", "Times-Bold", 10, HexColor("#7a1f1f"), format_inr, "Total Invoice Value", 17
    ),
    "multipage": Style("Helvetica", "Helvetica-Bold", 9, black, format_inr, "Grand Total", 16),
}

ROWS_FIRST_PAGE = 16
ROWS_OTHER_PAGES = 30


class InvoiceRenderer:
    def __init__(self, si: SyntheticInvoice) -> None:
        self.si = si
        self.inv = si.invoice
        self.style = STYLES[si.layout]
        self.cols = _columns(si.layout, self.style.money)

    # -- primitives
    def _text(
        self,
        c: Canvas,
        x: float,
        y: float,
        s: str,
        size: float | None = None,
        bold: bool = False,
        align: str = "l",
    ) -> None:
        st = self.style
        c.setFont(st.bold if bold else st.font, size or st.size)
        if align == "r":
            c.drawRightString(x, y, s)
        elif align == "c":
            c.drawCentredString(x, y, s)
        else:
            c.drawString(x, y, s)

    def _footer(self, c: Canvas, page: int, pages: int) -> None:
        c.setFillColor(black)
        self._text(c, PAGE_W / 2, 22, FOOTER, size=7, align="c")
        if pages > 1:
            self._text(c, PAGE_W - MARGIN, 22, f"Page {page} of {pages}", size=7, align="r")

    # -- header variants
    def _header(self, c: Canvas) -> float:
        si, inv, st = self.si, self.inv, self.style
        sup, buy = si.supplier, si.buyer
        date_s = DATE_FORMATS[si.layout](inv.invoice_date)  # type: ignore[arg-type]
        pos = _pos_text(inv.place_of_supply or "", si.layout)
        top = PAGE_H - MARGIN
        if si.layout == "modern":
            c.setFillColor(st.accent)
            c.rect(0, top - 50, PAGE_W, 70, fill=1, stroke=0)
            c.setFillColor(white)
            self._text(c, MARGIN, top - 10, sup.name, size=16, bold=True)
            self._text(c, MARGIN, top - 28, sup.address, size=8)
            self._text(c, PAGE_W - MARGIN, top - 10, "TAX INVOICE", size=14, bold=True, align="r")
            self._text(c, PAGE_W - MARGIN, top - 28, f"GSTIN: {sup.gstin}", size=9, align="r")
            c.setFillColor(black)
            y = top - 80
            self._text(c, MARGIN, y, "Bill To", bold=True)
            self._text(c, MARGIN, y - 13, buy.name)
            self._text(c, MARGIN, y - 26, buy.address, size=8)
            self._text(c, MARGIN, y - 39, f"GSTIN: {buy.gstin}")
            x = PAGE_W - MARGIN
            self._text(c, x, y, f"Invoice # {inv.invoice_number}", align="r", bold=True)
            self._text(c, x, y - 13, f"Invoice Date: {date_s}", align="r")
            self._text(c, x, y - 26, f"Place of Supply: {pos}", align="r")
            return y - 60
        if si.layout == "compact":
            self._text(c, MARGIN, top, "TAX INVOICE", size=11, bold=True)
            self._text(c, MARGIN, top - 14, f"{sup.name} | GSTIN {sup.gstin}", bold=True)
            self._text(c, MARGIN, top - 26, sup.address)
            self._text(
                c, MARGIN, top - 44, f"Inv No: {inv.invoice_number}   Dt: {date_s}   POS: {pos}"
            )
            self._text(c, MARGIN, top - 58, f"Buyer: {buy.name}  GSTIN: {buy.gstin}")
            self._text(c, MARGIN, top - 70, buy.address)
            return top - 90
        if si.layout == "letterhead":
            c.setFillColor(st.accent)
            c.circle(MARGIN + 25, top - 20, 22, fill=1, stroke=0)
            c.setFillColor(white)
            self._text(
                c, MARGIN + 25, top - 26, sup.invoice_prefix[:3], size=14, bold=True, align="c"
            )
            c.setFillColor(st.accent)
            self._text(c, PAGE_W - MARGIN, top - 8, sup.name, size=15, bold=True, align="r")
            c.setFillColor(black)
            self._text(c, PAGE_W - MARGIN, top - 22, sup.address, size=8.5, align="r")
            self._text(
                c, PAGE_W - MARGIN, top - 34, f"Ph: {sup.phone}  {sup.email}", size=8.5, align="r"
            )
            self._text(
                c, PAGE_W - MARGIN, top - 46, f"GSTIN/UIN: {sup.gstin}", align="r", bold=True
            )
            c.setStrokeColor(st.accent)
            c.setLineWidth(1.5)
            c.line(MARGIN, top - 56, PAGE_W - MARGIN, top - 56)
            c.setLineWidth(1)
            c.setStrokeColor(black)
            self._text(c, PAGE_W / 2, top - 76, "TAX INVOICE", size=13, bold=True, align="c")
            y = top - 98
            self._text(c, MARGIN, y, "Invoice No.:", bold=True)
            self._text(c, MARGIN + 70, y, inv.invoice_number or "")
            self._text(c, MARGIN, y - 14, "Dated:", bold=True)
            self._text(c, MARGIN + 70, y - 14, date_s)
            self._text(c, MARGIN, y - 28, "Place of Supply:", bold=True)
            self._text(c, MARGIN + 90, y - 28, pos)
            x = PAGE_W / 2 + 20
            self._text(c, x, y, "Buyer (Bill to):", bold=True)
            self._text(c, x, y - 14, buy.name)
            self._text(c, x, y - 28, f"GSTIN/UIN: {buy.gstin}")
            return y - 50
        # classic / multipage
        self._text(c, PAGE_W / 2, top, "TAX INVOICE", size=13, bold=True, align="c")
        c.rect(MARGIN, top - 100, PAGE_W - 2 * MARGIN, 88)
        mid = PAGE_W / 2
        c.line(mid, top - 100, mid, top - 12)
        self._text(c, MARGIN + 6, top - 26, sup.name, size=11, bold=True)
        self._text(c, MARGIN + 6, top - 40, sup.address, size=7.5)
        self._text(c, MARGIN + 6, top - 54, f"GSTIN: {sup.gstin}")
        self._text(c, MARGIN + 6, top - 68, f"State: {sup.state_name}, Code: {sup.state_code}")
        self._text(c, MARGIN + 6, top - 82, f"Phone: {sup.phone}")
        self._text(c, mid + 6, top - 26, f"Invoice No: {inv.invoice_number}", bold=True)
        self._text(c, mid + 6, top - 40, f"Invoice Date: {date_s}")
        self._text(c, mid + 6, top - 54, f"Place of Supply: {pos}")
        self._text(c, mid + 6, top - 68, "Reverse Charge: No")
        c.rect(MARGIN, top - 160, PAGE_W - 2 * MARGIN, 56)
        self._text(c, MARGIN + 6, top - 116, "Details of Receiver (Billed to)", bold=True)
        self._text(c, MARGIN + 6, top - 130, buy.name)
        self._text(c, MARGIN + 6, top - 142, buy.address, size=7.5)
        self._text(c, MARGIN + 6, top - 154, f"GSTIN: {buy.gstin}")
        return top - 175

    # -- table
    def _table(self, c: Canvas, y: float, rows: list[tuple[int, LineItem]]) -> float:
        st = self.style
        x0 = MARGIN
        total_w = sum(col.width for col in self.cols)
        if self.si.layout == "modern":
            c.setFillColor(HexColor("#dde8f3"))
            c.rect(x0, y - 4, total_w, st.row_h, fill=1, stroke=0)
            c.setFillColor(black)
        elif self.si.layout != "compact":
            c.rect(x0, y - 4, total_w, st.row_h)
        x = x0
        for col in self.cols:
            self._cell(c, x, y, col.width, col.header, col.align, bold=True)
            x += col.width
        y -= st.row_h
        if self.si.layout == "compact":
            c.line(x0, y + st.row_h - 5, x0 + total_w, y + st.row_h - 5)
        for i, li in rows:
            x = x0
            for col in self.cols:
                self._cell(c, x, y, col.width, col.value(i, li), col.align)
                x += col.width
            if self.si.layout in {"classic", "multipage", "letterhead"}:
                c.setStrokeColor(HexColor("#999999"))
                c.line(x0, y - 4, x0 + total_w, y - 4)
                c.setStrokeColor(black)
            y -= st.row_h
        return y

    def _cell(
        self, c: Canvas, x: float, y: float, w: float, s: str, align: str, bold: bool = False
    ) -> None:
        st = self.style
        font = st.bold if bold else st.font
        size = st.size
        while c.stringWidth(s, font, size) > w - 6 and len(s) > 3:
            s = s[:-2] + "."
        if align == "r":
            self._text(c, x + w - 3, y, s, bold=bold, align="r")
        elif align == "c":
            self._text(c, x + w / 2, y, s, bold=bold, align="c")
        else:
            self._text(c, x + 3, y, s, bold=bold)

    # -- totals
    def _totals(self, c: Canvas, y: float) -> float:
        inv, st = self.inv, self.style
        m = st.money
        rows: list[tuple[str, str]] = [("Taxable Value", m(inv.taxable_value or Decimal(0)))]
        rates = sorted({li.gst_rate for li in inv.line_items if li.gst_rate is not None})
        rate_s = "/".join(f"{r.normalize():f}%" for r in rates)
        if inv.cgst is not None:
            half = "/".join(f"{(r / 2).normalize():f}%" for r in rates)
            rows.append((f"CGST @ {half}", m(inv.cgst)))
            rows.append((f"SGST @ {half}", m(inv.sgst or Decimal(0))))
        if inv.igst is not None:
            rows.append((f"IGST @ {rate_s}", m(inv.igst)))
        if inv.cess is not None:
            rows.append(("Cess", m(inv.cess)))
        if self.si.round_off:
            rows.append(("Round Off", m(self.si.round_off)))
        rows.append((st.total_label, m(inv.total or Decimal(0))))
        x_label = PAGE_W - MARGIN - 230
        x_val = PAGE_W - MARGIN - 5
        y -= 8
        for n, (label, val) in enumerate(rows):
            last = n == len(rows) - 1
            if last:
                c.line(x_label, y + st.row_h - 4, PAGE_W - MARGIN, y + st.row_h - 4)
            self._text(c, x_label, y, label, bold=last)
            self._text(c, x_val, y, val, bold=last, align="r")
            y -= st.row_h
        return y

    def _closing(self, c: Canvas, y: float) -> None:
        self._text(c, MARGIN, y - 10, self.si.terms, size=8)
        self._text(c, PAGE_W - MARGIN, y - 40, f"For {self.si.supplier.name}", size=8.5, align="r")
        self._text(c, PAGE_W - MARGIN, y - 70, "Authorised Signatory", size=8.5, align="r")

    # -- pages
    def render(self, path: Path) -> int:
        items = list(enumerate(self.inv.line_items, start=1))
        chunks = [items[:ROWS_FIRST_PAGE]]
        rest = items[ROWS_FIRST_PAGE:]
        while rest:
            chunks.append(rest[:ROWS_OTHER_PAGES])
            rest = rest[ROWS_OTHER_PAGES:]
        c = Canvas(str(path), pagesize=A4)
        c.setTitle("Synthetic invoice")
        c.setAuthor("gst-recon synthetic generator")
        c.setCreator("gst-recon")
        for page, chunk in enumerate(chunks, start=1):
            if page == 1:
                y = self._header(c)
            else:
                y = PAGE_H - MARGIN
                self._text(
                    c,
                    MARGIN,
                    y,
                    f"{self.si.supplier.name} - Invoice {self.inv.invoice_number} (continued)",
                    bold=True,
                )
                y -= 24
            y = self._table(c, y, chunk)
            if page == len(chunks):
                y = self._totals(c, y)
                self._closing(c, y)
            else:
                self._text(
                    c, PAGE_W - MARGIN, y - 10, "continued on next page...", size=8, align="r"
                )
            self._footer(c, page, len(chunks))
            c.showPage()
        c.save()
        return len(chunks)


def render_pdf(si: SyntheticInvoice, path: Path) -> int:
    """Render one invoice to a text-layer PDF. Returns the page count."""
    path.parent.mkdir(parents=True, exist_ok=True)
    return InvoiceRenderer(si).render(path)
