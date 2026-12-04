"""Extraction stage: document text -> regex + table parser + LLM -> merged invoice.

`llm.mode` decides when the model runs:
* ``always``   every document (LLM proposes, code cross-checks: the default)
* ``fallback`` only when the deterministic result fails a check (faster on CPU)
"""

from __future__ import annotations

import time
from decimal import Decimal

from gst_recon.core.config import Settings
from gst_recon.core.logging import get_logger
from gst_recon.core.models import ExtractionResult, Invoice
from gst_recon.extract.llm import InvoiceLlm, LlmOutput
from gst_recon.extract.merge import ROUND_TOLERANCE, arithmetic_residual, lines_sum, merge
from gst_recon.extract.regex import extract_regex
from gst_recon.extract.table import parse_line_items, parse_row
from gst_recon.ingest.loader import IngestedDocument
from gst_recon.ocr.layout import document_text
from gst_recon.validate.gstin import is_valid_gstin
from gst_recon.validate.rules import validate_invoice

log = get_logger("extract")
QUICK_RATES = [
    Decimal(r)
    for r in ("0", "0.1", "0.25", "1", "1.5", "3", "5", "6", "7.5", "12", "18", "28", "40")
]
REQUIRED = (
    "supplier_gstin",
    "buyer_gstin",
    "invoice_number",
    "invoice_date",
    "place_of_supply",
    "taxable_value",
    "total",
)


def deterministic_ok(inv: Invoice) -> bool:
    """True when the regex/table result is complete and internally consistent."""
    if any(getattr(inv, f) is None for f in REQUIRED):
        return False
    if not (is_valid_gstin(inv.supplier_gstin) and is_valid_gstin(inv.buyer_gstin)):
        return False
    if inv.igst is not None and (inv.cgst is not None or inv.sgst is not None):
        return False
    residual = arithmetic_residual(
        {f: getattr(inv, f) for f in ("taxable_value", "cgst", "sgst", "igst", "cess", "total")}
    )
    if residual is None or residual > ROUND_TOLERANCE:
        return False
    total_lines = lines_sum(inv.line_items)
    return total_lines is not None and abs(total_lines - inv.taxable_value) <= ROUND_TOLERANCE  # type: ignore[operator]


def llm_request(text: str, taxable: object, lines: list) -> tuple[str, bool]:  # type: ignore[type-arg]
    """Text and schema for the model.

    If the table parser's rows add up to the printed taxable value, the rows are
    already known: the model only needs header fields, and the row lines are
    removed from its input. Fewer tokens in and out is the main speed lever on a CPU.
    """
    total = lines_sum(lines)
    if (
        taxable is None
        or total is None
        or abs(total - taxable) > ROUND_TOLERANCE  # type: ignore[operator]
        or any(li.gst_rate is None for li in lines)
    ):
        return text, True
    rows = {li.hsn_sac for li in lines}
    kept = [
        ln
        for ln in text.splitlines()
        if not (parse_row_quick(ln) and any(h and h in ln.split() for h in rows))
    ]
    return "\n".join(kept), False


def parse_row_quick(line: str) -> bool:
    return parse_row(line, QUICK_RATES) is not None


def extract_document(
    doc: IngestedDocument, settings: Settings, llm: InvoiceLlm | None
) -> ExtractionResult:
    start = time.perf_counter()
    pages = doc.page_texts
    text = document_text(pages)
    rx = extract_regex(text, settings.business.gstin)
    lines = parse_line_items(text, settings.validate_.allowed_gst_rates)
    llm_out: LlmOutput | None = None
    det, _ = merge(None, rx, pages, text, settings, table_lines=lines)
    consistent = deterministic_ok(det)
    if llm is not None and (settings.llm.mode == "always" or not consistent):
        llm_out = llm.extract(*llm_request(text, rx.taxable_value, lines))
    invoice, evidence = merge(
        llm_out.invoice if llm_out else None,
        rx,
        pages,
        text,
        settings,
        table_lines=lines,
        consistent=consistent,
    )
    issues = validate_invoice(invoice, settings)
    seconds = time.perf_counter() - start + doc.seconds
    if llm_out:
        log.debug(
            "%s: LLM %.1fs (%d prompt / %d completion tokens)",
            doc.path.name,
            llm_out.seconds,
            llm_out.prompt_tokens,
            llm_out.completion_tokens,
        )
    return ExtractionResult(invoice=invoice, evidence=evidence, issues=issues, seconds=seconds)
