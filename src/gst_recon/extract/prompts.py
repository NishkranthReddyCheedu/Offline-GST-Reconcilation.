"""Prompt for invoice field extraction. The model only proposes values;
deterministic code validates and decides. Kept short: on a CPU every prompt
token costs time (the system prompt's KV cache is reused across invoices)."""

from __future__ import annotations

import re

SYSTEM_PROMPT = """Extract fields from one Indian GST invoice (OCR text, may have errors). JSON keys:
supplier: seller name. supplier_gstin / buyer_gstin: 15-char GSTINs of seller and of buyer (Bill To).
inv_no: invoice number exactly as printed. inv_date: YYYY-MM-DD. pos: place of supply.
taxable, cgst, sgst, igst, cess, total: invoice totals as plain numbers (12345.67), total = final amount.
lines: item rows: desc, hsn, qty, rate, amt (row taxable value), gst (rate %).
Use null if not printed. Copy digits exactly; never guess."""


def compact_text(text: str) -> str:
    """Fewer tokens: collapse long space runs and blank lines."""
    text = re.sub(r"[ \t]{3,}", "  ", text)
    return re.sub(r"\n{2,}", "\n", text).strip()


def user_prompt(document_text: str, disable_thinking: bool) -> str:
    suffix = " /no_think" if disable_thinking else ""
    return f"{compact_text(document_text)}{suffix}"
