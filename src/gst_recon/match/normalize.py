"""Normalisation used for matching invoice numbers and names."""

from __future__ import annotations

import datetime as dt
import re

# A fiscal-year marker: 24-25, 2024-25, 2024-2025, 24/25, 2425 (second year = first + 1).
_FY = re.compile(r"(?<!\d)(?:20)?(\d{2})\s*[-/]?\s*(?:20)?(\d{2})(?!\d)")


def _strip_fiscal_year(text: str) -> str:
    def repl(m: re.Match[str]) -> str:
        a, b = int(m.group(1)), int(m.group(2))
        return " " if (a + 1) % 100 == b else m.group(0)

    return _FY.sub(repl, text)


def fiscal_year_tokens(d: dt.date) -> list[str]:
    """Compact spellings of the Indian fiscal year (April-March) containing ``d``."""
    start = d.year if d.month >= 4 else d.year - 1
    a, b = start % 100, (start + 1) % 100
    return [f"{start}{start + 1}", f"{start}{b:02d}", f"{a:02d}{b:02d}"]


def normalize_invoice_number(
    raw: str | None, strip_fiscal_year: bool = True, fy_hint: dt.date | None = None
) -> str:
    """Canonical form: upper case, no separators, no leading zeros, no FY marker.

    'ABC/24-25/0042', 'abc-0042', 'ABC 42' and 'ABC/2024-25/42' all become 'ABC42'.
    With ``fy_hint`` (the invoice date), a squashed FY such as 'ABC24250042' is
    also recognised.
    """
    if not raw:
        return ""
    s = raw.upper().strip()
    if strip_fiscal_year:
        s = _strip_fiscal_year(s)
        if fy_hint is not None:
            squashed = re.sub(r"[^0-9A-Z]", "", s)
            for token in fiscal_year_tokens(fy_hint):
                m = re.search(rf"(?<=[A-Z]){token}(?=\d)|^{token}(?=[A-Z])", squashed)
                if m:
                    s = squashed[: m.start()] + " " + squashed[m.end() :]
                    break
    joined = "".join(p for p in re.split(r"[^0-9A-Z]+", s) if p)
    return re.sub(r"(?<![0-9])0+(?=[0-9])", "", joined)  # leading zeros of every digit run


_OCR_FOLD = str.maketrans(
    {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "S": "5", "B": "8", "Z": "2", "G": "6"}
)


def ocr_fold(normalised: str) -> str:
    """Fold characters OCR confuses with digits, then re-strip leading zeros.

    Only for comparing two numbers; never shown to the user.
    """
    folded = normalised.translate(_OCR_FOLD)
    return re.sub(r"(?<![0-9])0+(?=[0-9])", "", folded)


def digits_of(raw: str | None) -> str:
    return re.sub(r"\D", "", raw or "").lstrip("0")


_SUFFIXES = re.compile(r"\b(PVT|PRIVATE|LTD|LIMITED|LLP|CO|COMPANY|AND|THE|M/S|MS)\b\.?")


def normalize_name(name: str | None) -> str:
    s = re.sub(r"^\s*M\s*/\s*S\b\.?", " ", (name or "").upper()).replace("&", " AND ")
    s = re.sub(r"[^A-Z0-9 ]", " ", s)
    s = _SUFFIXES.sub(" ", s)
    return " ".join(s.split())
