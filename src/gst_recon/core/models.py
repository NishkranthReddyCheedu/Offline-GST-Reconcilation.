"""Typed domain models shared by every pipeline stage.

Money is held as `Decimal` rounded to paise. Floats never touch tax amounts.
In SQLite, money is stored as integer paise (see `gst_recon.db`).
"""

from __future__ import annotations

import datetime as dt
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from enum import StrEnum
from typing import Annotated, Any

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, PlainSerializer

PAISA = Decimal("0.01")


def to_money(value: Any) -> Decimal:
    """Convert int/str/float/Decimal to a Decimal rounded half-up to paise."""
    if isinstance(value, Decimal):
        d = value
    elif isinstance(value, float):
        d = Decimal(repr(value))  # repr avoids binary-float artefacts
    elif isinstance(value, int | str) and not isinstance(value, bool):
        try:
            d = Decimal(str(value).replace(",", "").strip())
        except InvalidOperation as exc:
            raise ValueError(f"not a money amount: {value!r}") from exc
    else:
        raise ValueError(f"cannot convert {type(value).__name__} to money")
    if not d.is_finite():
        raise ValueError(f"money must be finite, got {value!r}")
    return d.quantize(PAISA, rounding=ROUND_HALF_UP)


def money_to_paise(value: Decimal) -> int:
    return int((to_money(value) * 100).to_integral_value())


def paise_to_money(paise: int) -> Decimal:
    return (Decimal(paise) / 100).quantize(PAISA)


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


Money = Annotated[
    Decimal,
    BeforeValidator(to_money),
    PlainSerializer(lambda d: str(d), return_type=str, when_used="json"),
]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


# --------------------------------------------------------------------------- ingest / ocr


class TextSource(StrEnum):
    TEXT_LAYER = "text_layer"
    OCR = "ocr"


class BBox(_Model):
    x0: float
    y0: float
    x1: float
    y1: float


class OcrWord(_Model):
    text: str
    confidence: float = Field(ge=0, le=100)  # 100 for text-layer words
    bbox: BBox
    line_no: int = 0
    block_no: int = 0


class PageText(_Model):
    page_no: int = Field(ge=1)
    source: TextSource
    width: float
    height: float
    words: list[OcrWord] = Field(default_factory=list)

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)


# --------------------------------------------------------------------------- invoices


class LineItem(_Model):
    description: str | None = None
    hsn_sac: str | None = None
    quantity: Decimal | None = None
    rate: Money | None = None
    taxable_value: Money | None = None
    gst_rate: Decimal | None = None  # percent, e.g. 18
    cgst: Money | None = None
    sgst: Money | None = None
    igst: Money | None = None
    cess: Money | None = None


class Invoice(_Model):
    """A purchase invoice as recorded in the books (extracted or ground truth)."""

    supplier_name: str | None = None
    supplier_gstin: str | None = None
    buyer_gstin: str | None = None
    invoice_number: str | None = None
    invoice_date: dt.date | None = None
    place_of_supply: str | None = None  # two-digit state code
    line_items: list[LineItem] = Field(default_factory=list)
    taxable_value: Money | None = None
    cgst: Money | None = None
    sgst: Money | None = None
    igst: Money | None = None
    cess: Money | None = None
    total: Money | None = None

    @property
    def total_tax(self) -> Decimal:
        return sum(
            (v for v in (self.cgst, self.sgst, self.igst, self.cess) if v is not None),
            Decimal("0.00"),
        )


INVOICE_FIELDS: tuple[str, ...] = (
    "supplier_name",
    "supplier_gstin",
    "buyer_gstin",
    "invoice_number",
    "invoice_date",
    "place_of_supply",
    "taxable_value",
    "cgst",
    "sgst",
    "igst",
    "cess",
    "total",
)


class FieldSource(StrEnum):
    LLM = "llm"
    REGEX = "regex"
    HUMAN = "human"
    GROUND_TRUTH = "ground_truth"


class FieldEvidence(_Model):
    """How confident we are in one extracted header field, and why."""

    field: str
    confidence: float = Field(ge=0, le=1)
    source: FieldSource
    ocr_confidence: float | None = Field(default=None, ge=0, le=1)
    regex_agrees: bool | None = None
    validation_ok: bool | None = None
    notes: list[str] = Field(default_factory=list)


class Severity(StrEnum):
    ERROR = "error"
    WARNING = "warning"


class ValidationIssue(_Model):
    code: str
    message: str
    severity: Severity = Severity.ERROR
    field: str | None = None
    line_no: int | None = None


class ExtractionResult(_Model):
    invoice: Invoice
    evidence: dict[str, FieldEvidence] = Field(default_factory=dict)
    issues: list[ValidationIssue] = Field(default_factory=list)
    seconds: float | None = None

    @property
    def needs_review(self) -> bool:
        return any(i.severity == Severity.ERROR for i in self.issues)


# --------------------------------------------------------------------------- GSTR-2B


class Gstr2bInvoice(_Model):
    """One B2B invoice row from GSTR-2B (flattened from the portal JSON)."""

    supplier_gstin: str
    supplier_name: str | None = None
    invoice_number: str
    invoice_date: dt.date
    invoice_value: Money
    place_of_supply: str | None = None
    reverse_charge: bool = False
    taxable_value: Money
    igst: Money = Decimal("0.00")
    cgst: Money = Decimal("0.00")
    sgst: Money = Decimal("0.00")
    cess: Money = Decimal("0.00")
    itc_available: bool = True
    return_period: str | None = None  # MMYYYY

    @property
    def total_tax(self) -> Decimal:
        return self.igst + self.cgst + self.sgst + self.cess


# --------------------------------------------------------------------------- matching


class MatchStatus(StrEnum):
    MATCHED = "matched"
    MATCHED_WITH_DIFFERENCES = "matched_with_differences"
    MISSING_IN_2B = "missing_in_2b"
    IN_2B_NOT_IN_BOOKS = "in_2b_not_in_books"
    WRONG_GSTIN = "wrong_gstin"
    DUPLICATE = "duplicate"


class MatchStage(StrEnum):
    EXACT = "exact"
    FUZZY = "fuzzy"
    ML = "ml"
    HUMAN = "human"


class MatchResult(_Model):
    """Reconciliation outcome for one book invoice or one unmatched GSTR-2B row.

    Keys are strings so that synthetic document ids and database row ids both fit.
    """

    status: MatchStatus
    book_key: str | None = None
    gstr2b_key: str | None = None
    stage: MatchStage | None = None
    score: float | None = Field(default=None, ge=0, le=1)
    differing_fields: list[str] = Field(default_factory=list)
    differences: dict[str, tuple[str | None, str | None]] = Field(default_factory=dict)
    itc_at_risk: Money = Decimal("0.00")
    duplicate_of: str | None = None
    note: str | None = None
