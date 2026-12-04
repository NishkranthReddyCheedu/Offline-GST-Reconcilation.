"""Extraction metrics: field-level precision, recall and F1.

Per document and field, with prediction p and truth t:
* TP: p and t both present and equal (amounts within 1 paisa, invoice numbers
  ignoring case/spaces, names by >= 0.9 similarity)
* FP: p present but not equal to t (including t absent)
* FN: t present but p absent or wrong
Precision = TP / (TP + FP), recall = TP / (TP + FN). Both-absent counts nowhere.

Line items are scored as a set: a predicted line is correct when an unused
truth line has the same taxable value and GST rate.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from gst_recon.core.models import INVOICE_FIELDS, Invoice, LineItem
from gst_recon.extract.merge import same


@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
        }


@dataclass
class FieldScores:
    per_field: dict[str, Counts] = field(default_factory=lambda: defaultdict(Counts))
    lines: Counts = field(default_factory=Counts)
    docs: int = 0
    docs_all_correct: int = 0

    def add(self, pred: Invoice, truth: Invoice) -> list[str]:
        """Score one document; returns the names of wrong fields."""
        wrong = []
        for f in INVOICE_FIELDS:
            p, t = getattr(pred, f), getattr(truth, f)
            c = self.per_field[f]
            if p is None and t is None:
                continue
            if p is not None and t is not None and same(f, p, t):
                c.tp += 1
                continue
            wrong.append(f)
            if p is not None:
                c.fp += 1
            if t is not None:
                c.fn += 1
        self._lines(pred.line_items, truth.line_items)
        self.docs += 1
        self.docs_all_correct += not wrong
        return wrong

    def _lines(self, pred: list[LineItem], truth: list[LineItem]) -> None:
        unused = list(truth)
        for p in pred:
            hit = next((t for t in unused if _line_eq(p, t)), None)
            if hit is not None:
                unused.remove(hit)
                self.lines.tp += 1
            else:
                self.lines.fp += 1
        self.lines.fn += len(unused)

    @property
    def overall(self) -> Counts:
        total = Counts()
        for c in self.per_field.values():
            total.tp += c.tp
            total.fp += c.fp
            total.fn += c.fn
        return total

    def as_dict(self) -> dict[str, Any]:
        return {
            "documents": self.docs,
            "documents_all_fields_correct": self.docs_all_correct,
            "overall": self.overall.as_dict(),
            "per_field": {f: self.per_field[f].as_dict() for f in INVOICE_FIELDS},
            "line_items": self.lines.as_dict(),
        }


def _line_eq(a: LineItem, b: LineItem) -> bool:
    if a.taxable_value is None or b.taxable_value is None:
        return False
    rate_ok = (
        a.gst_rate is not None
        and b.gst_rate is not None
        and Decimal(a.gst_rate) == Decimal(b.gst_rate)
    )
    return abs(a.taxable_value - b.taxable_value) <= Decimal("0.01") and rate_ok
