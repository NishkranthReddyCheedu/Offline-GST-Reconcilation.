"""Review stage: what needs a person's attention, and saving their decisions.

Field corrections and match decisions are stored in the `corrections` table and
kept as labelled training data (see `gst_recon.review.retrain`).
"""

from __future__ import annotations

import datetime as dt
from typing import Any

from gst_recon.core.config import Settings
from gst_recon.core.models import (
    INVOICE_FIELDS,
    ExtractionResult,
    FieldEvidence,
    FieldSource,
    Invoice,
    Severity,
)
from gst_recon.db.repository import Repository
from gst_recon.extract.pipeline import REQUIRED
from gst_recon.match.features import FEATURE_NAMES, pair_features
from gst_recon.validate.rules import field_validity, validate_invoice


def review_reasons(result: ExtractionResult, threshold: float) -> list[str]:
    """Why a person should look at this invoice (empty = nothing flagged)."""
    reasons = [i.message for i in result.issues if i.severity is Severity.ERROR]
    inv = result.invoice
    for name, ev in result.evidence.items():
        if getattr(inv, name, None) is None and name not in REQUIRED:
            continue  # optional field absent (e.g. no cess): nothing to review
        if ev.confidence < threshold:
            reasons.append(f"low confidence in {name} ({ev.confidence:.2f})")
    return reasons


def apply_field_corrections(
    settings: Settings,
    repo: Repository,
    invoice_id: int,
    changes: dict[str, Any],
    today: dt.date | None = None,
) -> Invoice:
    """Save a reviewer's edits: corrections table, new values, re-validation.

    Corrected fields get source=human and confidence 1. The invoice is marked
    reviewed (the reviewer has seen any remaining issues)."""
    before = repo.get_invoice(invoice_id)
    unknown = set(changes) - set(INVOICE_FIELDS)
    if unknown:
        raise ValueError(f"unknown fields {sorted(unknown)}")
    after = Invoice.model_validate({**before.model_dump(), **changes})
    evidence = repo.get_evidence(invoice_id)
    issues = validate_invoice(after, settings, today=today)
    validity = field_validity(after, issues)
    with repo.transaction():
        for name in changes:
            old, new = getattr(before, name), getattr(after, name)
            if old != new:
                repo.add_field_correction(
                    invoice_id,
                    name,
                    None if old is None else str(old),
                    None if new is None else str(new),
                )
            evidence[name] = FieldEvidence(
                field=name,
                confidence=1.0,
                source=FieldSource.HUMAN,
                validation_ok=validity.get(name),
                notes=["confirmed by reviewer" if old == new else "corrected by reviewer"],
            )
        repo.update_invoice(invoice_id, after, status="reviewed")
        repo.save_evidence(invoice_id, evidence, after.model_dump())
        repo.save_issues(invoice_id, issues)
    return after


def record_match_decision(
    settings: Settings,
    repo: Repository,
    invoice_id: int,
    gstr2b_invoice_id: int,
    same_invoice: bool,
    predicted_same: bool,
) -> None:
    """Store a reviewer's decision on a pair, with features for retraining."""
    book = repo.get_invoice(invoice_id)
    row = repo.get_gstr2b_invoice(gstr2b_invoice_id)
    feats = pair_features(book, row, settings.match.strip_fiscal_year_prefix)
    repo.add_match_correction(
        invoice_id,
        gstr2b_invoice_id,
        predicted_same,
        same_invoice,
        dict(zip(FEATURE_NAMES, feats, strict=True)),
    )
