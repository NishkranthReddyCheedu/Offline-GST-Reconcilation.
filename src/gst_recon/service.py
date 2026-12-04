"""Application services shared by the CLI and the Streamlit app.

Process invoice files into SQLite, import GSTR-2B, reconcile from the
database, and apply review corrections (kept as training data).
The model and OCR engine are passed in so callers load them once.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from gst_recon.core.config import Settings
from gst_recon.core.logging import get_logger
from gst_recon.db.repository import Repository
from gst_recon.extract.llm import InvoiceLlm
from gst_recon.extract.pipeline import extract_document
from gst_recon.ingest.gstr2b import load_gstr2b
from gst_recon.ingest.loader import (
    IngestedDocument,
    file_sha256,
    ingest_file,
    mean_confidence,
    render_pdf_page,
)
from gst_recon.match.classifier import PairClassifier
from gst_recon.match.engine import Reconciler, ReconResult
from gst_recon.match.itc import ItcSummary, summarise
from gst_recon.ocr.base import OcrEngine
from gst_recon.review.corrections import review_reasons

log = get_logger("service")
PREVIEW_DPI = 110  # page images kept for the review screen


# --------------------------------------------------------------------------- documents


@dataclass
class ProcessOutcome:
    file_name: str
    invoice_id: int | None = None
    document_id: int | None = None
    skipped: bool = False  # same file already processed
    needs_review: bool = False
    seconds: float = 0.0
    error: str | None = None


def _save_preview(doc: IngestedDocument, index: int, out_dir: Path) -> Path:
    page = doc.pages[index]
    if page.image is not None:
        img = page.image
    elif doc.media_type == "pdf":
        img = render_pdf_page(doc.path, index, PREVIEW_DPI)
    else:  # pragma: no cover - images always go through OCR
        img = np.asarray(Image.open(doc.path).convert("RGB"))
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"p{index + 1}.png"
    pil = Image.fromarray(img)
    pil.thumbnail((1400, 1400))
    pil.save(path)
    return path


def process_file(
    path: Path,
    settings: Settings,
    repo: Repository,
    engine: OcrEngine | None,
    llm: InvoiceLlm | None,
    run_id: int | None = None,
) -> ProcessOutcome:
    """Ingest, OCR, extract and validate one file and store everything.

    The same file (by SHA-256) is never processed twice."""
    start = time.perf_counter()
    out = ProcessOutcome(file_name=path.name)
    existing = repo.find_document(file_sha256(path))
    if existing is not None:
        out.skipped = True
        out.document_id = int(existing["id"])
        out.invoice_id = repo.invoice_for_document(out.document_id)
        return out
    try:
        doc = ingest_file(path, settings, engine)
        result = extract_document(doc, settings, llm)
    except Exception as exc:  # one bad file must not stop a batch
        log.exception("failed to process %s", path.name)
        out.error = f"{type(exc).__name__}: {exc}"
        out.seconds = time.perf_counter() - start
        return out

    reasons = review_reasons(result, settings.review.field_confidence_threshold)
    preview_dir = settings.resolve(settings.paths.data_dir) / "pages" / doc.sha256[:16]
    with repo.transaction():
        out.document_id = repo.add_document(
            path.name, str(path), doc.sha256, doc.media_type, len(doc.pages), run_id
        )
        for i, page in enumerate(doc.pages):
            preview = _save_preview(doc, i, preview_dir)
            page_id = repo.add_page(
                out.document_id,
                page.text.page_no,
                page.text.source.value,
                page.text.width,
                page.text.height,
                str(preview),
                mean_confidence(page.text),
            )
            repo.add_words(page_id, page.text.words)
        out.invoice_id = repo.add_invoice(
            result.invoice,
            out.document_id,
            status="needs_review" if reasons else "extracted",
            extraction_seconds=result.seconds,
        )
        repo.save_evidence(out.invoice_id, result.evidence, result.invoice.model_dump())
        repo.save_issues(out.invoice_id, result.issues)
    out.needs_review = bool(reasons)
    out.seconds = time.perf_counter() - start
    return out


# --------------------------------------------------------------------------- GSTR-2B


@dataclass
class Gstr2bImport:
    return_id: int
    n_invoices: int
    already_imported: bool
    skipped_sections: dict[str, int] = field(default_factory=dict)


def import_gstr2b(path: Path, repo: Repository) -> Gstr2bImport:
    parsed = load_gstr2b(path)
    existing = repo.find_gstr2b_return(parsed.sha256)
    if existing is not None:
        return Gstr2bImport(existing, len(repo.list_gstr2b_ids(existing)), True)
    with repo.transaction():
        rid = repo.add_gstr2b_return(
            parsed.buyer_gstin, parsed.return_period, parsed.sha256, path.name
        )
        for inv in parsed.invoices:
            repo.add_gstr2b_invoice(rid, inv)
    return Gstr2bImport(rid, len(parsed.invoices), False, parsed.skipped_sections)


# --------------------------------------------------------------------------- reconcile


@dataclass
class Reconciliation:
    run_id: int
    result: ReconResult
    summary: ItcSummary


def reconcile_db(
    settings: Settings,
    repo: Repository,
    classifier: PairClassifier | None,
    return_id: int | None = None,
) -> Reconciliation:
    """Reconcile every invoice in the books against one GSTR-2B return
    (default: all imported rows), honouring human match decisions."""
    books = {str(i): repo.get_invoice(i) for i in repo.list_invoice_ids()}
    rows = {str(i): repo.get_gstr2b_invoice(i) for i in repo.list_gstr2b_ids(return_id)}
    confirmed, rejected = repo.match_decisions()
    result = Reconciler(settings, classifier).reconcile(
        books,
        rows,
        confirmed={(str(a), str(b)) for a, b in confirmed},
        rejected={(str(a), str(b)) for a, b in rejected},
    )
    summary = summarise(result.results, books, rows, settings.itc)
    run_id = repo.start_run("match", {"return_id": return_id})
    repo.save_matches(run_id, result.results)
    repo.finish_run(run_id, json.dumps(summary.as_dict()))
    return Reconciliation(run_id, result, summary)


def load_classifier(settings: Settings) -> PairClassifier | None:
    path = settings.resolve(settings.match.ml.model_path)
    if not path.is_file():
        return None
    try:
        return PairClassifier.load(path)
    except ValueError as exc:
        log.warning("ignoring pair classifier: %s", exc)
        return None
