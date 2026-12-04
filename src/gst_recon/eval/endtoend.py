"""End-to-end benchmark: extract every synthetic document, then reconcile the
extracted books against GSTR-2B and score against the planted labels.

Uses the production path (`extract_document`) with the configured `llm.mode`,
so ITC caught here reflects extraction errors as well as matching.
"""

from __future__ import annotations

import json
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from gst_recon.core.config import Settings
from gst_recon.core.logging import get_logger
from gst_recon.core.models import Invoice
from gst_recon.eval.extraction import peak_rss_mb
from gst_recon.eval.matching import run_matching_benchmark
from gst_recon.eval.metrics import FieldScores
from gst_recon.extract.llm import InvoiceLlm
from gst_recon.extract.pipeline import extract_document
from gst_recon.ingest.loader import ingest_file
from gst_recon.match.classifier import PairClassifier
from gst_recon.ocr import get_engine
from gst_recon.review.corrections import review_reasons

log = get_logger("eval.e2e")


@dataclass
class EndToEnd:
    books: dict[str, Invoice] = field(default_factory=dict)
    scores: FieldScores = field(default_factory=FieldScores)
    by_capture: dict[str, FieldScores] = field(default_factory=lambda: defaultdict(FieldScores))
    seconds: list[float] = field(default_factory=list)
    llm_calls: int = 0
    needs_review: int = 0
    failures: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        n = len(self.seconds)
        s = sorted(self.seconds)
        return {
            "documents": n,
            "failures": self.failures,
            "extraction": self.scores.as_dict(),
            "extraction_by_capture": {
                c: sc.overall.as_dict() | {"line_f1": round(sc.lines.f1, 4)}
                for c, sc in sorted(self.by_capture.items())
            },
            "seconds_per_invoice": {
                "median": round(statistics.median(s), 2) if n else None,
                "p95": round(s[min(n - 1, int(0.95 * n))], 2) if n else None,
                "total": round(sum(s), 1),
            },
            "llm_share": round(self.llm_calls / n, 4) if n else None,
            "review_share": round(self.needs_review / n, 4) if n else None,
            "peak_rss_mb": round(peak_rss_mb(), 1),
        }


def run_end_to_end(
    settings: Settings,
    dataset_dir: Path,
    llm: InvoiceLlm | None,
    classifier: PairClassifier | None,
    limit: int | None = None,
) -> dict[str, Any]:
    engine = get_engine(settings.ocr)
    e2e = EndToEnd()
    truths = [json.loads(p.read_text()) for p in sorted((dataset_dir / "truth").glob("*.json"))]
    truths = truths[:limit] if limit else truths
    threshold = settings.review.field_confidence_threshold
    for n, t in enumerate(truths, start=1):
        truth = Invoice.model_validate(t["invoice"])
        start = time.perf_counter()
        try:
            doc = ingest_file(dataset_dir / t["file"], settings, engine)
            result = extract_document(doc, settings, llm)
        except Exception as exc:  # recorded, not hidden
            log.exception("failed on %s", t["doc_id"])
            e2e.failures.append(f"{t['doc_id']}: {type(exc).__name__}: {exc}")
            continue
        secs = time.perf_counter() - start
        e2e.seconds.append(secs)
        e2e.books[t["doc_id"]] = result.invoice
        e2e.llm_calls += any(
            ev.source.value == "llm" and getattr(result.invoice, f) is not None
            for f, ev in result.evidence.items()
        )
        e2e.needs_review += bool(review_reasons(result, threshold))
        if not t.get("duplicate_of"):
            e2e.scores.add(result.invoice, truth)
            e2e.by_capture[t["capture"]].add(result.invoice, truth)
        log.info("[%d/%d] %s %s %.1fs", n, len(truths), t["doc_id"], t["capture"], secs)
    out = e2e.summary()
    if not limit:  # matching labels cover every book, so only score a full run
        out["matching"] = run_matching_benchmark(settings, dataset_dir, classifier, e2e.books)
    return out
