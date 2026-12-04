"""OCR quality check on the synthetic set.

For each document, checks whether key ground-truth values appear in the
page text (after removing spaces and digit-grouping commas). This "field
recall in text" is an upper bound for extraction: a value the OCR did not read
cannot be extracted.
"""

from __future__ import annotations

import json
import re
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from gst_recon.core.config import Settings
from gst_recon.ingest.loader import ingest_file
from gst_recon.ocr import get_engine
from gst_recon.ocr.layout import document_text

KEY_FIELDS = ("supplier_gstin", "buyer_gstin", "invoice_number", "taxable_value", "total")


def _squash(text: str) -> str:
    return re.sub(r"[\s,]", "", text).upper()


@dataclass
class DocOcrResult:
    doc_id: str
    capture: str
    layout: str
    seconds: float
    mean_conf: float
    found: dict[str, bool]


def check_document(
    truth: dict[str, Any], dataset_dir: Path, settings: Settings, engine: Any
) -> DocOcrResult:
    doc = ingest_file(dataset_dir / truth["file"], settings, engine)
    text = _squash(document_text(doc.page_texts))
    inv = truth["invoice"]
    found = {f: inv.get(f) is not None and _squash(str(inv[f])) in text for f in KEY_FIELDS}
    confs = [w.confidence for p in doc.page_texts for w in p.words]
    return DocOcrResult(
        truth["doc_id"],
        truth["capture"],
        truth["layout"],
        doc.seconds,
        statistics.fmean(confs) if confs else 0.0,
        found,
    )


def run_ocr_check(
    settings: Settings, dataset_dir: Path, limit: int | None = None, per_capture: int | None = None
) -> dict[str, Any]:
    engine = get_engine(settings.ocr)
    truths = [json.loads(p.read_text()) for p in sorted((dataset_dir / "truth").glob("*.json"))]
    if per_capture:
        picked: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for t in truths:
            if len(picked[t["capture"]]) < per_capture:
                picked[t["capture"]].append(t)
        truths = [t for group in picked.values() for t in group]
    truths = truths[:limit] if limit else truths
    results = [check_document(t, dataset_dir, settings, engine) for t in truths]
    return summarise(results)


def summarise(results: list[DocOcrResult]) -> dict[str, Any]:
    by_capture: dict[str, list[DocOcrResult]] = defaultdict(list)
    for r in results:
        by_capture[r.capture].append(r)
    summary: dict[str, Any] = {}
    for capture, rs in sorted(by_capture.items()):
        times = sorted(r.seconds for r in rs)
        summary[capture] = {
            "documents": len(rs),
            "field_recall": {
                f: round(sum(r.found[f] for r in rs) / len(rs), 3) for f in KEY_FIELDS
            },
            "all_fields_recall": round(sum(all(r.found.values()) for r in rs) / len(rs), 3),
            "mean_word_conf": round(statistics.fmean(r.mean_conf for r in rs), 1),
            "median_seconds": round(statistics.median(times), 2),
            "p95_seconds": round(times[min(len(times) - 1, int(0.95 * len(times)))], 2),
        }
    return summary
