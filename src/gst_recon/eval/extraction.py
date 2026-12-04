"""Extraction benchmark on the synthetic set, with ablations.

Each document is OCR'd once and sent to the LLM once; three modes are scored
from the same outputs so the comparison is fair:

* ``regex_only``     deterministic extractors (regex + table parser), no model
* ``llm_only``       raw model output (no regex cross-check, no GSTIN repair)
* ``llm_regex_val``  llm.mode=always: LLM + regex + checksum/arithmetic rules
* ``llm_fallback``   llm.mode=fallback: model only where the deterministic result
                     fails a check (its time counts the model only when used)
"""

from __future__ import annotations

import json
import resource
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from gst_recon.core.config import Settings
from gst_recon.core.logging import get_logger
from gst_recon.core.models import Invoice
from gst_recon.eval.metrics import FieldScores
from gst_recon.extract.llm import InvoiceLlm
from gst_recon.extract.merge import llm_line_items, merge
from gst_recon.extract.pipeline import deterministic_ok, llm_request
from gst_recon.extract.regex import extract_regex, parse_date
from gst_recon.extract.schema import LlmInvoice
from gst_recon.extract.table import parse_line_items
from gst_recon.ingest.loader import ingest_file
from gst_recon.ocr import get_engine
from gst_recon.ocr.layout import document_text
from gst_recon.validate.states import state_code_from_text

log = get_logger("eval.extraction")
MODES = ("regex_only", "llm_only", "llm_regex_val", "llm_fallback")


def raw_llm_invoice(llm: LlmInvoice) -> Invoice:
    """The model's answer taken at face value (for the llm_only ablation)."""

    def amt(v: float | None) -> Any:
        return None if v is None else v

    return Invoice(
        supplier_name=llm.supplier_name,
        supplier_gstin=(llm.supplier_gstin or None),
        buyer_gstin=(llm.buyer_gstin or None),
        invoice_number=llm.invoice_number,
        invoice_date=parse_date(llm.invoice_date) if llm.invoice_date else None,
        place_of_supply=state_code_from_text(llm.place_of_supply),
        taxable_value=amt(llm.taxable_value),
        cgst=amt(llm.cgst),
        sgst=amt(llm.sgst),
        igst=amt(llm.igst),
        cess=amt(llm.cess),
        total=amt(llm.total),
        line_items=llm_line_items(llm),
    )


def peak_rss_mb() -> float:
    """Peak resident memory of this process (Linux reports KiB)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


@dataclass
class ExtractionBenchmark:
    scores: dict[str, FieldScores] = field(
        default_factory=lambda: {m: FieldScores() for m in MODES}
    )
    by_capture: dict[str, dict[str, FieldScores]] = field(
        default_factory=lambda: defaultdict(lambda: {m: FieldScores() for m in MODES})
    )
    seconds_total: list[float] = field(default_factory=list)
    seconds_ocr: list[float] = field(default_factory=list)
    seconds_llm: list[float] = field(default_factory=list)
    seconds_fallback: list[float] = field(default_factory=list)
    fallback_llm_calls: int = 0
    review_docs: int = 0
    review_fields: int = 0
    fields_total: int = 0
    # Calibration of the review threshold (llm_regex_val mode):
    wrong_flagged: int = 0  # wrong values the review queue would catch
    wrong_accepted: int = 0  # wrong values that would pass without review
    flagged_correct: int = 0  # correct values sent to review anyway
    low_by_field: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    errors: list[dict[str, Any]] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        def pct(xs: list[float], q: float) -> float | None:
            if not xs:
                return None
            s = sorted(xs)
            return round(s[min(len(s) - 1, int(q * len(s)))], 2)

        n = len(self.seconds_total)
        return {
            "documents": n,
            "modes": {m: s.as_dict() for m, s in self.scores.items() if s.docs},
            "by_capture": {
                c: {
                    m: s.overall.as_dict() | {"line_f1": round(s.lines.f1, 4)}
                    for m, s in modes.items()
                    if s.docs
                }
                for c, modes in sorted(self.by_capture.items())
            },
            "seconds_per_invoice": {
                "median": round(statistics.median(self.seconds_total), 2) if n else None,
                "p95": pct(self.seconds_total, 0.95),
                "ocr_median": round(statistics.median(self.seconds_ocr), 2) if n else None,
                "llm_median": (
                    round(statistics.median(self.seconds_llm), 2) if self.seconds_llm else None
                ),
                "fallback_mode_median": (
                    round(statistics.median(self.seconds_fallback), 2)
                    if self.seconds_fallback
                    else None
                ),
                "fallback_mode_p95": pct(self.seconds_fallback, 0.95),
                "fallback_mode_llm_share": (
                    round(self.fallback_llm_calls / n, 4) if self.seconds_fallback else None
                ),
            },
            "review": {
                "wrong_values_flagged": self.wrong_flagged,
                "wrong_values_accepted": self.wrong_accepted,
                "correct_values_flagged": self.flagged_correct,
                "flagged_by_field": dict(sorted(self.low_by_field.items())),
                "share_of_invoices": round(self.review_docs / n, 4) if n else None,
                "share_of_fields": (
                    round(self.review_fields / self.fields_total, 4) if self.fields_total else None
                ),
            },
            "peak_rss_mb": round(peak_rss_mb(), 1),
        }


def select_truths(
    dataset_dir: Path, limit: int | None = None, per_capture: int | None = None
) -> list[dict[str, Any]]:
    truths = [json.loads(p.read_text()) for p in sorted((dataset_dir / "truth").glob("*.json"))]
    truths = [t for t in truths if not t.get("duplicate_of")]  # same invoice twice adds nothing
    if per_capture:
        picked: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for t in truths:
            if len(picked[t["capture"]]) < per_capture:
                picked[t["capture"]].append(t)
        truths = [t for group in picked.values() for t in group]
    return truths[:limit] if limit else truths


def run_extraction_benchmark(
    settings: Settings, dataset_dir: Path, llm: InvoiceLlm | None, truths: list[dict[str, Any]]
) -> ExtractionBenchmark:
    engine = get_engine(settings.ocr)
    bench = ExtractionBenchmark()
    threshold = settings.review.field_confidence_threshold
    for n, t in enumerate(truths, start=1):
        truth = Invoice.model_validate(t["invoice"])
        start = time.perf_counter()
        doc = ingest_file(dataset_dir / t["file"], settings, engine)
        pages = doc.page_texts
        text = document_text(pages)
        rx = extract_regex(text, settings.business.gstin)
        lines = parse_line_items(text, settings.validate_.allowed_gst_rates)
        regex_inv, _ = merge(None, rx, pages, text, settings, table_lines=lines)
        ocr_s = time.perf_counter() - start
        llm_out = llm.extract(*llm_request(text, rx.taxable_value, lines)) if llm else None
        final, evidence = merge(
            llm_out.invoice if llm_out else None, rx, pages, text, settings, table_lines=lines
        )
        total_s = time.perf_counter() - start

        preds = {"llm_regex_val": final, "regex_only": regex_inv}
        if llm_out:
            preds["llm_only"] = raw_llm_invoice(llm_out.invoice)
            bench.seconds_llm.append(llm_out.seconds)
            det_ok = deterministic_ok(regex_inv)
            preds["llm_fallback"] = regex_inv if det_ok else final
            bench.seconds_fallback.append(ocr_s if det_ok else total_s)
            bench.fallback_llm_calls += not det_ok
        wrong_final: list[str] = []
        for mode, pred in preds.items():
            wrong = bench.scores[mode].add(pred, truth)
            if mode == "llm_regex_val":
                wrong_final = list(wrong)
            bench.by_capture[t["capture"]][mode].add(pred, truth)
            if mode == "llm_regex_val" and wrong:
                bench.errors.append(
                    {
                        "doc_id": t["doc_id"],
                        "capture": t["capture"],
                        "layout": t["layout"],
                        "wrong": wrong,
                    }
                )
        low = [
            f
            for f, ev in evidence.items()
            if ev.confidence < threshold and getattr(truth, f) is not None
        ]
        bench.review_fields += len(low)
        for f in low:
            bench.low_by_field[f] += 1
        bench.wrong_flagged += sum(1 for f in wrong_final if f in low)
        bench.wrong_accepted += sum(1 for f in wrong_final if f not in low)
        bench.flagged_correct += sum(1 for f in low if f not in wrong_final)
        bench.fields_total += sum(1 for f in evidence if getattr(truth, f) is not None)
        bench.review_docs += bool(low)
        bench.seconds_total.append(total_s)
        bench.seconds_ocr.append(ocr_s)
        log.info("[%d/%d] %s %s %.1fs", n, len(truths), t["doc_id"], t["capture"], total_s)
    return bench
