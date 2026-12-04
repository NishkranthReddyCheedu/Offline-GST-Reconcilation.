from gst_recon.core.models import Invoice
from gst_recon.eval.extraction import raw_llm_invoice, run_extraction_benchmark
from gst_recon.extract.llm import LlmOutput
from gst_recon.extract.pipeline import extract_document
from gst_recon.extract.schema import LlmInvoice, LlmLine
from gst_recon.ingest.loader import ingest_file
from tests.fixtures import sample_pdf


class EchoLlm:
    """Returns the ground truth with one planted error, like an imperfect model."""

    def __init__(self, inv: Invoice, wrong_total: float | None = None):
        self.inv = inv
        self.wrong_total = wrong_total
        self.calls = 0

    def extract(self, document_text: str, include_lines: bool = True) -> LlmOutput:
        self.calls += 1
        i = self.inv
        data = LlmInvoice(
            supplier_name=i.supplier_name,
            supplier_gstin=i.supplier_gstin,
            buyer_gstin=i.buyer_gstin,
            invoice_number=i.invoice_number,
            invoice_date=i.invoice_date.isoformat(),
            place_of_supply=i.place_of_supply,
            taxable_value=float(i.taxable_value),
            cgst=float(i.cgst) if i.cgst else None,
            sgst=float(i.sgst) if i.sgst else None,
            igst=float(i.igst) if i.igst else None,
            cess=float(i.cess) if i.cess else None,
            total=self.wrong_total if self.wrong_total is not None else float(i.total),
            line_items=[
                LlmLine(
                    description=li.description,
                    hsn_sac=li.hsn_sac,
                    qty=float(li.quantity),
                    rate=float(li.rate),
                    taxable_value=float(li.taxable_value),
                    gst_rate=float(li.gst_rate),
                )
                for li in i.line_items
            ],
        )
        return LlmOutput(invoice=data, seconds=0.0, prompt_tokens=0, completion_tokens=0)


def test_extract_document_corrects_llm_with_regex(tmp_path, settings):
    path, si = sample_pdf(tmp_path, layout="letterhead")
    doc = ingest_file(path, settings, None)
    llm = EchoLlm(si.invoice, wrong_total=1.0)
    result = extract_document(doc, settings, llm)
    inv = result.invoice
    assert llm.calls == 1
    assert inv.total == si.invoice.total  # regex + arithmetic beat the wrong LLM total
    assert inv.supplier_gstin == si.invoice.supplier_gstin
    assert len(inv.line_items) == len(si.invoice.line_items)
    assert result.evidence["total"].regex_agrees is False
    assert result.evidence["invoice_number"].confidence >= 0.9


def test_extraction_benchmark_modes(tmp_path, settings):
    import json

    path, si = sample_pdf(tmp_path, layout="modern", intra=False)
    truth = {
        "doc_id": "T1",
        "file": path.name,
        "capture": "digital_pdf",
        "layout": "modern",
        "invoice": json.loads(si.invoice.model_dump_json()),
    }
    bench = run_extraction_benchmark(settings, tmp_path, EchoLlm(si.invoice), [truth])
    summary = bench.summary()
    assert summary["documents"] == 1
    assert summary["modes"]["llm_regex_val"]["overall"]["f1"] == 1.0
    assert summary["modes"]["llm_only"]["line_items"]["f1"] == 1.0
    assert summary["modes"]["regex_only"]["line_items"]["f1"] == 1.0  # table parser
    assert summary["modes"]["llm_fallback"]["overall"]["f1"] == 1.0
    assert summary["seconds_per_invoice"]["fallback_mode_llm_share"] == 0.0  # model skipped
    assert summary["peak_rss_mb"] > 0


def test_raw_llm_invoice_keeps_model_values():
    from gst_recon.extract.schema import empty_llm_invoice

    llm = empty_llm_invoice().model_copy(update={"invoice_number": "X", "total": 10.5})
    inv = raw_llm_invoice(llm)
    assert inv.invoice_number == "X" and str(inv.total) == "10.50"


def test_consistent_rules_only_result_is_not_sent_to_review(tmp_path, settings):
    from gst_recon.extract.pipeline import extract_document
    from gst_recon.review.corrections import review_reasons

    path, si = sample_pdf(tmp_path, layout="classic")
    result = extract_document(ingest_file(path, settings, None), settings, None)
    assert result.invoice.invoice_number == si.invoice.invoice_number
    threshold = settings.review.field_confidence_threshold
    assert review_reasons(result, threshold) == []
    ev = result.evidence["invoice_number"]
    assert ev.confidence >= threshold and "consistency checks" in ev.notes[0]


def test_inconsistent_rules_only_result_is_flagged(tmp_path, settings):
    from gst_recon.extract.merge import merge
    from gst_recon.extract.regex import extract_regex
    from gst_recon.ocr.layout import document_text

    path, _ = sample_pdf(tmp_path, layout="classic")
    doc = ingest_file(path, settings, None)
    text = document_text(doc.page_texts)
    rx = extract_regex(text, None)
    _, ev = merge(None, rx, doc.page_texts, text, settings, consistent=False)
    assert ev["invoice_number"].confidence < settings.review.field_confidence_threshold
