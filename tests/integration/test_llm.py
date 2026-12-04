"""Real local-model test: needs the GGUF (`make model`). Skipped in CI (-m "not model")."""

import pytest

from gst_recon.core.config import load_settings
from gst_recon.extract.llm import LlamaCppClient
from gst_recon.extract.pipeline import extract_document
from gst_recon.ingest.loader import ingest_file
from tests.fixtures import sample_pdf

pytestmark = pytest.mark.model


@pytest.fixture(scope="module")
def client():
    s = load_settings()
    if not s.model_path.is_file():
        pytest.skip("model not downloaded")
    return LlamaCppClient(s)


def test_model_extracts_header_fields(client, tmp_path, settings):
    path, si = sample_pdf(tmp_path, layout="classic")
    doc = ingest_file(path, settings, None)
    result = extract_document(doc, settings, client)
    inv = result.invoice
    assert inv.invoice_number == si.invoice.invoice_number
    assert inv.supplier_gstin == si.invoice.supplier_gstin
    assert inv.total == si.invoice.total
    assert result.evidence["total"].regex_agrees is True  # model and regex agreed
