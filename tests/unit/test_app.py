"""Smoke tests for the Streamlit app with AppTest (no browser, no server)."""

from pathlib import Path

import pytest
import yaml

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from gst_recon.db import Repository, connect, init_db
from gst_recon.service import import_gstr2b, process_file, reconcile_db
from tests.fixtures import sample_pdf
from tests.unit.test_service import gstr2b_file

APP = Path(__file__).resolve().parents[2] / "src/gst_recon/app/streamlit_app.py"


@pytest.fixture
def app_env(tmp_path, monkeypatch, settings):
    import streamlit as st

    st.cache_resource.clear()
    cfg = tmp_path / "app.yaml"
    cfg.write_text(
        yaml.safe_dump(
            {
                "paths": {k: str(v) for k, v in settings.paths.model_dump().items()},
                "privacy": {"block_network": False},  # pytest's autouse guard is already active
                "llm": {"filename": "absent.gguf"},
                "match": {"ml": {"model_path": str(tmp_path / "none.joblib")}},
            }
        )
    )
    monkeypatch.setenv("GST_RECON_CONFIG", str(cfg))
    from gst_recon.core.config import load_settings

    s = load_settings(cfg)
    conn = connect(s.resolve(s.paths.db_path))
    init_db(conn)
    yield s, Repository(conn)
    conn.close()


def run(page: str) -> AppTest:
    at = AppTest.from_file(str(APP), default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    if page != "Add files":
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, at.exception
    return at


def test_empty_database_pages(app_env):
    at = run("Add files")
    assert any("Add invoices" in h.value for h in at.header)
    assert any("not give tax advice" in c.value for c in at.sidebar.caption)
    at = run("Review")
    assert any("No invoices yet" in i.value for i in at.info)
    at = run("Reconcile")
    assert any("import a GSTR-2B" in i.value for i in at.info)
    at = run("Export")
    assert any("reconciliation first" in i.value for i in at.info)


def test_review_reconcile_export_with_data(app_env, tmp_path):
    s, repo = app_env
    path, si = sample_pdf(tmp_path)
    out = process_file(path, s, repo, engine=None, llm=None)
    import_gstr2b(gstr2b_file(tmp_path, si, inum="OTHER/9"), repo)
    reconcile_db(s, repo, None)

    at = run("Review")
    at.toggle[0].set_value(False).run()
    assert not at.exception, at.exception
    assert at.dataframe  # invoice table shown
    assert at.text_input  # editable fields
    at.text_input[0].set_value("Corrected Supplier")
    at.button[0].click().run()  # form submit
    assert not at.exception, at.exception
    assert repo.get_invoice(out.invoice_id).supplier_name == "Corrected Supplier"

    at = run("Reconcile")
    assert any(m.label == "ITC at risk" for m in at.metric)
    # unmatched pair -> manual link section
    link = [b for b in at.button if b.label == "These are the same invoice"]
    assert link
    link[0].click().run()
    assert not at.exception, at.exception
    confirmed, _ = repo.match_decisions()
    assert len(confirmed) == 1

    at = run("Export")
    at.button[0].click().run()
    assert not at.exception, at.exception
    assert any("verify by importing into TallyPrime" in w.value for w in at.warning)
    exports = list((s.resolve(s.paths.output_dir)).glob("export-*/exception_register.xlsx"))
    assert exports
