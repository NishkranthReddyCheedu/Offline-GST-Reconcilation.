"""Offline test: run the pipeline with every socket blocked.

Phase 0 covers config -> DB -> repository through the CLI. Each later phase
extends this test with its stage, ending with the full pipeline in Phase 8.
The autouse guard in conftest is already active; this test also asserts that
nothing tried to connect, so a swallowed NetworkAccessError cannot hide a call.
"""

from __future__ import annotations

import datetime as dt
import os

import pytest
from typer.testing import CliRunner

from gst_recon.cli import app
from gst_recon.core.models import Invoice
from gst_recon.core.offline import network_guard
from gst_recon.db import Repository, connect, init_db


@pytest.mark.allow_network  # we install our own guard to inspect its records
def test_pipeline_runs_with_network_blocked(tmp_path):
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        f"paths:\n  db_path: {tmp_path / 'db.sqlite3'}\n  log_file: {tmp_path / 'x.log'}\n"
    )
    with network_guard() as attempts:
        result = CliRunner().invoke(
            app, ["db", "init"], env={**os.environ, "GST_RECON_CONFIG": str(cfg)}
        )
        assert result.exit_code == 0, result.output

        conn = connect(tmp_path / "db.sqlite3")
        init_db(conn)
        repo = Repository(conn)
        inv_id = repo.add_invoice(
            Invoice(invoice_number="SYN-1", invoice_date=dt.date(2024, 4, 1), total="10")
        )
        assert repo.get_invoice(inv_id).invoice_number == "SYN-1"
        conn.close()

    assert attempts == [], f"network access attempted: {attempts}"
