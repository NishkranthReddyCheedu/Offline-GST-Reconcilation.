"""Offline proof: the whole pipeline runs with every socket blocked.

synth -> train-matcher -> process (text layer + Tesseract OCR) -> import-2b ->
match -> export, all through the CLI, under a network guard that records any
attempt. The test fails if anything tried to connect, so a swallowed
NetworkAccessError cannot hide a call. `test_full_pipeline_with_model` repeats
it with the local LLM loaded (needs `make model`).
"""

from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

from gst_recon.cli import app
from gst_recon.core.config import load_settings
from gst_recon.core.models import Invoice
from gst_recon.core.offline import network_guard
from gst_recon.db import Repository, connect, init_db

N_DOCS = 9


def _config(
    tmp_path: Path, synthetic: dict[str, Any] | None = None, models_dir: Path | None = None
) -> Path:
    data = tmp_path / "data"
    cfg = {
        "paths": {
            "data_dir": str(data),
            "db_path": str(data / "db.sqlite3"),
            "output_dir": str(data / "output"),
            "log_file": str(data / "x.log"),
            "models_dir": str(models_dir or tmp_path / "models"),
        },
        "synthetic": {
            "n_invoices": N_DOCS,
            "output_dir": str(data / "synthetic"),
            **(synthetic or {}),
        },
        "match": {"ml": {"model_path": str(tmp_path / "clf" / "pair.joblib")}},
    }
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def _run(cfg: Path, *args: str) -> str:
    result = CliRunner().invoke(
        app, ["--config", str(cfg), *args], env={**os.environ, "GST_RECON_CONFIG": str(cfg)}
    )
    assert result.exit_code == 0, f"{args}: {result.output}"
    return result.stdout  # logs go to stderr


@pytest.mark.allow_network  # we install our own guard to inspect its records
def test_storage_runs_with_network_blocked(tmp_path):
    cfg = _config(tmp_path)
    with network_guard() as attempts:
        _run(cfg, "db", "init")
        conn = connect(tmp_path / "data" / "db.sqlite3")
        init_db(conn)
        repo = Repository(conn)
        inv_id = repo.add_invoice(
            Invoice(invoice_number="SYN-1", invoice_date=dt.date(2024, 4, 1), total="10")
        )
        assert repo.get_invoice(inv_id).invoice_number == "SYN-1"
        conn.close()
    assert attempts == [], f"network access attempted: {attempts}"


def _pipeline(tmp_path: Path, cfg: Path, process_args: list[str]) -> dict[str, Any]:
    data = tmp_path / "data"
    with network_guard() as attempts:
        manifest = json.loads(_run(cfg, "synth"))
        _run(cfg, "train-matcher")
        _run(cfg, "process", str(data / "synthetic" / "invoices"), *process_args)
        _run(cfg, "import-2b", str(data / "synthetic" / "gstr2b.json"))
        summary = json.loads(_run(cfg, "match").split("NOTE:")[0])
        _run(cfg, "export", "--out", str(data / "exports"))
    assert attempts == [], f"network access attempted: {attempts}"
    return {"manifest": manifest, "summary": summary}


@pytest.mark.slow
@pytest.mark.tesseract
@pytest.mark.allow_network
def test_full_pipeline_with_network_blocked(tmp_path):
    cfg = _config(tmp_path)
    out = _pipeline(tmp_path, cfg, ["--no-llm"])
    manifest = out["manifest"]
    assert {"scanned_pdf", "phone_photo"} <= set(manifest["captures"])  # OCR path exercised

    s = load_settings(cfg)
    conn = connect(s.resolve(s.paths.db_path))
    repo = Repository(conn)
    assert repo.count("invoices") == manifest["n_documents"]
    assert repo.count("ocr_words") > 0
    sources = {r[0] for r in conn.execute("SELECT DISTINCT source FROM pages")}
    assert sources == {"text_layer", "ocr"}
    assert repo.count("matches") > 0
    conn.close()
    exports = list((tmp_path / "data" / "exports").glob("export-*"))
    assert len(exports) == 1
    assert (exports[0] / "exception_register.xlsx").is_file()
    assert (exports[0] / "tally_purchase_vouchers.xml").is_file()
    assert sum(out["summary"]["count_by_status"].values()) >= manifest["n_documents"]


@pytest.mark.model
@pytest.mark.slow
@pytest.mark.allow_network
def test_full_pipeline_with_model(tmp_path):
    real = load_settings()
    if not real.model_path.is_file():
        pytest.skip("model not downloaded")
    cfg = _config(
        tmp_path,
        synthetic={
            "n_invoices": 3,
            "capture_mix": {"digital_pdf": 1.0, "scanned_pdf": 0.0, "phone_photo": 0.0},
        },
        models_dir=real.model_path.parent,
    )
    out = _pipeline(tmp_path, cfg, [])
    assert sum(out["summary"]["count_by_status"].values()) >= 3
