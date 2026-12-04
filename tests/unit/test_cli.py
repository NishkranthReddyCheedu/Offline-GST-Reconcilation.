import os

from typer.testing import CliRunner

from gst_recon import __version__
from gst_recon.cli import app

runner = CliRunner()


def _env(tmp_path):
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "paths:\n"
        f"  db_path: {tmp_path / 'db.sqlite3'}\n"
        f"  log_file: {tmp_path / 'logs' / 'x.log'}\n"
        f"  models_dir: {tmp_path / 'models'}\n"
    )
    return {**os.environ, "GST_RECON_CONFIG": str(cfg)}


def test_version(tmp_path):
    r = runner.invoke(app, ["version"], env=_env(tmp_path))
    assert r.exit_code == 0, r.output
    assert __version__ in r.output


def test_config_show(tmp_path):
    r = runner.invoke(app, ["config"], env=_env(tmp_path))
    assert r.exit_code == 0, r.output
    assert "validate:" in r.output and "drc01c_threshold_rupees" in r.output


def test_db_init_creates_file(tmp_path):
    r = runner.invoke(app, ["db", "init"], env=_env(tmp_path))
    assert r.exit_code == 0, r.output
    assert (tmp_path / "db.sqlite3").is_file()
    assert (tmp_path / "logs" / "x.log").parent.is_dir()


def test_doctor_reports_missing_model(tmp_path):
    r = runner.invoke(app, ["doctor"], env=_env(tmp_path))
    assert "[MISSING] llm model" in r.output
    assert r.exit_code == 1


def test_bad_config_fails(tmp_path):
    cfg = tmp_path / "bad.yaml"
    cfg.write_text("ocr:\n  engine: nope\n")
    r = runner.invoke(app, ["--config", str(cfg), "version"])
    assert r.exit_code != 0
