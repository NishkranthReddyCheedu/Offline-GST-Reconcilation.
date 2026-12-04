import json

import pytest
import yaml
from typer.testing import CliRunner

from gst_recon.cli import app
from gst_recon.eval.report import hardware, write_report
from gst_recon.synthetic.generate import generate_dataset


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    from gst_recon.core.config import load_settings

    root = tmp_path_factory.mktemp("bench")
    s = load_settings(
        overrides={
            "synthetic": {
                "n_invoices": 30,
                "output_dir": str(root / "d"),
                "capture_mix": {"digital_pdf": 1.0, "scanned_pdf": 0.0, "phone_photo": 0.0},
            }
        }
    )
    generate_dataset(s, out_dir=root / "d")
    return root


def test_hardware_has_basics():
    hw = hardware()
    assert hw["python"] and hw["logical_cpus"]


def test_benchmark_cli_without_model(dataset, tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text(
        yaml.safe_dump(
            {
                "synthetic": {"n_invoices": 30, "output_dir": str(dataset / "d")},
                "llm": {"filename": "absent.gguf"},
                "match": {"ml": {"model_path": str(tmp_path / "m.joblib")}},
                "paths": {"log_file": str(tmp_path / "l.log")},
            }
        )
    )
    out = tmp_path / "reports"
    r = CliRunner().invoke(app, ["--config", str(cfg), "benchmark", "--out", str(out)])
    assert r.exit_code == 0, r.output
    md = (out / "benchmark.md").read_text()
    res = json.loads((out / "results.json").read_text())
    assert "extraction_sample" not in res  # no model: ablation skipped, not faked
    e2e = res["end_to_end"]
    assert e2e["documents"] == 30 and e2e["failures"] == []
    assert e2e["llm_share"] == 0.0
    assert "## End to end" in md and "## Matching" in md
    assert "extracted books" in md
    assert {p.name for p in out.glob("*.csv")} == {"matching.csv", "matching_noise.csv"}


def test_report_tables_reflect_inputs(tmp_path, settings):
    fake_modes = {
        "regex_only": {
            "overall": {"precision": 0.9, "recall": 0.8, "f1": 0.85},
            "line_items": {"f1": 0.7},
            "documents": 2,
            "documents_all_fields_correct": 1,
            "per_field": {
                f: {"precision": 1, "recall": 1, "f1": 1}
                for f in [
                    "supplier_name",
                    "supplier_gstin",
                    "buyer_gstin",
                    "invoice_number",
                    "invoice_date",
                    "place_of_supply",
                    "taxable_value",
                    "cgst",
                    "sgst",
                    "igst",
                    "cess",
                    "total",
                ]
            },
        }
    }
    results = {
        "generated": "x",
        "hardware": hardware(),
        "end_to_end_mode": "fallback",
        "dataset": {"n_documents": 2},
        "extraction_sample": {
            "documents": 2,
            "modes": fake_modes,
            "by_capture": {
                "digital_pdf": {
                    "regex_only": {"precision": 1, "recall": 1, "f1": 0.5, "line_f1": 1}
                }
            },
            "seconds_per_invoice": {
                "median": 1.0,
                "p95": 2.0,
                "ocr_median": 0.5,
                "llm_median": None,
                "fallback_mode_median": None,
                "fallback_mode_p95": None,
                "fallback_mode_llm_share": None,
            },
        },
    }
    md = write_report(tmp_path, results, settings).read_text()
    assert "| regex_only | 0.900 | 0.800 | 0.850 | 0.700 | 1/2 |" in md
    assert "| digital_pdf | 0.500 |" in md
    assert (tmp_path / "extraction_fields.csv").read_text().count("\n") == 13
