"""Training, benchmark and CLI for matching, on a small synthetic dataset (no rendering)."""

import json
import random
import sqlite3

import numpy as np
import pytest
from typer.testing import CliRunner

from gst_recon.cli import app
from gst_recon.eval.matching import (
    load_rows,
    load_truth_books,
    run_matching_benchmark,
    run_noisy_pairing_benchmark,
)
from gst_recon.match.features import FEATURE_NAMES
from gst_recon.match.train import (
    add_extraction_noise,
    correction_pairs,
    synthetic_pairs,
    train_pair_classifier,
)
from gst_recon.synthetic.generate import generate_dataset


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    from gst_recon.core.config import load_settings

    root = tmp_path_factory.mktemp("ds")
    s = load_settings(
        overrides={
            "synthetic": {"n_invoices": 60, "output_dir": str(root / "d")},
            "match": {"ml": {"model_path": str(root / "m.joblib")}},
            "paths": {"db_path": str(root / "db.sqlite")},
        }
    )
    generate_dataset(s, out_dir=root / "d", render=False)
    return s, root / "d"


@pytest.fixture(scope="module")
def clf(small):
    s, _ = small
    return train_pair_classifier(s, seeds=(11, 12))


def test_synthetic_pairs_have_both_classes(small):
    s, _ = small
    x, y = synthetic_pairs(s, seed=11)
    assert x.shape[1] == len(FEATURE_NAMES) and 0 < y.sum() < len(y)


def test_training_refuses_evaluation_seed(small):
    s, _ = small
    with pytest.raises(ValueError, match="evaluation seed"):
        train_pair_classifier(s, seeds=(s.synthetic.seed,))


def test_noise_is_deterministic_and_bounded(small):
    _, d = small
    books = load_truth_books(d)
    a = [add_extraction_noise(b, random.Random(3), 1.0) for b in books.values()]
    b = [add_extraction_noise(b, random.Random(3), 1.0) for b in books.values()]
    assert a == b
    assert all(add_extraction_noise(x, random.Random(3), 0.0) == x for x in books.values())


def test_benchmark_on_truth_books(small, clf):
    s, d = small
    out = run_matching_benchmark(s, d, clf)
    assert set(out) == {"exact", "exact+fuzzy", "exact+fuzzy+ml"}
    full = out["exact+fuzzy+ml"]
    assert full["overall_accuracy"] == 1.0
    assert full["itc_caught_rupees"] == full["itc_planted_rupees"]
    assert full["itc_summary"]["total_at_risk"] == full["itc_planted_rupees"]
    assert out["exact"]["overall_accuracy"] < 1.0  # planted differences need fuzzy
    assert "exact+fuzzy+ml" not in run_matching_benchmark(s, d, None)


def test_noisy_pairing_ml_not_worse(small, clf):
    s, d = small
    out = run_noisy_pairing_benchmark(s, d, clf, noise_rates=(0.5,))["0.5"]
    assert out["exact+fuzzy+ml"]["found"] >= out["exact+fuzzy"]["found"]
    assert out["exact+fuzzy+ml"]["wrong"] == 0
    with pytest.raises(ValueError, match="training seeds"):
        run_noisy_pairing_benchmark(s, d, clf, seed=101)


def test_rows_keyed_by_label_id(small):
    _, d = small
    labels = json.loads((d / "labels.json").read_text())
    assert set(load_rows(d)) == {r["row_id"] for r in labels["gstr2b"]}


def test_human_corrections_are_used(small):
    s, _ = small
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE corrections (kind TEXT, features_json TEXT, corrected_match INT)")
    feats = dict.fromkeys(FEATURE_NAMES, 0.0)
    conn.execute("INSERT INTO corrections VALUES ('match', ?, 1)", (json.dumps(feats),))
    conn.execute("INSERT INTO corrections VALUES ('match', ?, 0)", (json.dumps({"x": 1}),))
    conn.execute("INSERT INTO corrections VALUES ('field', NULL, NULL)")
    x, y = correction_pairs(conn)
    assert x.shape == (1, len(FEATURE_NAMES)) and y.tolist() == [1]
    clf = train_pair_classifier(s, seeds=(11,), conn=conn)
    assert clf.meta["human_corrections"] == 1
    empty = sqlite3.connect(":memory:")
    empty.execute("CREATE TABLE corrections (kind TEXT, features_json TEXT, corrected_match INT)")
    assert correction_pairs(empty)[0].shape == (0, len(FEATURE_NAMES))
    assert isinstance(x, np.ndarray)


def test_cli_train_reconcile_eval(small, tmp_path):
    _, d = small
    cfg = tmp_path / "c.yaml"
    import yaml

    cfg.write_text(
        yaml.safe_dump(
            {
                "synthetic": {"n_invoices": 60, "output_dir": str(d)},
                "match": {"ml": {"model_path": str(tmp_path / "m.joblib")}},
                "paths": {
                    "db_path": str(tmp_path / "none.sqlite"),
                    "log_file": str(tmp_path / "l.log"),
                },
            }
        )
    )
    runner = CliRunner()
    base = ["--config", str(cfg)]
    r = runner.invoke(
        app,
        [
            *base,
            "reconcile",
            str(d / "truth"),
            str(d / "gstr2b.json"),
            "--out",
            str(tmp_path / "r.json"),
        ],
    )
    assert r.exit_code == 0, r.output
    assert "total_at_risk" in r.output
    assert json.loads((tmp_path / "r.json").read_text())
    r = runner.invoke(app, [*base, "train-matcher"])
    assert r.exit_code == 0, r.output
    assert (tmp_path / "m.joblib").is_file()
    r = runner.invoke(app, [*base, "eval-match", "--dataset", str(d)])
    assert r.exit_code == 0, r.output
    assert json.loads(r.output)["truth_books"]["exact+fuzzy+ml"]["overall_accuracy"] == 1.0
