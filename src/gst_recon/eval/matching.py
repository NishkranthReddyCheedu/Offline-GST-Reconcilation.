"""Matching benchmark: precision/recall per planted mismatch type, ITC caught.

A book document is correct when its predicted status equals the expected
status and, where a GSTR-2B row is expected, it was paired with that row.
A GSTR-2B row planted as "extra" is correct when reported as in 2B but not in books.
"""

from __future__ import annotations

import json
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from typing import Any

from gst_recon.core.config import Settings
from gst_recon.core.models import Gstr2bInvoice, Invoice, MatchStatus
from gst_recon.ingest.gstr2b import load_gstr2b
from gst_recon.match.classifier import PairClassifier
from gst_recon.match.engine import Reconciler, ReconResult
from gst_recon.match.itc import summarise

ABLATIONS = {
    "exact": ("exact",),
    "exact+fuzzy": ("exact", "fuzzy"),
    "exact+fuzzy+ml": ("exact", "fuzzy", "ml"),
}


def load_rows(dataset_dir: Path) -> dict[str, Gstr2bInvoice]:
    """Parse gstr2b.json and key rows by their label row_id."""
    parsed = load_gstr2b(dataset_dir / "gstr2b.json")
    labels = json.loads((dataset_dir / "labels.json").read_text())
    ids = {(r["ctin"], r["inum"], r["dt"]): r["row_id"] for r in labels["gstr2b"]}
    return {
        ids[(i.supplier_gstin, i.invoice_number, i.invoice_date.isoformat())]: i
        for i in parsed.invoices
    }


def load_truth_books(dataset_dir: Path) -> dict[str, Invoice]:
    books = {}
    for p in sorted((dataset_dir / "truth").glob("*.json")):
        t = json.loads(p.read_text())
        books[t["doc_id"]] = Invoice.model_validate(t["invoice"])
    return books


def score(result: ReconResult, dataset_dir: Path) -> dict[str, Any]:
    labels = json.loads((dataset_dir / "labels.json").read_text())
    pred = result.by_book()
    unmatched_rows = {r.gstr2b_key for r in result.unmatched_rows()}

    per_type: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "correct": 0})
    predicted_status: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "correct": 0})
    planted_risk = caught_risk = Decimal(0)
    for lb in labels["books"]:
        kind = lb["planted"] or "clean"
        p = pred.get(lb["doc_id"])
        ok = (
            p is not None
            and p.status.value == lb["expected_status"]
            and (lb["expected_2b_row"] is None or p.gstr2b_key == lb["expected_2b_row"])
        )
        per_type[kind]["n"] += 1
        per_type[kind]["correct"] += ok
        if p is not None:
            predicted_status[p.status.value]["n"] += 1
            predicted_status[p.status.value]["correct"] += ok
        risk = Decimal(lb["expected_itc_at_risk"])
        planted_risk += risk
        if ok:
            caught_risk += risk
    for row in labels["gstr2b"]:
        if row["planted"] != "extra_in_2b":
            if row["row_id"] in unmatched_rows:  # a real 2B row left unmatched: false alarm
                predicted_status[MatchStatus.IN_2B_NOT_IN_BOOKS.value]["n"] += 1
            continue
        ok = row["row_id"] in unmatched_rows
        per_type["extra_in_2b"]["n"] += 1
        per_type["extra_in_2b"]["correct"] += ok
        predicted_status[MatchStatus.IN_2B_NOT_IN_BOOKS.value]["n"] += ok
        predicted_status[MatchStatus.IN_2B_NOT_IN_BOOKS.value]["correct"] += ok

    return {
        "recall_by_planted_type": {
            k: {**v, "recall": round(v["correct"] / v["n"], 4)} for k, v in sorted(per_type.items())
        },
        "precision_by_predicted_status": {
            k: {**v, "precision": round(v["correct"] / v["n"], 4) if v["n"] else None}
            for k, v in sorted(predicted_status.items())
        },
        "overall_accuracy": round(
            sum(v["correct"] for v in per_type.values()) / sum(v["n"] for v in per_type.values()), 4
        ),
        "itc_planted_rupees": str(planted_risk),
        "itc_caught_rupees": str(caught_risk),
        "itc_caught_percent": round(float(caught_risk / planted_risk * 100), 2)
        if planted_risk
        else None,
    }


def run_matching_benchmark(
    settings: Settings,
    dataset_dir: Path,
    classifier: PairClassifier | None,
    books: dict[str, Invoice] | None = None,
) -> dict[str, Any]:
    """Score each stage ablation. `books` defaults to ground truth (matching in isolation);
    pass extracted invoices to measure the end-to-end pipeline."""
    books = books if books is not None else load_truth_books(dataset_dir)
    rows = load_rows(dataset_dir)
    out: dict[str, Any] = {}
    for name, stages in ABLATIONS.items():
        if "ml" in stages and classifier is None:
            continue
        result = Reconciler(settings, classifier, stages).reconcile(books, rows)
        out[name] = score(result, dataset_dir)
        out[name]["itc_summary"] = summarise(result.results, books, rows, settings.itc).as_dict()
    return out


def pairing_score(result: ReconResult, dataset_dir: Path) -> dict[str, Any]:
    """Did each book invoice get paired with its expected GSTR-2B row (status aside)?"""
    labels = json.loads((dataset_dir / "labels.json").read_text())
    pred = result.by_book()
    expected = [lb for lb in labels["books"] if lb["expected_2b_row"]]
    found = sum(
        1
        for lb in expected
        if (p := pred.get(lb["doc_id"])) and p.gstr2b_key == lb["expected_2b_row"]
    )
    wrong = sum(
        1
        for lb in labels["books"]
        if (p := pred.get(lb["doc_id"])) and p.gstr2b_key and p.gstr2b_key != lb["expected_2b_row"]
    )
    paired = sum(1 for p in pred.values() if p.gstr2b_key)
    return {
        "expected_pairs": len(expected),
        "found": found,
        "wrong": wrong,
        "pair_recall": round(found / len(expected), 4) if expected else None,
        "pair_precision": round((paired - wrong) / paired, 4) if paired else None,
    }


def run_noisy_pairing_benchmark(
    settings: Settings,
    dataset_dir: Path,
    classifier: PairClassifier | None,
    noise_rates: tuple[float, ...] = (0.2, 0.5),
    seed: int = 7,
) -> dict[str, Any]:
    """Pairing quality when book fields carry simulated extraction errors."""
    import random

    from gst_recon.match.train import DEFAULT_TRAIN_SEEDS, add_extraction_noise

    if seed in DEFAULT_TRAIN_SEEDS:
        raise ValueError("noise seed must differ from the training seeds")
    truth = load_truth_books(dataset_dir)
    rows = load_rows(dataset_dir)
    out: dict[str, Any] = {}
    for rate in noise_rates:
        rng = random.Random(seed)
        books = {k: add_extraction_noise(v, rng, rate) for k, v in truth.items()}
        out[str(rate)] = {
            name: pairing_score(
                Reconciler(settings, classifier, stages).reconcile(books, rows), dataset_dir
            )
            for name, stages in ABLATIONS.items()
            if "ml" not in stages or classifier is not None
        }
    return out
