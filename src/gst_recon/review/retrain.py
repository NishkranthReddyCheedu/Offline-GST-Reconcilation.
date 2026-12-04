"""Learn from reviewer corrections.

* Match decisions retrain the pair classifier (synthetic pairs + human pairs).
* Field corrections are exported as JSONL (document text, extracted value,
  corrected value) for evaluation or later fine-tuning of the extractor, and
  summarised per field so you can see where extraction goes wrong most.
  The local LLM itself is not fine-tuned here: that needs a GPU.
"""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from gst_recon.core.config import Settings
from gst_recon.db.repository import Repository
from gst_recon.match.train import train_pair_classifier
from gst_recon.ocr.layout import document_text


@dataclass
class RetrainReport:
    classifier_path: Path
    n_pairs: int
    n_human_match_decisions: int
    field_corrections_path: Path
    n_field_corrections: int
    corrections_by_field: dict[str, int]

    def as_dict(self) -> dict[str, object]:
        return {
            "classifier": str(self.classifier_path),
            "training_pairs": self.n_pairs,
            "human_match_decisions": self.n_human_match_decisions,
            "field_corrections_file": str(self.field_corrections_path),
            "field_corrections": self.n_field_corrections,
            "corrections_by_field": self.corrections_by_field,
        }


def export_field_corrections(repo: Repository, out_path: Path) -> Counter[str]:
    """One JSON line per real change (predicted != corrected)."""
    counts: Counter[str] = Counter()
    texts: dict[int, str] = {}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = repo.conn.execute(
        """SELECT c.id, c.invoice_id, c.field, c.predicted_value, c.corrected_value,
                  c.created_at, i.document_id
           FROM corrections c LEFT JOIN invoices i ON i.id = c.invoice_id
           WHERE c.kind = 'field' ORDER BY c.id"""
    ).fetchall()
    with out_path.open("w", encoding="utf-8") as f:
        for r in rows:
            if r["predicted_value"] == r["corrected_value"]:
                continue
            doc_id = r["document_id"]
            if doc_id is not None and doc_id not in texts:
                texts[doc_id] = document_text(repo.get_page_texts(doc_id))
            f.write(
                json.dumps(
                    {
                        "correction_id": r["id"],
                        "invoice_id": r["invoice_id"],
                        "field": r["field"],
                        "extracted": r["predicted_value"],
                        "corrected": r["corrected_value"],
                        "created_at": r["created_at"],
                        "document_text": texts.get(doc_id) if doc_id is not None else None,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            counts[r["field"]] += 1
    return counts


def retrain(settings: Settings, conn: sqlite3.Connection) -> RetrainReport:
    repo = Repository(conn)
    clf = train_pair_classifier(settings, conn=conn)
    clf_path = settings.resolve(settings.match.ml.model_path)
    clf.save(clf_path)
    out = settings.resolve(settings.paths.data_dir) / "training" / "field_corrections.jsonl"
    counts = export_field_corrections(repo, out)
    return RetrainReport(
        clf_path,
        clf.n_train,
        int(clf.meta["human_corrections"]),
        out,
        sum(counts.values()),
        dict(counts.most_common()),
    )
