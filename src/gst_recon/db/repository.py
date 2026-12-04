"""Repository layer: converts between domain models and SQLite rows.

Only this module writes SQL against the domain tables, so storage details
(paise integers, ISO dates) stay out of the pipeline stages.
"""

from __future__ import annotations

import datetime as dt
import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from decimal import Decimal
from typing import Any

from gst_recon.core.models import (
    BBox,
    FieldEvidence,
    FieldSource,
    Gstr2bInvoice,
    Invoice,
    LineItem,
    MatchResult,
    MatchStage,
    MatchStatus,
    OcrWord,
    PageText,
    Severity,
    TextSource,
    ValidationIssue,
    money_to_paise,
    paise_to_money,
)


def _p(value: Decimal | None) -> int | None:
    return None if value is None else money_to_paise(value)


def _m(paise: int | None) -> Decimal | None:
    return None if paise is None else paise_to_money(paise)


def _d(value: dt.date | None) -> str | None:
    return None if value is None else value.isoformat()


def _date(text: str | None) -> dt.date | None:
    return None if text is None else dt.date.fromisoformat(text)


def _dec(text: str | None) -> Decimal | None:
    return None if text is None else Decimal(text)


class Repository:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self.conn:
            yield self.conn

    # ------------------------------------------------------------------ runs

    def start_run(self, kind: str, config: dict[str, Any] | None = None) -> int:
        with self.conn:
            cur = self.conn.execute(
                "INSERT INTO runs (kind, config_json) VALUES (?, ?)",
                (kind, json.dumps(config, default=str) if config is not None else None),
            )
        return int(cur.lastrowid)  # type: ignore[arg-type]

    def finish_run(self, run_id: int, notes: str | None = None) -> None:
        with self.conn:
            self.conn.execute(
                "UPDATE runs SET finished_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now'), "
                "notes = ? WHERE id = ?",
                (notes, run_id),
            )

    # ------------------------------------------------------------------ invoices

    def add_invoice(
        self,
        invoice: Invoice,
        document_id: int | None = None,
        status: str = "extracted",
        extraction_seconds: float | None = None,
    ) -> int:
        with self.conn:
            cur = self.conn.execute(
                """INSERT INTO invoices (document_id, supplier_name, supplier_gstin, buyer_gstin,
                       invoice_number, invoice_date, place_of_supply, taxable_paise, cgst_paise,
                       sgst_paise, igst_paise, cess_paise, total_paise, status,
                       extraction_seconds)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    document_id,
                    invoice.supplier_name,
                    invoice.supplier_gstin,
                    invoice.buyer_gstin,
                    invoice.invoice_number,
                    _d(invoice.invoice_date),
                    invoice.place_of_supply,
                    _p(invoice.taxable_value),
                    _p(invoice.cgst),
                    _p(invoice.sgst),
                    _p(invoice.igst),
                    _p(invoice.cess),
                    _p(invoice.total),
                    status,
                    extraction_seconds,
                ),
            )
            invoice_id = int(cur.lastrowid)  # type: ignore[arg-type]
            self._insert_lines(invoice_id, invoice.line_items)
        return invoice_id

    def _insert_lines(self, invoice_id: int, lines: list[LineItem]) -> None:
        self.conn.executemany(
            """INSERT INTO line_items (invoice_id, line_no, description, hsn_sac, quantity,
                   rate_paise, taxable_paise, gst_rate, cgst_paise, sgst_paise, igst_paise,
                   cess_paise)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            [
                (
                    invoice_id,
                    n,
                    li.description,
                    li.hsn_sac,
                    None if li.quantity is None else str(li.quantity),
                    _p(li.rate),
                    _p(li.taxable_value),
                    None if li.gst_rate is None else str(li.gst_rate),
                    _p(li.cgst),
                    _p(li.sgst),
                    _p(li.igst),
                    _p(li.cess),
                )
                for n, li in enumerate(lines, start=1)
            ],
        )

    def get_invoice(self, invoice_id: int) -> Invoice:
        row = self.conn.execute("SELECT * FROM invoices WHERE id = ?", (invoice_id,)).fetchone()
        if row is None:
            raise KeyError(f"invoice {invoice_id} not found")
        lines = self.conn.execute(
            "SELECT * FROM line_items WHERE invoice_id = ? ORDER BY line_no", (invoice_id,)
        ).fetchall()
        return Invoice(
            supplier_name=row["supplier_name"],
            supplier_gstin=row["supplier_gstin"],
            buyer_gstin=row["buyer_gstin"],
            invoice_number=row["invoice_number"],
            invoice_date=_date(row["invoice_date"]),
            place_of_supply=row["place_of_supply"],
            taxable_value=_m(row["taxable_paise"]),
            cgst=_m(row["cgst_paise"]),
            sgst=_m(row["sgst_paise"]),
            igst=_m(row["igst_paise"]),
            cess=_m(row["cess_paise"]),
            total=_m(row["total_paise"]),
            line_items=[
                LineItem(
                    description=r["description"],
                    hsn_sac=r["hsn_sac"],
                    quantity=_dec(r["quantity"]),
                    rate=_m(r["rate_paise"]),
                    taxable_value=_m(r["taxable_paise"]),
                    gst_rate=_dec(r["gst_rate"]),
                    cgst=_m(r["cgst_paise"]),
                    sgst=_m(r["sgst_paise"]),
                    igst=_m(r["igst_paise"]),
                    cess=_m(r["cess_paise"]),
                )
                for r in lines
            ],
        )

    def list_invoice_ids(self) -> list[int]:
        return [r[0] for r in self.conn.execute("SELECT id FROM invoices ORDER BY id")]

    def save_evidence(
        self, invoice_id: int, evidence: dict[str, FieldEvidence], values: dict[str, Any]
    ) -> None:
        with self.conn:
            self.conn.executemany(
                """INSERT INTO field_values (invoice_id, field, value, confidence, source,
                       ocr_confidence, regex_agrees, validation_ok, notes)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT (invoice_id, field) DO UPDATE SET
                       value = excluded.value, confidence = excluded.confidence,
                       source = excluded.source, ocr_confidence = excluded.ocr_confidence,
                       regex_agrees = excluded.regex_agrees,
                       validation_ok = excluded.validation_ok, notes = excluded.notes""",
                [
                    (
                        invoice_id,
                        name,
                        None if values.get(name) is None else str(values[name]),
                        ev.confidence,
                        ev.source.value,
                        ev.ocr_confidence,
                        ev.regex_agrees,
                        ev.validation_ok,
                        json.dumps(ev.notes) if ev.notes else None,
                    )
                    for name, ev in evidence.items()
                ],
            )

    def save_issues(self, invoice_id: int, issues: list[ValidationIssue]) -> None:
        with self.conn:
            self.conn.execute("DELETE FROM validation_issues WHERE invoice_id = ?", (invoice_id,))
            self.conn.executemany(
                """INSERT INTO validation_issues (invoice_id, code, severity, field, line_no,
                       message) VALUES (?, ?, ?, ?, ?, ?)""",
                [
                    (invoice_id, i.code, i.severity.value, i.field, i.line_no, i.message)
                    for i in issues
                ],
            )

    # ------------------------------------------------------------------ GSTR-2B

    def add_gstr2b_return(
        self, buyer_gstin: str, return_period: str, sha256: str, file_name: str | None = None
    ) -> int:
        with self.conn:
            cur = self.conn.execute(
                "INSERT INTO gstr2b_returns (buyer_gstin, return_period, file_name, sha256) "
                "VALUES (?, ?, ?, ?)",
                (buyer_gstin, return_period, file_name, sha256),
            )
        return int(cur.lastrowid)  # type: ignore[arg-type]

    def add_gstr2b_invoice(self, return_id: int, inv: Gstr2bInvoice) -> int:
        with self.conn:
            cur = self.conn.execute(
                """INSERT INTO gstr2b_invoices (return_id, supplier_gstin, supplier_name,
                       invoice_number, invoice_date, invoice_value_paise, place_of_supply,
                       reverse_charge, taxable_paise, igst_paise, cgst_paise, sgst_paise,
                       cess_paise, itc_available)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    return_id,
                    inv.supplier_gstin,
                    inv.supplier_name,
                    inv.invoice_number,
                    inv.invoice_date.isoformat(),
                    money_to_paise(inv.invoice_value),
                    inv.place_of_supply,
                    int(inv.reverse_charge),
                    money_to_paise(inv.taxable_value),
                    money_to_paise(inv.igst),
                    money_to_paise(inv.cgst),
                    money_to_paise(inv.sgst),
                    money_to_paise(inv.cess),
                    int(inv.itc_available),
                ),
            )
        return int(cur.lastrowid)  # type: ignore[arg-type]

    def get_gstr2b_invoice(self, gstr2b_invoice_id: int) -> Gstr2bInvoice:
        row = self.conn.execute(
            """SELECT g.*, r.return_period FROM gstr2b_invoices g
               JOIN gstr2b_returns r ON r.id = g.return_id WHERE g.id = ?""",
            (gstr2b_invoice_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"GSTR-2B invoice {gstr2b_invoice_id} not found")
        return Gstr2bInvoice(
            supplier_gstin=row["supplier_gstin"],
            supplier_name=row["supplier_name"],
            invoice_number=row["invoice_number"],
            invoice_date=dt.date.fromisoformat(row["invoice_date"]),
            invoice_value=paise_to_money(row["invoice_value_paise"]),
            place_of_supply=row["place_of_supply"],
            reverse_charge=bool(row["reverse_charge"]),
            taxable_value=paise_to_money(row["taxable_paise"]),
            igst=paise_to_money(row["igst_paise"]),
            cgst=paise_to_money(row["cgst_paise"]),
            sgst=paise_to_money(row["sgst_paise"]),
            cess=paise_to_money(row["cess_paise"]),
            itc_available=bool(row["itc_available"]),
            return_period=row["return_period"],
        )

    def list_gstr2b_ids(self, return_id: int | None = None) -> list[int]:
        if return_id is None:
            return [r[0] for r in self.conn.execute("SELECT id FROM gstr2b_invoices ORDER BY id")]
        return [
            r[0]
            for r in self.conn.execute(
                "SELECT id FROM gstr2b_invoices WHERE return_id = ? ORDER BY id", (return_id,)
            )
        ]

    def find_gstr2b_return(self, sha256: str) -> int | None:
        row = self.conn.execute(
            "SELECT id FROM gstr2b_returns WHERE sha256 = ?", (sha256,)
        ).fetchone()
        return None if row is None else int(row[0])

    def list_gstr2b_returns(self) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT r.*, (SELECT COUNT(*) FROM gstr2b_invoices g WHERE g.return_id = r.id) "
            "AS n_invoices FROM gstr2b_returns r ORDER BY r.id"
        ).fetchall()

    # ------------------------------------------------------------------ documents

    def find_document(self, sha256: str) -> sqlite3.Row | None:
        row: sqlite3.Row | None = self.conn.execute(
            "SELECT * FROM documents WHERE sha256 = ?", (sha256,)
        ).fetchone()
        return row

    def add_document(
        self,
        file_name: str,
        file_path: str,
        sha256: str,
        media_type: str,
        n_pages: int,
        run_id: int | None = None,
    ) -> int:
        with self.conn:
            cur = self.conn.execute(
                "INSERT INTO documents (run_id, file_name, file_path, sha256, media_type, "
                "n_pages) VALUES (?, ?, ?, ?, ?, ?)",
                (run_id, file_name, file_path, sha256, media_type, n_pages),
            )
        return int(cur.lastrowid)  # type: ignore[arg-type]

    def add_page(
        self,
        document_id: int,
        page_no: int,
        source: str,
        width: float,
        height: float,
        image_path: str | None,
        mean_confidence: float | None,
    ) -> int:
        with self.conn:
            cur = self.conn.execute(
                "INSERT INTO pages (document_id, page_no, source, width, height, image_path, "
                "mean_confidence) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (document_id, page_no, source, width, height, image_path, mean_confidence),
            )
        return int(cur.lastrowid)  # type: ignore[arg-type]

    def add_words(self, page_id: int, words: list[OcrWord]) -> None:
        with self.conn:
            self.conn.executemany(
                "INSERT INTO ocr_words (page_id, text, confidence, x0, y0, x1, y1, line_no, "
                "block_no) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        page_id,
                        w.text,
                        w.confidence,
                        w.bbox.x0,
                        w.bbox.y0,
                        w.bbox.x1,
                        w.bbox.y1,
                        w.line_no,
                        w.block_no,
                    )
                    for w in words
                ],
            )

    def get_page_texts(self, document_id: int) -> list[PageText]:
        out = []
        for p in self.get_pages(document_id):
            words = [
                OcrWord(
                    text=w["text"],
                    confidence=w["confidence"],
                    bbox=BBox(x0=w["x0"], y0=w["y0"], x1=w["x1"], y1=w["y1"]),
                    line_no=w["line_no"],
                    block_no=w["block_no"],
                )
                for w in self.conn.execute(
                    "SELECT * FROM ocr_words WHERE page_id = ? ORDER BY id", (p["id"],)
                )
            ]
            out.append(
                PageText(
                    page_no=p["page_no"],
                    source=TextSource(p["source"]),
                    width=p["width"],
                    height=p["height"],
                    words=words,
                )
            )
        return out

    def get_pages(self, document_id: int) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM pages WHERE document_id = ? ORDER BY page_no", (document_id,)
        ).fetchall()

    def invoice_for_document(self, document_id: int) -> int | None:
        row = self.conn.execute(
            "SELECT id FROM invoices WHERE document_id = ? ORDER BY id LIMIT 1", (document_id,)
        ).fetchone()
        return None if row is None else int(row[0])

    # ------------------------------------------------------------------ review

    def invoice_rows(self) -> list[sqlite3.Row]:
        """Register view: one row per invoice with file name and error count."""
        return self.conn.execute(
            """SELECT i.*, d.file_name,
                   (SELECT COUNT(*) FROM validation_issues v
                     WHERE v.invoice_id = i.id AND v.severity = 'error') AS n_errors,
                   (SELECT MIN(confidence) FROM field_values f
                     WHERE f.invoice_id = i.id) AS min_confidence
               FROM invoices i LEFT JOIN documents d ON d.id = i.document_id
               ORDER BY i.id"""
        ).fetchall()

    def invoice_row(self, invoice_id: int) -> sqlite3.Row:
        row: sqlite3.Row | None = self.conn.execute(
            "SELECT i.*, d.file_name, d.file_path FROM invoices i "
            "LEFT JOIN documents d ON d.id = i.document_id WHERE i.id = ?",
            (invoice_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"invoice {invoice_id} not found")
        return row

    def get_evidence(self, invoice_id: int) -> dict[str, FieldEvidence]:
        out = {}
        for r in self.conn.execute(
            "SELECT * FROM field_values WHERE invoice_id = ?", (invoice_id,)
        ):
            out[r["field"]] = FieldEvidence(
                field=r["field"],
                confidence=r["confidence"],
                source=FieldSource(r["source"]),
                ocr_confidence=r["ocr_confidence"],
                regex_agrees=None if r["regex_agrees"] is None else bool(r["regex_agrees"]),
                validation_ok=None if r["validation_ok"] is None else bool(r["validation_ok"]),
                notes=json.loads(r["notes"]) if r["notes"] else [],
            )
        return out

    def get_issues(self, invoice_id: int) -> list[ValidationIssue]:
        return [
            ValidationIssue(
                code=r["code"],
                message=r["message"],
                severity=Severity(r["severity"]),
                field=r["field"],
                line_no=r["line_no"],
            )
            for r in self.conn.execute(
                "SELECT * FROM validation_issues WHERE invoice_id = ? ORDER BY id", (invoice_id,)
            )
        ]

    def update_invoice(self, invoice_id: int, invoice: Invoice, status: str) -> None:
        with self.conn:
            cur = self.conn.execute(
                """UPDATE invoices SET supplier_name = ?, supplier_gstin = ?, buyer_gstin = ?,
                       invoice_number = ?, invoice_date = ?, place_of_supply = ?,
                       taxable_paise = ?, cgst_paise = ?, sgst_paise = ?, igst_paise = ?,
                       cess_paise = ?, total_paise = ?, status = ?,
                       updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                   WHERE id = ?""",
                (
                    invoice.supplier_name,
                    invoice.supplier_gstin,
                    invoice.buyer_gstin,
                    invoice.invoice_number,
                    _d(invoice.invoice_date),
                    invoice.place_of_supply,
                    _p(invoice.taxable_value),
                    _p(invoice.cgst),
                    _p(invoice.sgst),
                    _p(invoice.igst),
                    _p(invoice.cess),
                    _p(invoice.total),
                    status,
                    invoice_id,
                ),
            )
            if cur.rowcount == 0:
                raise KeyError(f"invoice {invoice_id} not found")
            self.conn.execute("DELETE FROM line_items WHERE invoice_id = ?", (invoice_id,))
            self._insert_lines(invoice_id, invoice.line_items)

    def delete_invoice(self, invoice_id: int) -> None:
        with self.conn:
            self.conn.execute("DELETE FROM invoices WHERE id = ?", (invoice_id,))

    # ------------------------------------------------------------------ corrections

    def add_field_correction(
        self, invoice_id: int, field: str, predicted: str | None, corrected: str | None
    ) -> int:
        with self.conn:
            cur = self.conn.execute(
                "INSERT INTO corrections (kind, invoice_id, field, predicted_value, "
                "corrected_value) VALUES ('field', ?, ?, ?, ?)",
                (invoice_id, field, predicted, corrected),
            )
        return int(cur.lastrowid)  # type: ignore[arg-type]

    def add_match_correction(
        self,
        invoice_id: int,
        gstr2b_invoice_id: int,
        predicted_match: bool,
        corrected_match: bool,
        features: dict[str, float],
    ) -> int:
        with self.conn:
            cur = self.conn.execute(
                "INSERT INTO corrections (kind, invoice_id, gstr2b_invoice_id, predicted_match, "
                "corrected_match, features_json) VALUES ('match', ?, ?, ?, ?, ?)",
                (
                    invoice_id,
                    gstr2b_invoice_id,
                    int(predicted_match),
                    int(corrected_match),
                    json.dumps(features),
                ),
            )
        return int(cur.lastrowid)  # type: ignore[arg-type]

    def match_decisions(self) -> tuple[set[tuple[int, int]], set[tuple[int, int]]]:
        """Latest human decision per pair: (confirmed pairs, rejected pairs)."""
        confirmed: set[tuple[int, int]] = set()
        rejected: set[tuple[int, int]] = set()
        for r in self.conn.execute(
            "SELECT invoice_id, gstr2b_invoice_id, corrected_match FROM corrections "
            "WHERE kind = 'match' AND invoice_id IS NOT NULL "
            "AND gstr2b_invoice_id IS NOT NULL ORDER BY id"
        ):
            pair = (int(r[0]), int(r[1]))
            confirmed.discard(pair)
            rejected.discard(pair)
            (confirmed if r[2] else rejected).add(pair)
        return confirmed, rejected

    # ------------------------------------------------------------------ matches

    def save_matches(self, run_id: int, results: list[MatchResult]) -> None:
        """Results use string keys holding invoice / GSTR-2B row ids."""
        with self.conn:
            for m in results:
                cur = self.conn.execute(
                    "INSERT INTO matches (run_id, invoice_id, gstr2b_invoice_id, status, stage, "
                    "score, itc_at_risk_paise, decided_by, duplicate_of_invoice_id, note) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        run_id,
                        None if m.book_key is None else int(m.book_key),
                        None if m.gstr2b_key is None else int(m.gstr2b_key),
                        m.status.value,
                        None if m.stage is None else m.stage.value,
                        m.score,
                        money_to_paise(m.itc_at_risk),
                        "human" if m.stage is MatchStage.HUMAN else "system",
                        None if m.duplicate_of is None else int(m.duplicate_of),
                        m.note,
                    ),
                )
                match_id = cur.lastrowid
                self.conn.executemany(
                    "INSERT INTO match_diffs (match_id, field, book_value, gstr2b_value) "
                    "VALUES (?, ?, ?, ?)",
                    [(match_id, f, a, b) for f, (a, b) in m.differences.items()],
                )

    def latest_run_id(self, kind: str) -> int | None:
        row = self.conn.execute(
            "SELECT id FROM runs WHERE kind = ? AND finished_at IS NOT NULL "
            "ORDER BY id DESC LIMIT 1",
            (kind,),
        ).fetchone()
        return None if row is None else int(row[0])

    def get_matches(self, run_id: int) -> list[MatchResult]:
        out = []
        for r in self.conn.execute(
            "SELECT * FROM matches WHERE run_id = ? ORDER BY id", (run_id,)
        ).fetchall():
            diffs = {
                d["field"]: (d["book_value"], d["gstr2b_value"])
                for d in self.conn.execute(
                    "SELECT * FROM match_diffs WHERE match_id = ? ORDER BY id", (r["id"],)
                )
            }
            out.append(
                MatchResult(
                    status=MatchStatus(r["status"]),
                    book_key=None if r["invoice_id"] is None else str(r["invoice_id"]),
                    gstr2b_key=None
                    if r["gstr2b_invoice_id"] is None
                    else str(r["gstr2b_invoice_id"]),
                    stage=None if r["stage"] is None else MatchStage(r["stage"]),
                    score=r["score"],
                    differing_fields=list(diffs),
                    differences=diffs,
                    itc_at_risk=paise_to_money(r["itc_at_risk_paise"]),
                    duplicate_of=None
                    if r["duplicate_of_invoice_id"] is None
                    else str(r["duplicate_of_invoice_id"]),
                    note=r["note"],
                )
            )
        return out

    def count(self, table: str) -> int:
        allowed = {
            "runs",
            "documents",
            "pages",
            "ocr_words",
            "invoices",
            "line_items",
            "field_values",
            "validation_issues",
            "gstr2b_returns",
            "gstr2b_invoices",
            "gstr2b_items",
            "matches",
            "match_diffs",
            "corrections",
        }
        if table not in allowed:
            raise ValueError(f"unknown table {table!r}")
        return int(self.conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])  # noqa: S608
