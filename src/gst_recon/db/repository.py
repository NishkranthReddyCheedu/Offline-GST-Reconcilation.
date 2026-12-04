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
    FieldEvidence,
    Gstr2bInvoice,
    Invoice,
    LineItem,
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
