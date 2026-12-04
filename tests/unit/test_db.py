import datetime as dt
import sqlite3
from decimal import Decimal
from pathlib import Path

import pytest

from gst_recon.core.models import (
    FieldEvidence,
    FieldSource,
    Gstr2bInvoice,
    Invoice,
    LineItem,
    ValidationIssue,
)
from gst_recon.db import SCHEMA_VERSION, Repository, connect, init_db

EXPECTED_TABLES = {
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


def _tables(conn: sqlite3.Connection) -> set[str]:
    rows = conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    return {r[0] for r in rows}


def test_init_creates_schema_and_is_idempotent(tmp_path: Path):
    conn = connect(tmp_path / "sub" / "x.sqlite3")
    assert init_db(conn) == SCHEMA_VERSION
    assert init_db(conn) == SCHEMA_VERSION
    assert _tables(conn) >= EXPECTED_TABLES
    assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    conn.close()


def test_newer_schema_refused():
    conn = connect(":memory:")
    conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")
    with pytest.raises(RuntimeError, match="newer"):
        init_db(conn)


def _invoice() -> Invoice:
    return Invoice(
        supplier_name="Synthetic Supplies Pvt Ltd",
        supplier_gstin="29AAAAA0000A1Z5",
        buyer_gstin="29BBBBB0000B1Z5",
        invoice_number="SS/24-25/0042",
        invoice_date=dt.date(2024, 8, 15),
        place_of_supply="29",
        taxable_value="1000.50",
        cgst="90.05",
        sgst="90.05",
        total="1180.60",
        line_items=[
            LineItem(
                description="Widget",
                hsn_sac="8471",
                quantity=Decimal("2.5"),
                rate="400.20",
                taxable_value="1000.50",
                gst_rate=Decimal("18"),
                cgst="90.05",
                sgst="90.05",
            ),
        ],
    )


def test_invoice_round_trip_is_exact(repo: Repository):
    inv = _invoice()
    inv_id = repo.add_invoice(inv, extraction_seconds=1.5)
    assert repo.get_invoice(inv_id) == inv
    assert repo.list_invoice_ids() == [inv_id]
    row = repo.conn.execute("SELECT taxable_paise FROM invoices").fetchone()
    assert row[0] == 100050  # stored as integer paise


def test_missing_invoice_raises(repo: Repository):
    with pytest.raises(KeyError):
        repo.get_invoice(999)
    with pytest.raises(KeyError):
        repo.get_gstr2b_invoice(999)


def test_evidence_upsert_and_issues(repo: Repository):
    inv_id = repo.add_invoice(_invoice())
    ev = {
        "total": FieldEvidence(
            field="total",
            confidence=0.4,
            source=FieldSource.LLM,
            regex_agrees=False,
            notes=["regex found 1180.00"],
        )
    }
    repo.save_evidence(inv_id, ev, {"total": Decimal("1180.60")})
    ev["total"] = FieldEvidence(field="total", confidence=1.0, source=FieldSource.HUMAN)
    repo.save_evidence(inv_id, ev, {"total": Decimal("1180.00")})
    rows = repo.conn.execute("SELECT value, source FROM field_values").fetchall()
    assert [tuple(r) for r in rows] == [("1180.00", "human")]

    repo.save_issues(inv_id, [ValidationIssue(code="a", message="m", field="total")])
    repo.save_issues(inv_id, [ValidationIssue(code="b", message="m")])
    assert [r[0] for r in repo.conn.execute("SELECT code FROM validation_issues")] == ["b"]


def test_cascade_delete(repo: Repository):
    inv_id = repo.add_invoice(_invoice())
    with repo.transaction() as c:
        c.execute("DELETE FROM invoices WHERE id = ?", (inv_id,))
    assert repo.count("line_items") == 0


def test_gstr2b_round_trip(repo: Repository):
    ret = repo.add_gstr2b_return("29BBBBB0000B1Z5", "082024", sha256="0" * 64)
    g = Gstr2bInvoice(
        supplier_gstin="29AAAAA0000A1Z5",
        supplier_name="X",
        invoice_number="42",
        invoice_date=dt.date(2024, 8, 15),
        invoice_value="1180.60",
        place_of_supply="29",
        taxable_value="1000.50",
        cgst="90.05",
        sgst="90.05",
    )
    gid = repo.add_gstr2b_invoice(ret, g)
    got = repo.get_gstr2b_invoice(gid)
    assert got == g.model_copy(update={"return_period": "082024"})
    assert got.total_tax == Decimal("180.10")


def test_duplicate_gstr2b_file_rejected(repo: Repository):
    repo.add_gstr2b_return("29BBBBB0000B1Z5", "082024", sha256="1" * 64)
    with pytest.raises(sqlite3.IntegrityError):
        repo.add_gstr2b_return("29BBBBB0000B1Z5", "082024", sha256="1" * 64)


def test_match_requires_a_side(repo: Repository):
    with pytest.raises(sqlite3.IntegrityError), repo.transaction() as c:
        c.execute("INSERT INTO matches (status) VALUES ('matched')")


def test_runs(repo: Repository):
    run_id = repo.start_run("ingest", {"a": 1})
    repo.finish_run(run_id, "done")
    row = repo.conn.execute("SELECT finished_at, notes FROM runs").fetchone()
    assert row["finished_at"] is not None and row["notes"] == "done"


def test_count_rejects_unknown_table(repo: Repository):
    with pytest.raises(ValueError):
        repo.count("sqlite_master; DROP TABLE runs")


def test_migrates_v1_database():
    """A v1 database (no match note columns) is upgraded in place, data kept."""
    from importlib import resources

    c = connect(":memory:")
    v1 = resources.files("gst_recon.db").joinpath("schema.sql").read_text("utf-8")
    v1 = v1.replace(
        "    duplicate_of_invoice_id INTEGER REFERENCES invoices(id) "
        "ON DELETE SET NULL,\n    note            TEXT,\n",
        "",
    )
    c.executescript(v1)
    c.execute("PRAGMA user_version = 1")
    c.execute("INSERT INTO runs (kind) VALUES ('match')")
    assert "note" not in {r[1] for r in c.execute("PRAGMA table_info(matches)")}
    assert init_db(c) == SCHEMA_VERSION == 2
    cols = {r[1] for r in c.execute("PRAGMA table_info(matches)")}
    assert {"note", "duplicate_of_invoice_id"} <= cols
    assert c.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 1
