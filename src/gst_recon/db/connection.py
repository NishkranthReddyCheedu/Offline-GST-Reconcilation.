"""SQLite connection handling and schema initialisation."""

from __future__ import annotations

import sqlite3
from importlib import resources
from pathlib import Path

SCHEMA_VERSION = 2

# Upgrades from version N to N + 1, applied in order to existing databases.
MIGRATIONS: dict[int, list[str]] = {
    1: [
        "ALTER TABLE matches ADD COLUMN duplicate_of_invoice_id INTEGER "
        "REFERENCES invoices(id) ON DELETE SET NULL",
        "ALTER TABLE matches ADD COLUMN note TEXT",
    ],
}


def connect(path: str | Path) -> sqlite3.Connection:
    """Open a connection with foreign keys on and rows addressable by name."""
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), detect_types=0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    if str(path) != ":memory:":
        conn.execute("PRAGMA journal_mode = WAL")
    return conn


def init_db(conn: sqlite3.Connection) -> int:
    """Create tables if missing. Returns the schema version. Idempotent."""
    current = conn.execute("PRAGMA user_version").fetchone()[0]
    if current > SCHEMA_VERSION:
        raise RuntimeError(
            f"database schema v{current} is newer than this code (v{SCHEMA_VERSION})"
        )
    if current == 0:
        sql = resources.files("gst_recon.db").joinpath("schema.sql").read_text("utf-8")
        with conn:
            conn.executescript(sql)
            conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        return SCHEMA_VERSION
    while current < SCHEMA_VERSION:
        with conn:
            for statement in MIGRATIONS[current]:
                conn.execute(statement)
            current += 1
            conn.execute(f"PRAGMA user_version = {current}")
    return SCHEMA_VERSION
