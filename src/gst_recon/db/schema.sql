-- SQLite schema, version 2 (v1 -> v2 migration in connection.py).
-- Money is stored as INTEGER paise; dates as ISO-8601 TEXT (YYYY-MM-DD).
-- Applied by gst_recon.db.connection.init_db(); version tracked in PRAGMA user_version.

CREATE TABLE IF NOT EXISTS runs (
    id              INTEGER PRIMARY KEY,
    kind            TEXT NOT NULL,                 -- ingest | match | benchmark | retrain
    started_at      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    finished_at     TEXT,
    config_json     TEXT,
    notes           TEXT
);

CREATE TABLE IF NOT EXISTS documents (
    id              INTEGER PRIMARY KEY,
    run_id          INTEGER REFERENCES runs(id) ON DELETE SET NULL,
    file_name       TEXT NOT NULL,
    file_path       TEXT NOT NULL,
    sha256          TEXT NOT NULL UNIQUE,          -- same file is never ingested twice
    media_type      TEXT NOT NULL,                 -- pdf | image
    n_pages         INTEGER,
    created_at      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS pages (
    id              INTEGER PRIMARY KEY,
    document_id     INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page_no         INTEGER NOT NULL,
    source          TEXT NOT NULL CHECK (source IN ('text_layer', 'ocr')),
    width           REAL,
    height          REAL,
    image_path      TEXT,                          -- preprocessed page image for the review UI
    mean_confidence REAL,
    UNIQUE (document_id, page_no)
);

CREATE TABLE IF NOT EXISTS ocr_words (
    id              INTEGER PRIMARY KEY,
    page_id         INTEGER NOT NULL REFERENCES pages(id) ON DELETE CASCADE,
    text            TEXT NOT NULL,
    confidence      REAL NOT NULL,
    x0 REAL NOT NULL, y0 REAL NOT NULL, x1 REAL NOT NULL, y1 REAL NOT NULL,
    line_no         INTEGER NOT NULL DEFAULT 0,
    block_no        INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS ix_ocr_words_page ON ocr_words(page_id);

-- Purchase register: one row per invoice in the books.
CREATE TABLE IF NOT EXISTS invoices (
    id              INTEGER PRIMARY KEY,
    document_id     INTEGER REFERENCES documents(id) ON DELETE SET NULL,
    supplier_name   TEXT,
    supplier_gstin  TEXT,
    buyer_gstin     TEXT,
    invoice_number  TEXT,
    invoice_date    TEXT,
    place_of_supply TEXT,
    taxable_paise   INTEGER,
    cgst_paise      INTEGER,
    sgst_paise      INTEGER,
    igst_paise      INTEGER,
    cess_paise      INTEGER,
    total_paise     INTEGER,
    status          TEXT NOT NULL DEFAULT 'extracted'
                    CHECK (status IN ('extracted', 'needs_review', 'reviewed')),
    extraction_seconds REAL,
    created_at      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    updated_at      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);
CREATE INDEX IF NOT EXISTS ix_invoices_gstin ON invoices(supplier_gstin);

CREATE TABLE IF NOT EXISTS line_items (
    id              INTEGER PRIMARY KEY,
    invoice_id      INTEGER NOT NULL REFERENCES invoices(id) ON DELETE CASCADE,
    line_no         INTEGER NOT NULL,
    description     TEXT,
    hsn_sac         TEXT,
    quantity        TEXT,                          -- Decimal as text
    rate_paise      INTEGER,
    taxable_paise   INTEGER,
    gst_rate        TEXT,                          -- percent, Decimal as text
    cgst_paise      INTEGER,
    sgst_paise      INTEGER,
    igst_paise      INTEGER,
    cess_paise      INTEGER,
    UNIQUE (invoice_id, line_no)
);

-- Per-field value with its confidence and provenance.
CREATE TABLE IF NOT EXISTS field_values (
    id              INTEGER PRIMARY KEY,
    invoice_id      INTEGER NOT NULL REFERENCES invoices(id) ON DELETE CASCADE,
    field           TEXT NOT NULL,
    value           TEXT,
    confidence      REAL NOT NULL CHECK (confidence BETWEEN 0 AND 1),
    source          TEXT NOT NULL,                 -- llm | regex | human | ground_truth
    ocr_confidence  REAL,
    regex_agrees    INTEGER,
    validation_ok   INTEGER,
    notes           TEXT,
    UNIQUE (invoice_id, field)
);

CREATE TABLE IF NOT EXISTS validation_issues (
    id              INTEGER PRIMARY KEY,
    invoice_id      INTEGER NOT NULL REFERENCES invoices(id) ON DELETE CASCADE,
    code            TEXT NOT NULL,
    severity        TEXT NOT NULL CHECK (severity IN ('error', 'warning')),
    field           TEXT,
    line_no         INTEGER,
    message         TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS gstr2b_returns (
    id              INTEGER PRIMARY KEY,
    buyer_gstin     TEXT NOT NULL,
    return_period   TEXT NOT NULL,                 -- MMYYYY
    file_name       TEXT,
    sha256          TEXT NOT NULL UNIQUE,
    imported_at     TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS gstr2b_invoices (
    id              INTEGER PRIMARY KEY,
    return_id       INTEGER NOT NULL REFERENCES gstr2b_returns(id) ON DELETE CASCADE,
    supplier_gstin  TEXT NOT NULL,
    supplier_name   TEXT,
    invoice_number  TEXT NOT NULL,
    invoice_date    TEXT NOT NULL,
    invoice_value_paise INTEGER NOT NULL,
    place_of_supply TEXT,
    reverse_charge  INTEGER NOT NULL DEFAULT 0,
    taxable_paise   INTEGER NOT NULL,
    igst_paise      INTEGER NOT NULL DEFAULT 0,
    cgst_paise      INTEGER NOT NULL DEFAULT 0,
    sgst_paise      INTEGER NOT NULL DEFAULT 0,
    cess_paise      INTEGER NOT NULL DEFAULT 0,
    itc_available   INTEGER NOT NULL DEFAULT 1
);
CREATE INDEX IF NOT EXISTS ix_gstr2b_invoices_gstin ON gstr2b_invoices(supplier_gstin);

CREATE TABLE IF NOT EXISTS gstr2b_items (
    id              INTEGER PRIMARY KEY,
    gstr2b_invoice_id INTEGER NOT NULL REFERENCES gstr2b_invoices(id) ON DELETE CASCADE,
    item_no         INTEGER NOT NULL,
    gst_rate        TEXT NOT NULL,
    taxable_paise   INTEGER NOT NULL,
    igst_paise      INTEGER NOT NULL DEFAULT 0,
    cgst_paise      INTEGER NOT NULL DEFAULT 0,
    sgst_paise      INTEGER NOT NULL DEFAULT 0,
    cess_paise      INTEGER NOT NULL DEFAULT 0
);

-- One row per classified book invoice and per unmatched GSTR-2B invoice.
CREATE TABLE IF NOT EXISTS matches (
    id              INTEGER PRIMARY KEY,
    run_id          INTEGER REFERENCES runs(id) ON DELETE CASCADE,
    invoice_id      INTEGER REFERENCES invoices(id) ON DELETE CASCADE,
    gstr2b_invoice_id INTEGER REFERENCES gstr2b_invoices(id) ON DELETE CASCADE,
    status          TEXT NOT NULL CHECK (status IN (
                        'matched', 'matched_with_differences', 'missing_in_2b',
                        'in_2b_not_in_books', 'wrong_gstin', 'duplicate')),
    stage           TEXT CHECK (stage IN ('exact', 'fuzzy', 'ml', 'human')),
    score           REAL,
    itc_at_risk_paise INTEGER NOT NULL DEFAULT 0,
    decided_by      TEXT NOT NULL DEFAULT 'system' CHECK (decided_by IN ('system', 'human')),
    duplicate_of_invoice_id INTEGER REFERENCES invoices(id) ON DELETE SET NULL,
    note            TEXT,
    CHECK (invoice_id IS NOT NULL OR gstr2b_invoice_id IS NOT NULL)
);
CREATE INDEX IF NOT EXISTS ix_matches_run ON matches(run_id);

CREATE TABLE IF NOT EXISTS match_diffs (
    id              INTEGER PRIMARY KEY,
    match_id        INTEGER NOT NULL REFERENCES matches(id) ON DELETE CASCADE,
    field           TEXT NOT NULL,
    book_value      TEXT,
    gstr2b_value    TEXT
);

-- Human corrections, kept forever as labelled training data.
CREATE TABLE IF NOT EXISTS corrections (
    id              INTEGER PRIMARY KEY,
    kind            TEXT NOT NULL CHECK (kind IN ('field', 'match')),
    invoice_id      INTEGER REFERENCES invoices(id) ON DELETE SET NULL,
    gstr2b_invoice_id INTEGER REFERENCES gstr2b_invoices(id) ON DELETE SET NULL,
    field           TEXT,                          -- for kind = 'field'
    predicted_value TEXT,
    corrected_value TEXT,
    predicted_match INTEGER,                       -- for kind = 'match': 1 = same invoice
    corrected_match INTEGER,
    features_json   TEXT,                          -- pair features at decision time
    created_at      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);
