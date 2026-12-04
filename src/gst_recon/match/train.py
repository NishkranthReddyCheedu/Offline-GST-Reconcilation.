"""Training data and training for the pair classifier.

Sources:
1. Synthetic plans generated from seeds that differ from the evaluation seed
   (no leakage), with extraction-style noise injected on the books side so the
   model sees OCR-like errors.
2. Human match decisions saved from the review UI (`corrections` table).
"""

from __future__ import annotations

import datetime as dt
import json
import random
import sqlite3
from decimal import Decimal

import numpy as np

from gst_recon.core.config import Settings
from gst_recon.core.logging import get_logger
from gst_recon.core.models import Gstr2bInvoice, Invoice
from gst_recon.match.classifier import PairClassifier, train_classifier
from gst_recon.match.engine import Reconciler
from gst_recon.match.features import FEATURE_NAMES, pair_features
from gst_recon.synthetic.generate import plan_dataset
from gst_recon.synthetic.gstr2b import Gstr2bRow

log = get_logger("match.train")
DEFAULT_TRAIN_SEEDS = (101, 202, 303)
TRAIN_INVOICES_PER_SEED = 200  # independent of the size of the evaluation dataset
_OCR_SWAPS = {
    "0": "O",
    "1": "I",
    "5": "S",
    "8": "B",
    "O": "0",
    "I": "1",
    "S": "5",
    "B": "8",
    "/": "-",
    "-": "/",
}


def row_to_model(row: Gstr2bRow, period: str | None = None) -> Gstr2bInvoice:
    taxes = {
        k: sum((Decimal(str(i[k])) for i in row.items), Decimal(0))
        for k in ("igst", "cgst", "sgst", "cess")
    }
    return Gstr2bInvoice(
        supplier_gstin=row.ctin,
        supplier_name=row.trdnm,
        invoice_number=row.inum,
        invoice_date=row.date,
        invoice_value=row.val,
        place_of_supply=row.pos,
        taxable_value=row.taxable,
        return_period=period,
        **taxes,
    )


def add_extraction_noise(inv: Invoice, rng: random.Random, rate: float) -> Invoice:
    """Mimic extraction mistakes so the classifier is robust to them."""
    if rng.random() >= rate:
        return inv
    kind = rng.choice(["inv_no", "total", "date", "gstin", "name"])
    upd: dict[str, object] = {}
    if kind == "inv_no" and inv.invoice_number:
        s = list(inv.invoice_number)
        idx = [i for i, c in enumerate(s) if c in _OCR_SWAPS]
        if idx:
            i = rng.choice(idx)
            s[i] = _OCR_SWAPS[s[i]]
            upd["invoice_number"] = "".join(s)
    elif kind == "total" and inv.total is not None:
        upd["total"] = inv.total + rng.choice([-1, 1]) * Decimal(rng.choice([10, 100, 1000]))
    elif kind == "date" and inv.invoice_date is not None:
        upd["invoice_date"] = inv.invoice_date + dt.timedelta(days=rng.choice([-1, 1, 30]))
    elif kind == "gstin" and inv.supplier_gstin:
        g = list(inv.supplier_gstin)
        i = rng.randrange(2, 12)
        g[i] = _OCR_SWAPS.get(g[i], g[i])
        upd["supplier_gstin"] = "".join(g)
    elif kind == "name" and inv.supplier_name:
        upd["supplier_name"] = inv.supplier_name.split()[0]
    return inv.model_copy(update=upd) if upd else inv


def synthetic_pairs(
    settings: Settings,
    seed: int,
    noise_rate: float = 0.2,
    n_invoices: int = TRAIN_INVOICES_PER_SEED,
) -> tuple[np.ndarray, np.ndarray]:
    s = settings.model_copy(
        update={
            "synthetic": settings.synthetic.model_copy(
                update={"seed": seed, "n_invoices": n_invoices}
            )
        }
    )
    plan = plan_dataset(s)
    rng = random.Random(seed)
    dup_ids = set(plan["duplicates"])
    books = {
        b.doc_id: add_extraction_noise(b.invoice, rng, noise_rate)
        for b in plan["books"]
        if b.doc_id not in dup_ids
    }
    rows = {r.row_id: row_to_model(r) for r in plan["rows"]}
    positives = {
        (lb.doc_id, lb.expected_2b_row)
        for lb in plan["labels"]
        if lb.expected_2b_row and lb.doc_id in books
    }
    rec = Reconciler(s)
    pairs = {(bk, rk) for bk, b in books.items() for rk, r in rows.items() if rec._blocked(b, r)}
    pairs |= positives
    x, y = [], []
    for bk, rk in sorted(pairs):
        x.append(pair_features(books[bk], rows[rk], settings.match.strip_fiscal_year_prefix))
        y.append(int((bk, rk) in positives))
    return np.array(x, dtype=float), np.array(y, dtype=int)


def correction_pairs(conn: sqlite3.Connection) -> tuple[np.ndarray, np.ndarray]:
    """Human match decisions recorded in the review UI."""
    xs, ys = [], []
    for row in conn.execute(
        "SELECT features_json, corrected_match FROM corrections "
        "WHERE kind = 'match' AND features_json IS NOT NULL "
        "AND corrected_match IS NOT NULL"
    ):
        feats = json.loads(row[0])
        if isinstance(feats, dict) and set(FEATURE_NAMES) <= set(feats):
            xs.append([float(feats[n]) for n in FEATURE_NAMES])
            ys.append(int(row[1]))
    return np.array(xs, dtype=float).reshape(-1, len(FEATURE_NAMES)), np.array(ys, dtype=int)


def train_pair_classifier(
    settings: Settings,
    seeds: tuple[int, ...] = DEFAULT_TRAIN_SEEDS,
    conn: sqlite3.Connection | None = None,
    human_weight: int = 5,
) -> PairClassifier:
    """Train on synthetic pairs plus human corrections (each repeated `human_weight` times)."""
    parts_x, parts_y = [], []
    for seed in seeds:
        if seed == settings.synthetic.seed:
            raise ValueError(f"training seed {seed} equals the evaluation seed")
        x, y = synthetic_pairs(settings, seed)
        parts_x.append(x)
        parts_y.append(y)
    n_human = 0
    if conn is not None:
        hx, hy = correction_pairs(conn)
        n_human = len(hy)
        if n_human:
            parts_x.extend([hx] * human_weight)
            parts_y.extend([hy] * human_weight)
    x, y = np.vstack(parts_x), np.concatenate(parts_y)
    clf = train_classifier(x, y, settings.match.ml.model, seed=seeds[0])
    clf.meta = {
        "seeds": list(seeds),
        "human_corrections": n_human,
        "trained_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
    }
    log.info(
        "trained %s on %d pairs (%d positive, %d human)", clf.kind, len(y), int(y.sum()), n_human
    )
    return clf
