"""Build a complete synthetic dataset: invoice files, ground truth, GSTR-2B, labels.

Output layout (under ``synthetic.output_dir``)::

    invoices/<doc_id>.pdf|.jpg   rendered documents (digital PDF, scanned PDF, photo)
    truth/<doc_id>.json          ground truth for each document
    gstr2b.json                  GSTR-2B in the portal structure
    labels.json                  expected reconciliation outcome per document / 2B row
    manifest.json                seed, config snapshot and counts

Everything derives from ``synthetic.seed``: the same config produces the same
dataset.
"""

from __future__ import annotations

import calendar
import datetime as dt
import json
import random
import shutil
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from gst_recon.core.config import Settings
from gst_recon.core.logging import get_logger
from gst_recon.synthetic.degrade import (
    DegradeParams,
    phone_photo,
    render_pdf_pages,
    save_image_pdf,
    save_jpeg,
    scan,
)
from gst_recon.synthetic.entities import make_buyer, make_suppliers
from gst_recon.synthetic.gstr2b import Gstr2bRow, build_2b, items_by_rate, to_portal_json
from gst_recon.synthetic.invoices import SyntheticInvoice, make_invoice
from gst_recon.synthetic.render import render_pdf

log = get_logger("synthetic")
GENERATOR_VERSION = "1"
RENDER_DPI = 200


@dataclass
class DocRecord:
    doc_id: str
    file: str
    capture: str
    layout: str
    pages: int
    degrade: list[dict[str, Any]] | None  # per page


def _weighted(rng: random.Random, weights: dict[str, float]) -> str:
    keys = list(weights)
    return rng.choices(keys, weights=[weights[k] for k in keys], k=1)[0]


def _period_dates(period: str) -> tuple[dt.date, dt.date]:
    month, year = int(period[:2]), int(period[2:])
    return dt.date(year, month, 1), dt.date(year, month, calendar.monthrange(year, month)[1])


def plan_dataset(settings: Settings) -> dict[str, Any]:
    """Decide every invoice, mismatch and capture without rendering anything."""
    cfg = settings.synthetic
    rng = random.Random(cfg.seed)
    buyer = make_buyer(rng, cfg.buyer_state_code)
    suppliers = make_suppliers(rng, cfg.n_suppliers, cfg.buyer_state_code)
    first, last = _period_dates(cfg.return_period)
    span = (last - first).days

    rates = cfg.mismatch_rates
    n_total = cfg.n_invoices
    n_dup = round(rates.get("duplicate_in_books", 0) * n_total)
    n_orig = n_total - n_dup
    seq = {s.gstin: rng.randint(1, 400) for s in suppliers}

    books: list[SyntheticInvoice] = []
    for i in range(n_orig):
        sup = rng.choice(suppliers)
        seq[sup.gstin] += rng.randint(1, 4)
        date = first + dt.timedelta(days=rng.randint(0, span))
        layout = _weighted(rng, cfg.layouts)
        books.append(make_invoice(rng, f"D{i + 1:04d}", sup, buyer, seq[sup.gstin], date, layout))

    # Assign planted mismatches to distinct original documents.
    order = list(range(n_orig))
    rng.shuffle(order)
    planted: dict[str, str] = {}
    cursor = 0
    for kind in (
        "missing_in_2b",
        "taxable_value_diff",
        "tax_amount_diff",
        "wrong_gstin",
        "invoice_number_format",
        "date_diff",
    ):
        k = round(rates.get(kind, 0) * n_total)
        for idx in order[cursor : cursor + k]:
            planted[books[idx].doc_id] = kind
        cursor += k
    clean = [books[i] for i in order[cursor:]]
    if len(clean) < n_dup:
        raise ValueError("mismatch rates leave too few clean invoices for duplicates")

    duplicates: dict[str, str] = {}
    for j, orig in enumerate(rng.sample(clean, n_dup)):
        dup_id = f"D{n_orig + j + 1:04d}"
        books.append(
            SyntheticInvoice(
                dup_id,
                orig.invoice,
                orig.supplier,
                orig.buyer,
                orig.layout,
                orig.round_off,
                orig.terms,
            )
        )
        duplicates[dup_id] = orig.doc_id

    extra_rows: list[Gstr2bRow] = []
    for j in range(round(rates.get("extra_in_2b", 0) * n_total)):
        sup = rng.choice(suppliers)
        seq[sup.gstin] += rng.randint(1, 4)
        date = first + dt.timedelta(days=rng.randint(0, span))
        si = make_invoice(rng, f"X{j + 1:04d}", sup, buyer, seq[sup.gstin], date, "classic")
        inv = si.invoice
        extra_rows.append(
            Gstr2bRow(
                row_id=f"2B-X{j + 1:04d}",
                ctin=inv.supplier_gstin or "",
                trdnm=inv.supplier_name or "",
                inum=inv.invoice_number or "",
                date=inv.invoice_date,
                pos=inv.place_of_supply or "",  # type: ignore[arg-type]
                items=items_by_rate(inv),
                val=inv.total or 0,
                planted="extra_in_2b",  # type: ignore[arg-type]
            )
        )

    rows, labels = build_2b(books, duplicates, planted, extra_rows, rng)

    captures: dict[str, str] = {}
    for si in books:
        capture = _weighted(rng, cfg.capture_mix)
        if si.layout == "multipage" and capture == "phone_photo":
            capture = "scanned_pdf"  # a single photo cannot hold a multi-page invoice
        captures[si.doc_id] = capture
    return {
        "buyer": buyer,
        "suppliers": suppliers,
        "books": books,
        "rows": rows,
        "labels": labels,
        "captures": captures,
        "duplicates": duplicates,
        "generated": last + dt.timedelta(days=14),
    }


def _render_doc(
    si: SyntheticInvoice,
    capture: str,
    out_dir: Path,
    tmp: Path,
    np_rng: np.random.Generator,
    settings: Settings,
) -> DocRecord:
    noise = settings.synthetic.noise
    pdf_tmp = tmp / f"{si.doc_id}.pdf"
    n_pages = render_pdf(si, pdf_tmp)
    page_params: list[DegradeParams] = []  # one entry per degraded page
    if capture == "digital_pdf":
        dest = out_dir / "invoices" / f"{si.doc_id}.pdf"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(pdf_tmp, dest)
    elif capture == "scanned_pdf":
        pages = render_pdf_pages(pdf_tmp, RENDER_DPI)
        degraded = []
        for page in pages:
            img, params = scan(page, np_rng, noise)
            degraded.append(img)
            page_params.append(params)
        dest = out_dir / "invoices" / f"{si.doc_id}.pdf"
        save_image_pdf(degraded, dest, RENDER_DPI)
    else:
        page = render_pdf_pages(pdf_tmp, RENDER_DPI)[0]
        img, params = phone_photo(page, np_rng, noise)
        page_params.append(params)
        dest = out_dir / "invoices" / f"{si.doc_id}.jpg"
        save_jpeg(img, dest, params.jpeg_quality)
    return DocRecord(
        si.doc_id,
        str(dest.relative_to(out_dir)),
        capture,
        si.layout,
        n_pages,
        [asdict(p) for p in page_params] or None,
    )


def generate_dataset(
    settings: Settings, out_dir: Path | None = None, render: bool = True
) -> dict[str, Any]:
    """Generate the dataset on disk. Returns the manifest."""
    cfg = settings.synthetic
    out = out_dir or settings.resolve(cfg.output_dir)
    if out.exists():
        # Only ever delete a directory this generator created.
        if any(out.iterdir()) and not (out / "manifest.json").is_file():
            raise FileExistsError(f"{out} is not empty and is not a synthetic dataset")
        shutil.rmtree(out)
    (out / "truth").mkdir(parents=True)
    plan = plan_dataset(settings)
    np_rng = np.random.default_rng(cfg.seed)

    records: dict[str, DocRecord] = {}
    with tempfile.TemporaryDirectory() as tmpdir:
        for n, si in enumerate(plan["books"], start=1):
            capture = plan["captures"][si.doc_id]
            if render:
                records[si.doc_id] = _render_doc(si, capture, out, Path(tmpdir), np_rng, settings)
            else:
                records[si.doc_id] = DocRecord(si.doc_id, "", capture, si.layout, 0, None)
            if n % 25 == 0:
                log.info("rendered %d/%d documents", n, len(plan["books"]))

    for si in plan["books"]:
        rec = records[si.doc_id]
        truth = {
            **asdict(rec),
            "invoice": si.invoice.model_dump(mode="json"),
            "round_off": str(si.round_off),
            "duplicate_of": plan["duplicates"].get(si.doc_id),
        }
        (out / "truth" / f"{si.doc_id}.json").write_text(json.dumps(truth, indent=2))

    buyer = plan["buyer"]
    portal = to_portal_json(plan["rows"], buyer.gstin, cfg.return_period, plan["generated"])
    (out / "gstr2b.json").write_text(json.dumps(portal, indent=2))

    labels = {
        "books": [
            {
                **asdict(lb),
                "expected_status": lb.expected_status.value,
                "expected_itc_at_risk": str(lb.expected_itc_at_risk),
            }
            for lb in sorted(plan["labels"], key=lambda x: x.doc_id)
        ],
        "gstr2b": [
            {
                "row_id": r.row_id,
                "planted": r.planted,
                "source_doc": r.source_doc,
                "ctin": r.ctin,
                "inum": r.inum,
                "dt": r.date.isoformat(),
                "expected_status": "in_2b_not_in_books" if r.planted == "extra_in_2b" else None,
            }
            for r in sorted(plan["rows"], key=lambda x: x.row_id)
        ],
    }
    (out / "labels.json").write_text(json.dumps(labels, indent=2))

    counts: dict[str, int] = {}
    for lb in plan["labels"]:
        key = lb.planted or "clean"
        counts[key] = counts.get(key, 0) + 1
    counts["extra_in_2b"] = sum(1 for r in plan["rows"] if r.planted == "extra_in_2b")
    manifest = {
        "generator_version": GENERATOR_VERSION,
        "seed": cfg.seed,
        "return_period": cfg.return_period,
        "buyer_gstin": buyer.gstin,
        "buyer_name": buyer.name,
        "n_documents": len(plan["books"]),
        "n_gstr2b_rows": len(plan["rows"]),
        "captures": {
            c: sum(1 for v in plan["captures"].values() if v == c)
            for c in sorted(set(plan["captures"].values()))
        },
        "layouts": {
            lay: sum(1 for b in plan["books"] if b.layout == lay)
            for lay in sorted({b.layout for b in plan["books"]})
        },
        "planted": dict(sorted(counts.items())),
        "config": cfg.model_dump(mode="json"),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    log.info("synthetic dataset written to %s", out)
    return manifest
