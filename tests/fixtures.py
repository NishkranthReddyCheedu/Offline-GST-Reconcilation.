"""Small synthetic documents built on the fly for tests (nothing stored in git)."""

from __future__ import annotations

import datetime as dt
import random
from pathlib import Path

from gst_recon.synthetic.entities import make_buyer, make_suppliers
from gst_recon.synthetic.invoices import SyntheticInvoice, make_invoice
from gst_recon.synthetic.render import render_pdf


def sample_invoice(layout: str = "classic", seed: int = 3, intra: bool = True) -> SyntheticInvoice:
    rng = random.Random(seed)
    buyer = make_buyer(rng, "29")
    suppliers = make_suppliers(rng, 4, "29")
    sup = suppliers[0] if intra else suppliers[1]  # even index = buyer's state
    return make_invoice(rng, "T0001", sup, buyer, 42, dt.date(2024, 7, 15), layout)


def sample_pdf(
    tmp: Path, layout: str = "classic", seed: int = 3, intra: bool = True
) -> tuple[Path, SyntheticInvoice]:
    si = sample_invoice(layout, seed, intra)
    path = tmp / f"{layout}_{seed}.pdf"
    render_pdf(si, path)
    return path, si
