"""Parse a GSTR-2B JSON download into `Gstr2bInvoice` rows.

Only the B2B section is used (see the README for the structure and which
fields are unconfirmed). Other sections (B2BA amendments, CDNR credit notes,
ISD, IMPG) are counted and logged but not reconciled in this version.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

from gst_recon.core.logging import get_logger
from gst_recon.core.models import Gstr2bInvoice, to_money

log = get_logger("ingest.gstr2b")
TAX_KEYS = ("igst", "cgst", "sgst", "cess")


class Gstr2bFormatError(ValueError):
    pass


@dataclass
class Gstr2bFile:
    buyer_gstin: str
    return_period: str
    sha256: str
    invoices: list[Gstr2bInvoice]
    skipped_sections: dict[str, int] = field(default_factory=dict)


def parse_date(text: str) -> dt.date:
    for fmt in ("%d-%m-%Y", "%d/%m/%Y", "%Y-%m-%d"):
        try:
            return dt.datetime.strptime(text.strip(), fmt).date()
        except ValueError:
            continue
    raise Gstr2bFormatError(f"unrecognised date {text!r}")


def _money(value: Any) -> Decimal:
    return to_money(0 if value in (None, "") else value)


def parse_gstr2b(payload: dict[str, Any], sha256: str = "") -> Gstr2bFile:
    data = payload.get("data", payload)
    if not isinstance(data, dict) or "docdata" not in data:
        raise Gstr2bFormatError("not a GSTR-2B file: missing data.docdata")
    period = str(data.get("rtnprd", ""))
    docdata = data["docdata"] or {}
    skipped = {k: len(v) for k, v in docdata.items() if k != "b2b" and isinstance(v, list)}
    for section, n in skipped.items():
        log.warning("GSTR-2B section %s (%d suppliers) is not reconciled", section, n)

    invoices: list[Gstr2bInvoice] = []
    for supplier in docdata.get("b2b", []):
        ctin = str(supplier.get("ctin", "")).strip().upper()
        if not ctin:
            raise Gstr2bFormatError("B2B supplier without ctin")
        for inv in supplier.get("inv", []):
            items = inv.get("items") or []
            taxes = {k: sum((_money(i.get(k)) for i in items), Decimal("0.00")) for k in TAX_KEYS}
            taxable = sum((_money(i.get("txval")) for i in items), Decimal("0.00"))
            invoices.append(
                Gstr2bInvoice(
                    supplier_gstin=ctin,
                    supplier_name=supplier.get("trdnm"),
                    invoice_number=str(inv["inum"]).strip(),
                    invoice_date=parse_date(str(inv["dt"])),
                    invoice_value=_money(inv.get("val")),
                    place_of_supply=(
                        str(inv["pos"]).zfill(2) if inv.get("pos") not in (None, "") else None
                    ),
                    reverse_charge=str(inv.get("rev", "N")).upper() == "Y",
                    taxable_value=taxable,
                    itc_available=str(inv.get("itcavl", "Y")).upper() != "N",
                    return_period=period or None,
                    **taxes,
                )
            )
    return Gstr2bFile(
        buyer_gstin=str(data.get("gstin", "")),
        return_period=period,
        sha256=sha256,
        invoices=invoices,
        skipped_sections=skipped,
    )


def load_gstr2b(path: Path) -> Gstr2bFile:
    raw = path.read_bytes()
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise Gstr2bFormatError(f"{path.name}: invalid JSON ({exc})") from exc
    return parse_gstr2b(payload, hashlib.sha256(raw).hexdigest())
