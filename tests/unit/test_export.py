import datetime as dt
import xml.etree.ElementTree as ET
from decimal import Decimal

import pytest

from gst_recon.core.models import Gstr2bInvoice, Invoice, MatchStatus
from gst_recon.export.emails import draft_emails, write_emails
from gst_recon.export.register import RegisterRow
from gst_recon.export.tally import tally_xml, voucher_entries
from gst_recon.validate.gstin import make_gstin

SUP = make_gstin("29", "ZZQCD1234E")
SUP2 = make_gstin("07", "ZZKLM5678P")


def inv(**kw):
    base = dict(
        supplier_name="Acme & Sons",
        supplier_gstin=SUP,
        invoice_number="A/1",
        invoice_date=dt.date(2024, 7, 15),
        taxable_value="1000.00",
        cgst="90.00",
        sgst="90.00",
        total="1180.00",
    )
    base.update(kw)
    return Invoice(**base)


def g2b(**kw):
    base = dict(
        supplier_gstin=SUP,
        invoice_number="A/1",
        invoice_date=dt.date(2024, 7, 15),
        invoice_value="1180.00",
        taxable_value="1000.00",
        cgst="80.00",
        sgst="80.00",
        return_period="072024",
    )
    base.update(kw)
    return Gstr2bInvoice(**base)


def test_voucher_balances_with_round_off(settings):
    cfg = settings.export.tally
    entries = voucher_entries(inv(total="1180.40"), cfg, "Acme")
    assert sum(e.amount for e in entries) == 0
    assert entries[-1].ledger == cfg.round_off_ledger and entries[-1].amount == Decimal("-0.40")
    igst = voucher_entries(inv(cgst=None, sgst=None, igst="180.00"), cfg, "Acme")
    assert [e.ledger for e in igst] == ["Acme", cfg.purchase_ledger, cfg.igst_ledger]
    with pytest.raises(ValueError):
        voucher_entries(inv(total=None), cfg, "Acme")


def test_tally_xml_structure(settings):
    xml = tally_xml(
        [inv(), inv(invoice_number="B/2", supplier_name="X <Y>")], settings.export.tally
    )
    assert b"verify by importing into TallyPrime" in xml
    root = ET.fromstring(xml)  # noqa: S314 - our own output; checks it is well-formed
    assert root.findtext("HEADER/TALLYREQUEST") == "Import Data"
    vouchers = root.findall(".//VOUCHER")
    assert len(vouchers) == 2
    v = vouchers[0]
    assert v.get("VCHTYPE") == "Purchase" and v.findtext("DATE") == "20240715"
    assert v.findtext("REFERENCE") == "A/1" and v.findtext("PARTYGSTIN") == SUP
    amounts = [Decimal(e.findtext("AMOUNT")) for e in v.findall("ALLLEDGERENTRIES.LIST")]
    assert sum(amounts) == 0
    assert vouchers[1].findtext("PARTYLEDGERNAME") == "X <Y>"


def row(status, book=None, g=None, diffs=None):
    return RegisterRow(
        status=status,
        invoice_id=1 if book else None,
        gstr2b_id=1 if g else None,
        book=book,
        row=g,
        itc_at_risk=Decimal("20.00"),
        stage=None,
        score=None,
        differences=diffs or {},
    )


def test_email_drafts_group_by_supplier(tmp_path):
    rows = [
        row(MatchStatus.MISSING_IN_2B, inv()),
        row(
            MatchStatus.MATCHED_WITH_DIFFERENCES,
            inv(invoice_number="A/2"),
            g2b(),
            {"tax": ("180.00", "160.00")},
        ),
        row(MatchStatus.MATCHED, inv(invoice_number="A/3"), g2b()),
        row(MatchStatus.DUPLICATE, inv(invoice_number="A/4")),
        row(
            MatchStatus.WRONG_GSTIN,
            inv(supplier_gstin=SUP2, supplier_name="Beta"),
            g2b(supplier_gstin=SUP2),
        ),
    ]
    drafts = draft_emails(rows, "Demo Buyer", "072024")
    assert set(drafts) == {SUP, SUP2}
    text = drafts[SUP]
    assert "2 invoice(s)" in text and "07/2024" in text
    assert "A/1" in text and "A/2" in text and "A/3" not in text and "A/4" not in text
    assert "tax: our invoice 180.00, GSTR-2B 160.00" in text
    assert "Rs 1,180.00" in text and "Demo Buyer" in text
    paths = write_emails(tmp_path, drafts)
    assert sorted(p.name for p in paths) == sorted(f"{g}.txt" for g in drafts)


def test_excel_register(tmp_path, settings):
    from openpyxl import load_workbook

    from gst_recon.export.excel import write_register
    from gst_recon.match.itc import ItcSummary

    rows = [
        row(MatchStatus.MATCHED, inv(invoice_number="A/3"), g2b(cgst="90.00", sgst="90.00")),
        row(MatchStatus.MISSING_IN_2B, inv()),
        row(
            MatchStatus.MATCHED_WITH_DIFFERENCES,
            inv(invoice_number="A/2"),
            g2b(),
            {"tax": ("180.00", "160.00")},
        ),
    ]
    summary = ItcSummary(
        {s.value: Decimal(0) for s in MatchStatus},
        Decimal("200.00"),
        {s.value: 1 for s in MatchStatus},
        Decimal(540),
        Decimal(340),
        Decimal(0),
        Decimal(200),
        58.82,
        False,
    )
    from gst_recon.core.models import ValidationIssue

    path = write_register(
        tmp_path / "r.xlsx",
        rows,
        summary,
        {1: [ValidationIssue(code="totals_mismatch", message="m")]},
        dt.datetime(2024, 8, 1, 10, 0),
    )
    wb = load_workbook(path)
    assert wb.sheetnames == ["Summary", "Exceptions", "All results", "Validation issues"]
    assert "not tax advice" in wb["Summary"]["A2"].value
    exc = wb["Exceptions"]
    assert exc.max_row == 3  # header + 2 (the plain match is left out)
    assert exc["A2"].value in ("Missing in GSTR-2B", "Matched with differences")
    assert wb["All results"].max_row == 4
    assert wb["Validation issues"]["D2"].value == "totals_mismatch"
    assert "##" in exc["F2"].number_format  # Indian grouping format


def test_export_all(settings, repo, tmp_path):
    from gst_recon.service import export_all, import_gstr2b, process_file, reconcile_db
    from tests.fixtures import sample_pdf
    from tests.unit.test_service import gstr2b_file

    with pytest.raises(ValueError, match="reconciliation first"):
        export_all(settings, repo, tmp_path)
    path, si = sample_pdf(tmp_path)
    process_file(path, settings, repo, engine=None, llm=None)
    import_gstr2b(gstr2b_file(tmp_path, si, inum="OTHER/1"), repo)
    reconcile_db(settings, repo, None)
    res = export_all(settings, repo, tmp_path / "out")
    assert res.register.is_file() and res.tally.is_file()
    assert len(res.emails) == 1  # the supplier whose invoice is missing in 2B
    assert res.tally_vouchers + sum(res.tally_skipped.values()) == 1


def test_unreviewed_invoices_are_not_quoted_to_suppliers():
    pending = row(MatchStatus.MISSING_IN_2B, inv(invoice_number="P/1"))
    pending.book_status = "needs_review"
    done = row(MatchStatus.MISSING_IN_2B, inv(invoice_number="R/1"))
    done.book_status = "reviewed"
    text = draft_emails([pending, done], None)[SUP]
    assert "R/1" in text and "P/1" not in text
    assert draft_emails([pending], None) == {}
