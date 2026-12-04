import datetime as dt
import json
from decimal import Decimal

from gst_recon.core.models import BBox, FieldSource, OcrWord, PageText, TextSource
from gst_recon.extract.llm import parse_llm_json
from gst_recon.extract.merge import (
    arithmetic_residual,
    choose,
    field_ocr_confidence,
    merge,
    normalise_llm,
    squash,
)
from gst_recon.extract.regex import RegexFields
from gst_recon.extract.schema import LlmInvoice, LlmLine, llm_json_schema
from gst_recon.validate.gstin import make_gstin

SUP = make_gstin("07", "ZZQCD1234E", "1")
BUY = make_gstin("29", "ZZACX4506H", "1")


def llm_invoice(**over):
    base = dict(
        supplier_name="Deccan Electricals Pvt Ltd",
        supplier_gstin=SUP,
        buyer_gstin=BUY,
        invoice_number="254",
        invoice_date="2024-07-09",
        place_of_supply="Karnataka",
        taxable_value=1000.0,
        cgst=None,
        sgst=None,
        igst=180.0,
        cess=None,
        total=1180.0,
        line_items=[
            LlmLine(
                description="LDPE film",
                hsn_sac="3920",
                qty=10,
                rate=100,
                taxable_value=1000,
                gst_rate=18,
            )
        ],
    )
    base.update(over)
    return LlmInvoice.model_validate(base)


def regex_fields(**over):
    base = dict(
        supplier_name="Deccan Electricals Pvt Ltd",
        supplier_gstin=SUP,
        buyer_gstin=BUY,
        invoice_number="254",
        invoice_date=dt.date(2024, 7, 9),
        place_of_supply="29",
        taxable_value=Decimal("1000.00"),
        igst=Decimal("180.00"),
        total=Decimal("1180.00"),
    )
    base.update(over)
    return RegexFields(**base)


def page(words=(), source=TextSource.OCR):
    return PageText(
        page_no=1,
        source=source,
        width=100,
        height=100,
        words=[OcrWord(text=t, confidence=c, bbox=BBox(x0=0, y0=0, x1=1, y1=1)) for t, c in words],
    )


TEXT = f"GSTIN {SUP} Invoice No 254 Total 1,180.00 Taxable 1,000.00 {BUY}"


def test_schema_requires_all_keys_and_caps_lines():
    schema = llm_json_schema(7)
    assert set(schema["required"]) == {f.alias for f in LlmInvoice.model_fields.values()}
    assert schema["properties"]["lines"]["maxItems"] == 7
    assert "inv_no" in schema["properties"] and "title" not in schema["properties"]["inv_no"]


def test_parse_llm_json_handles_truncation():
    full = llm_invoice().model_dump_json(by_alias=True)
    assert parse_llm_json(full).invoice_number == "254"
    truncated = full[: full.index('"lines"') + 30]
    recovered = parse_llm_json(truncated)
    assert recovered.invoice_number == "254" and recovered.line_items == []
    assert parse_llm_json("garbage").invoice_number is None


def test_normalise_llm_values():
    vals = normalise_llm(llm_invoice(supplier_gstin=SUP.lower(), place_of_supply="29-Karnataka"))
    assert vals["supplier_gstin"] == SUP
    assert vals["place_of_supply"] == "29"
    assert vals["invoice_date"] == dt.date(2024, 7, 9)
    assert vals["total"] == Decimal("1180.00")


def test_choose_rules():
    sq = squash(TEXT)
    assert choose("invoice_number", "254", "254", sq).agreement == 1.0
    c = choose("invoice_number", None, "254", sq)
    assert c.agreement == 0.5 and c.source is FieldSource.REGEX
    bad = SUP[:14] + ("0" if SUP[14] != "0" else "1")
    c = choose("supplier_gstin", bad, SUP, sq)
    assert c.value == SUP and c.agreement == 0.0
    c = choose("invoice_number", "2S4", "254", sq)  # LLM value not in text -> regex
    assert c.value == "254"
    assert choose("total", None, None, sq).value is None


def test_arithmetic_decides_disputed_amounts(settings):
    llm = llm_invoice(total=1108.0)  # transposed digits
    inv, ev = merge(llm, regex_fields(), [page(source=TextSource.TEXT_LAYER)], TEXT, settings)
    assert inv.total == Decimal("1180.00")
    assert ev["total"].source is FieldSource.REGEX and ev["total"].regex_agrees is False
    assert any("arithmetic" in n for n in ev["total"].notes)
    assert arithmetic_residual({"taxable_value": None}) is None


def test_confidence_reflects_agreement_and_ocr(settings):
    pages = [page([("254", 95), (SUP, 40), ("1,180.00", 90)])]
    inv, ev = merge(llm_invoice(), regex_fields(), pages, TEXT, settings)
    assert inv.line_items[0].gst_rate == Decimal("18")
    # agreed + valid + well-read field is confident; a poorly read field less so
    assert ev["invoice_number"].confidence > ev["supplier_gstin"].confidence
    assert ev["supplier_gstin"].ocr_confidence == 0.4
    # a missing field gets zero confidence
    _inv2, ev2 = merge(llm_invoice(cess=None), regex_fields(), pages, TEXT, settings)
    assert ev2["cess"].confidence == 0.0


def test_regex_only_merge(settings):
    inv, ev = merge(None, regex_fields(), [page(source=TextSource.TEXT_LAYER)], TEXT, settings)
    assert inv.invoice_number == "254" and inv.line_items == []
    assert ev["invoice_number"].source is FieldSource.REGEX


def test_field_ocr_confidence():
    assert field_ocr_confidence(None, []) is None
    assert field_ocr_confidence("x", [page(source=TextSource.TEXT_LAYER)]) == 1.0
    assert field_ocr_confidence("ZZ", [page([("AB", 90)])]) is None
    assert field_ocr_confidence(dt.date(2024, 7, 9), [page([("09/07/2024", 80)])]) == 0.8


def test_llm_json_round_trip():
    assert LlmInvoice.model_validate(json.loads(llm_invoice().model_dump_json())) == llm_invoice()


# Regressions found by the Phase 3 benchmark (documents D0008, D0012, D0015, D0033).


def test_llm_zero_tax_means_absent():
    vals = normalise_llm(llm_invoice(cgst=0.0, sgst=0.0, cess=0.0))
    assert vals["cgst"] is None and vals["sgst"] is None and vals["cess"] is None
    assert vals["igst"] == Decimal("180.00")
    assert normalise_llm(llm_invoice(taxable_value=0.0))["taxable_value"] == Decimal("0.00")


def test_llm_gstin_failing_checksum_is_dropped(settings):
    vals = normalise_llm(llm_invoice(supplier_gstin="19ZZXCI8MBIIZL", buyer_gstin=BUY + "X"))
    assert vals["supplier_gstin"] is None and vals["buyer_gstin"] is None
    _, ev = merge(
        llm_invoice(supplier_gstin="19ZZXCI8MBIIZL"),
        regex_fields(supplier_gstin=None),
        [],
        TEXT,
        settings,
    )
    assert ev["supplier_gstin"].confidence == 0.0
    assert any("check digit" in n for n in ev["supplier_gstin"].notes)


def test_swapped_gstins_resolved_by_business_gstin():
    sq = squash(TEXT)
    c = choose("supplier_gstin", BUY, SUP, sq, business_gstin=BUY)
    assert c.value == SUP and c.source is FieldSource.REGEX
    c = choose("buyer_gstin", SUP, BUY, sq, business_gstin=BUY)
    assert c.value == BUY
    other = make_gstin("27", "ZZKLM5678P", "1")
    c = choose("supplier_gstin", other, SUP, sq)  # both valid, no business rule
    assert c.value == SUP  # label-anchored regex read wins


def test_bare_dash_is_not_an_invoice_number():
    from gst_recon.extract.regex import find_invoice_number

    assert find_invoice_number(["Invoice No: —"]) is None
    assert find_invoice_number(["Invoice No: VIP-00137"]) == "VIP-00137"
