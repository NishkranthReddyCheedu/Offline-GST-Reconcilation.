import datetime as dt
from decimal import Decimal

import pytest

from gst_recon.extract.regex import (
    amounts_in,
    classify_gstins,
    extract_regex,
    find_gstins,
    find_invoice_number,
    parse_amount,
    parse_date,
)
from gst_recon.validate.gstin import make_gstin

SUP = make_gstin("07", "ZZQCD1234E", "1")
BUY = make_gstin("29", "ZZACX4506H", "1")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("15/07/2024", dt.date(2024, 7, 15)),
        ("15-07-2024", dt.date(2024, 7, 15)),
        ("15.07.2024", dt.date(2024, 7, 15)),
        ("2024-07-15", dt.date(2024, 7, 15)),
        ("15-Jul-2024", dt.date(2024, 7, 15)),
        ("July 15, 2024", dt.date(2024, 7, 15)),
        ("15 July 2024", dt.date(2024, 7, 15)),
        ("15/07/24", dt.date(2024, 7, 15)),
        ("31/02/2024", None),
        ("no date here", None),
        ("15-Foo-2024", None),
    ],
)
def test_parse_date(text, expected):
    assert parse_date(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("1,23,456.78", Decimal("123456.78")),
        ("123456.78", Decimal("123456.78")),
        ("Rs.1,000", Decimal("1000.00")),
        ("₹ 99.5", Decimal("99.50")),
        ("abc", None),
    ],
)
def test_parse_amount(text, expected):
    assert parse_amount(text) == expected


def test_amounts_in_line_ignores_partial_numbers():
    assert amounts_in("Grand Total   3,78,072.00") == [Decimal("378072.00")]
    assert amounts_in("Taxable Value 1,000.50 and 200") == [Decimal("1000.50"), Decimal("200")]


def test_find_gstins_repairs_ocr_errors():
    ocr_sup = SUP.replace("1234", "I234")  # OCR read 1 as I
    spaced = BUY[:5] + " " + BUY[5:]
    text = f"GSTIN: {ocr_sup}\nBuyer GSTIN: {spaced}\nNot a gstin: 29ABCDE1234F1Z0"
    assert find_gstins(text) == [SUP, BUY]


def test_classify_gstins():
    lines = [f"GSTIN: {SUP}", "Bill To", "Peacock Agro", f"GSTIN: {BUY}"]
    assert classify_gstins(lines, [SUP, BUY], None) == (SUP, BUY)
    assert classify_gstins([], [BUY, SUP], BUY) == (SUP, BUY)  # business GSTIN wins
    assert classify_gstins([], [], None) == (None, None)


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("Invoice No: ABC/24-25/0042", "ABC/24-25/0042"),
        ("Invoice # CSW-00016", "CSW-00016"),
        ("Inv No: MSW/24-25/0119   Dt: 07.07.2024   POS: 29-Karnataka", "MSW/24-25/0119"),
        ("Invoice No.:      INV2407241", "INV2407241"),
        ("Bill No 77 Dated 01/07/2024", "77"),
    ],
)
def test_find_invoice_number(line, expected):
    assert find_invoice_number([line]) == expected


TEXT = f"""TAX INVOICE
Deccan Electricals Pvt Ltd
GSTIN: {SUP}
Invoice No: 254      Invoice Date: 09/07/2024
Place of Supply: Karnataka (29)
Details of Receiver (Billed to)
Peacock Agro Foods
GSTIN: {BUY}
S.No   Description   HSN/SAC   Qty   Rate   Taxable Value   GST %   Tax Amt
1   LDPE film   3920   10   100.00   1,000.00   18%   180.00
Taxable Value   1,000.00
IGST @ 18%   180.00
Round Off   0.00
Grand Total   1,180.00
For Deccan Electricals Pvt Ltd
Authorised Signatory"""


def test_extract_regex_full_invoice():
    r = extract_regex(TEXT)
    assert r.supplier_gstin == SUP and r.buyer_gstin == BUY
    assert r.invoice_number == "254"
    assert r.invoice_date == dt.date(2024, 7, 9)
    assert r.place_of_supply == "29"
    assert r.taxable_value == Decimal("1000.00")
    assert r.igst == Decimal("180.00")  # the 18% rate is not read as an amount
    assert r.cgst is None and r.sgst is None
    assert r.total == Decimal("1180.00")
    assert r.supplier_name == "Deccan Electricals Pvt Ltd"


def test_cgst_sgst_lines_with_split_rates():
    text = "Taxable Value 3,24,732.91\nCGST @ 2.5%/9%   26,669.37\nSGST @ 2.5%/9%  26,669.37"
    r = extract_regex(text)
    assert r.cgst == Decimal("26669.37") and r.sgst == Decimal("26669.37")
