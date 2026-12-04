from decimal import Decimal

import pytest

from gst_recon.extract.table import parse_line_items, parse_row

RATES = [Decimal(r) for r in ("0", "0.25", "3", "5", "6", "12", "18", "28", "40")]


@pytest.mark.parametrize(
    ("line", "taxable", "rate", "qty"),
    [
        # classic: S.No Desc HSN Qty Rate Taxable GST% TaxAmt
        (
            "1 LDPE packing film roll 3920 109.36 1,754.05 1,91,822.91 18% 34,528.12",
            "191822.91",
            "18",
            "109.36",
        ),
        # modern: Desc HSN Qty UnitPrice GST Amount
        ("Laptop 14 inch i5   8471   2   40,221.68   18%   80,443.36", "80443.36", "18", "2"),
        # letterhead: HSN Desc Rate Qty Taxable GST
        ("9965  Freight charges (road)   17,036.96   1   17,036.96   5%", "17036.96", "5", "1"),
        # compact intra-state: CGST/SGST pair, no rate column -> 2 x 454.34 / 7572.32 = 12%
        ("2 Copier paper A4 75 GSM   4802   28   7572.32   454.34   454.34", "7572.32", "12", "28"),
        # compact, one-unit service: the pair must not be read as 1 x 314.35
        ("1 Freight charges (road)   9965   1   12574.19   314.35   314.35", "12574.19", "5", "1"),
        # compact inter-state: single IGST amount
        ("3 Office chair ergonomic   9401   2   9000.00   1620.00", "9000.00", "18", "2"),
    ],
)
def test_parse_row_layouts(line, taxable, rate, qty):
    item = parse_row(line, RATES)
    assert item is not None
    assert item.taxable_value == Decimal(taxable)
    assert item.gst_rate == Decimal(rate)
    assert item.quantity == Decimal(qty)


@pytest.mark.parametrize(
    "line",
    [
        "Taxable Value   3,24,732.91",
        "CGST @ 9%   26,669.37",
        "Invoice Date: 15/07/2024",
        "S.No Description HSN/SAC Qty Rate Taxable Value GST % Tax Amt",
        "Phone: +91 70904 25118",
    ],
)
def test_non_rows_ignored(line):
    assert parse_row(line, RATES) is None


def test_parse_line_items_multi():
    text = "header\n1 A 1234 2 10.00 20.00 18% 3.60\n2 B 567890 1 5.50 5.50 5% 0.28\nTotal 25.50"
    items = parse_line_items(text, [5, 18])
    assert [i.hsn_sac for i in items] == ["1234", "567890"]
    assert items[1].taxable_value == Decimal("5.50")
