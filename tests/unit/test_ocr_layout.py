from gst_recon.core.models import BBox, OcrWord, PageText, TextSource
from gst_recon.ocr.layout import document_text, group_lines, line_text, page_to_text
from gst_recon.ocr.rapidocr import to_page_text


def w(text, x0, y0, x1=None, y1=None):
    x1 = x1 if x1 is not None else x0 + 8 * len(text)
    y1 = y1 if y1 is not None else y0 + 12
    return OcrWord(text=text, confidence=90, bbox=BBox(x0=x0, y0=y0, x1=x1, y1=y1))


def test_group_lines_orders_by_y_then_x():
    words = [w("World", 60, 101), w("Hello", 0, 100), w("Next", 0, 130), w("line", 40, 131)]
    lines = group_lines(words)
    assert [[x.text for x in line] for line in lines] == [["Hello", "World"], ["Next", "line"]]


def test_line_text_marks_column_gaps():
    line = [w("Total", 0, 0), w("1,180.00", 400, 0)]
    assert line_text(line) == "Total   1,180.00"
    assert line_text([w("Tax", 0, 0), w("Invoice", 30, 0)]) == "Tax Invoice"
    assert line_text([]) == ""
    assert group_lines([]) == []


def test_page_and_document_text():
    p1 = PageText(page_no=1, source=TextSource.OCR, width=100, height=100, words=[w("A", 0, 0)])
    p2 = p1.model_copy(update={"page_no": 2})
    assert page_to_text(p1) == "A"
    assert document_text([p1]) == "A"
    assert "--- page 2 ---" in document_text([p1, p2])


def test_rapidocr_lines_split_into_words():
    result = [[[[0, 0], [100, 0], [100, 20], [0, 20]], "GSTIN 29ABC", 0.9]]
    page = to_page_text(result, 200, 100, 1)
    assert [x.text for x in page.words] == ["GSTIN", "29ABC"]
    assert page.words[0].bbox.x1 <= page.words[1].bbox.x0
    assert page.words[0].confidence == 90
