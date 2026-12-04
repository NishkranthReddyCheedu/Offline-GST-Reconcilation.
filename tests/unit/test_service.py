import datetime as dt
import json
from decimal import Decimal

import pytest

from gst_recon.core.models import FieldSource, MatchStage, MatchStatus
from gst_recon.match.train import correction_pairs
from gst_recon.review.corrections import apply_field_corrections, record_match_decision
from gst_recon.service import import_gstr2b, process_file, reconcile_db
from tests.fixtures import sample_pdf

TODAY = dt.date(2024, 8, 1)


@pytest.fixture
def processed(settings, repo, tmp_path):
    path, si = sample_pdf(tmp_path)
    out = process_file(path, settings, repo, engine=None, llm=None)
    return path, si, out


def gstr2b_file(tmp_path, si, **change):
    inv = si.invoice
    tax = {
        "igst": float(inv.igst or 0),
        "cgst": float(inv.cgst or 0),
        "sgst": float(inv.sgst or 0),
        "cess": float(inv.cess or 0),
    }
    payload = {
        "data": {
            "gstin": inv.buyer_gstin,
            "rtnprd": "072024",
            "docdata": {
                "b2b": [
                    {
                        "ctin": inv.supplier_gstin,
                        "trdnm": inv.supplier_name,
                        "inv": [
                            {
                                "inum": change.get("inum", inv.invoice_number),
                                "dt": inv.invoice_date.strftime("%d-%m-%Y"),
                                "val": float(inv.total),
                                "pos": inv.place_of_supply,
                                "rev": "N",
                                "itcavl": "Y",
                                "items": [
                                    {"num": 1, "rt": 18, "txval": float(inv.taxable_value), **tax}
                                ],
                            }
                        ],
                    },
                ]
            },
        }
    }
    p = tmp_path / "2b.json"
    p.write_text(json.dumps(payload))
    return p


def test_process_file_stores_everything(processed, repo, settings):
    path, si, out = processed
    assert out.error is None and not out.skipped and out.invoice_id is not None
    inv = repo.get_invoice(out.invoice_id)
    assert inv.invoice_number == si.invoice.invoice_number
    assert inv.total == si.invoice.total
    assert len(inv.line_items) == len(si.invoice.line_items)
    pages = repo.get_pages(out.document_id)
    assert pages and all(p["source"] == "text_layer" for p in pages)
    from pathlib import Path

    assert Path(pages[0]["image_path"]).is_file()
    assert repo.get_evidence(out.invoice_id)["total"].confidence > 0
    row = repo.invoice_row(out.invoice_id)
    assert row["file_name"] == path.name


def test_same_file_is_not_processed_twice(processed, repo, settings):
    path, _, first = processed
    again = process_file(path, settings, repo, engine=None, llm=None)
    assert again.skipped and again.invoice_id == first.invoice_id
    assert repo.count("invoices") == 1


def test_bad_file_reports_error(settings, repo, tmp_path):
    bad = tmp_path / "x.txt"
    bad.write_text("not an invoice")
    out = process_file(bad, settings, repo, engine=None, llm=None)
    assert out.error and out.invoice_id is None
    assert repo.count("documents") == 0


def test_import_gstr2b_once(processed, repo, tmp_path):
    _, si, _ = processed
    p = gstr2b_file(tmp_path, si)
    first = import_gstr2b(p, repo)
    assert first.n_invoices == 1 and not first.already_imported
    again = import_gstr2b(p, repo)
    assert again.already_imported and again.return_id == first.return_id


def test_reconcile_db_and_persisted_matches(processed, repo, settings, tmp_path):
    _, si, out = processed
    import_gstr2b(gstr2b_file(tmp_path, si), repo)
    rec = reconcile_db(settings, repo, classifier=None)
    by_book = rec.result.by_book()
    assert by_book[str(out.invoice_id)].status is MatchStatus.MATCHED
    stored = repo.get_matches(rec.run_id)
    assert [m.status for m in stored] == [MatchStatus.MATCHED]
    assert repo.latest_run_id("match") == rec.run_id
    assert rec.summary.total_at_risk == 0


def test_human_rejection_then_confirmation(processed, repo, settings, tmp_path):
    _, si, out = processed
    import_gstr2b(gstr2b_file(tmp_path, si, inum="OTHER/1"), repo)
    gid = repo.list_gstr2b_ids()[0]
    record_match_decision(
        settings, repo, out.invoice_id, gid, same_invoice=False, predicted_same=True
    )
    rec = reconcile_db(settings, repo, None)
    assert rec.result.by_book()[str(out.invoice_id)].status is MatchStatus.MISSING_IN_2B
    record_match_decision(
        settings, repo, out.invoice_id, gid, same_invoice=True, predicted_same=False
    )
    rec = reconcile_db(settings, repo, None)
    m = rec.result.by_book()[str(out.invoice_id)]
    assert m.stage is MatchStage.HUMAN and "invoice_number" in m.differing_fields
    stored = repo.get_matches(rec.run_id)[0]
    assert stored.stage is MatchStage.HUMAN
    _, y = correction_pairs(repo.conn)
    assert y.tolist() == [0, 1]  # both decisions are training data


def test_field_corrections(processed, repo, settings):
    _, si, out = processed
    wrong_total = si.invoice.total + Decimal(100)
    apply_field_corrections(settings, repo, out.invoice_id, {"total": wrong_total}, TODAY)
    assert {i.code for i in repo.get_issues(out.invoice_id)} >= {"totals_mismatch"}
    apply_field_corrections(settings, repo, out.invoice_id, {"total": si.invoice.total}, TODAY)
    ev = repo.get_evidence(out.invoice_id)["total"]
    assert ev.source is FieldSource.HUMAN and ev.confidence == 1.0
    assert repo.get_issues(out.invoice_id) == []
    assert repo.invoice_row(out.invoice_id)["status"] == "reviewed"
    rows = repo.conn.execute(
        "SELECT field, predicted_value, corrected_value FROM corrections "
        "WHERE kind = 'field' ORDER BY id"
    ).fetchall()
    assert [tuple(r) for r in rows] == [
        ("total", str(si.invoice.total), str(wrong_total)),
        ("total", str(wrong_total), str(si.invoice.total)),
    ]
    with pytest.raises(ValueError, match="unknown fields"):
        apply_field_corrections(settings, repo, out.invoice_id, {"colour": "red"})


def test_page_text_round_trip(processed, repo):
    from gst_recon.ocr.layout import document_text

    _, si, out = processed
    text = document_text(repo.get_page_texts(out.document_id))
    assert si.invoice.invoice_number in text


def test_retrain_uses_corrections(processed, repo, settings, tmp_path):
    from gst_recon.review.retrain import retrain

    _, si, out = processed
    import_gstr2b(gstr2b_file(tmp_path, si, inum="OTHER/1"), repo)
    gid = repo.list_gstr2b_ids()[0]
    record_match_decision(settings, repo, out.invoice_id, gid, True, False)
    apply_field_corrections(
        settings,
        repo,
        out.invoice_id,
        {"supplier_name": "Fixed Name", "total": si.invoice.total},
        TODAY,
    )
    s = settings.model_copy(
        update={
            "synthetic": settings.synthetic.model_copy(update={"n_invoices": 40}),
            "match": settings.match.model_copy(
                update={
                    "ml": settings.match.ml.model_copy(
                        update={"model_path": tmp_path / "clf.joblib"}
                    )
                }
            ),
        }
    )
    report = retrain(s, repo.conn)
    assert report.n_human_match_decisions == 1
    assert report.classifier_path.is_file()
    assert report.corrections_by_field == {"supplier_name": 1}  # unchanged total not counted
    line = json.loads(report.field_corrections_path.read_text().splitlines()[0])
    assert line["corrected"] == "Fixed Name"
    assert si.invoice.invoice_number in line["document_text"]
