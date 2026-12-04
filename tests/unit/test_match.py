import datetime as dt
from decimal import Decimal

import numpy as np
import pytest

from gst_recon.core.models import Gstr2bInvoice, Invoice, MatchStage, MatchStatus
from gst_recon.match.classifier import PairClassifier, train_classifier
from gst_recon.match.engine import Reconciler
from gst_recon.match.features import FEATURE_NAMES, pair_features
from gst_recon.match.itc import itc_at_risk, summarise
from gst_recon.match.normalize import (
    fiscal_year_tokens,
    normalize_invoice_number,
    normalize_name,
)
from gst_recon.validate.gstin import make_gstin

SUP = make_gstin("29", "ZZQCD1234E")
SUP_OTHER_STATE = make_gstin("07", "ZZQCD1234E")  # same PAN, other registration
SUP2 = make_gstin("27", "ZZKLM5678P")
D = dt.date(2024, 7, 15)


def book(no="ABC/24-25/0042", gstin=SUP, date=D, taxable="1000.00", tax="90.00", **kw):
    t = Decimal(taxable)
    x = Decimal(tax)
    return Invoice(
        supplier_name="Acme Traders Pvt Ltd",
        supplier_gstin=gstin,
        invoice_number=no,
        invoice_date=date,
        taxable_value=t,
        cgst=x,
        sgst=x,
        total=t + 2 * x,
        **kw,
    )


def row(no="ABC/24-25/0042", gstin=SUP, date=D, taxable="1000.00", tax="90.00", **kw):
    t = Decimal(taxable)
    x = Decimal(tax)
    return Gstr2bInvoice(
        supplier_gstin=gstin,
        supplier_name="ACME TRADERS",
        invoice_number=no,
        invoice_date=date,
        invoice_value=t + 2 * x,
        taxable_value=t,
        cgst=x,
        sgst=x,
        **kw,
    )


# ----------------------------------------------------------------- normalisation


@pytest.mark.parametrize(
    "raw",
    [
        "ABC/24-25/0042",
        "abc-0042",
        "ABC 42",
        "ABC/2024-25/42",
        "2024-25/ABC/042",
        "ABC24250042",
        "abc2024250042",
    ],
)
def test_invoice_number_variants_normalise_equal(raw):
    assert normalize_invoice_number(raw, fy_hint=D) == "ABC42"


def test_invoice_number_edge_cases():
    assert normalize_invoice_number(None) == ""
    assert normalize_invoice_number("000042") == "42"
    assert normalize_invoice_number("0") == "0"
    assert normalize_invoice_number("INV2407042", fy_hint=D) == "INV2407042"  # not an FY
    assert normalize_invoice_number("X/23-25/7") == "X23257"  # not consecutive years
    assert normalize_invoice_number("ABC/24-25/42", strip_fiscal_year=False) == "ABC242542"


def test_fiscal_year_tokens():
    assert fiscal_year_tokens(dt.date(2024, 3, 31)) == ["20232024", "202324", "2324"]
    assert fiscal_year_tokens(dt.date(2024, 4, 1)) == ["20242025", "202425", "2425"]


def test_normalize_name():
    assert normalize_name("M/s. Acme & Sons Pvt. Ltd.") == "ACME SONS"
    assert normalize_name(None) == ""


# ----------------------------------------------------------------- engine


def recon(books, rows, settings, clf=None, stages=("exact", "fuzzy", "ml"), **kw):
    return Reconciler(settings, clf, stages).reconcile(books, rows, **kw)


def test_exact_match(settings):
    r = recon({"b": book()}, {"r": row(no="ABC-42")}, settings).by_book()["b"]
    assert (r.status, r.stage, r.gstr2b_key) == (MatchStatus.MATCHED, MatchStage.EXACT, "r")
    assert r.itc_at_risk == 0


def test_amount_and_date_differences(settings):
    res = recon(
        {"b1": book(), "b2": book(no="Z/9", date=D)},
        {"r1": row(tax="80.00"), "r2": row(no="Z/9", date=D + dt.timedelta(days=2))},
        settings,
    ).by_book()
    assert res["b1"].status is MatchStatus.MATCHED_WITH_DIFFERENCES
    assert "tax" in res["b1"].differing_fields
    assert res["b1"].itc_at_risk == Decimal("20.00")  # 180 in books, 160 in 2B
    assert res["b2"].status is MatchStatus.MATCHED_WITH_DIFFERENCES
    assert res["b2"].differing_fields == ["invoice_date"]
    assert res["b2"].itc_at_risk == 0


def test_missing_extra_duplicate(settings):
    out = recon(
        {"b1": book(), "b1dup": book(no="abc-42"), "b2": book(no="Q/1", gstin=SUP2)},
        {"r1": row(), "rx": row(no="NEW/7", gstin=SUP2)},
        settings,
    )
    res = out.by_book()
    assert res["b1"].status is MatchStatus.MATCHED
    assert res["b1dup"].status is MatchStatus.DUPLICATE and res["b1dup"].duplicate_of == "b1"
    assert res["b1dup"].itc_at_risk == Decimal("180.00")
    assert res["b2"].status is MatchStatus.MISSING_IN_2B
    assert res["b2"].itc_at_risk == Decimal("180.00")
    assert [r.gstr2b_key for r in out.unmatched_rows()] == ["rx"]


def test_wrong_gstin_same_pan(settings):
    res = recon({"b": book()}, {"r": row(gstin=SUP_OTHER_STATE)}, settings).by_book()["b"]
    assert res.status is MatchStatus.WRONG_GSTIN
    assert res.itc_at_risk == Decimal("180.00")


def test_same_pan_needs_agreement(settings):
    res = recon(
        {"b": book()},
        {"r": row(gstin=SUP_OTHER_STATE, taxable="5000.00")},
        settings,
        stages=("exact", "fuzzy"),
    ).by_book()["b"]
    assert res.status is MatchStatus.MISSING_IN_2B


def test_itc_not_available_flag(settings):
    res = recon({"b": book()}, {"r": row(itc_available=False)}, settings).by_book()["b"]
    assert res.status is MatchStatus.MATCHED_WITH_DIFFERENCES
    assert res.itc_at_risk == Decimal("180.00")


def test_fuzzy_similar_number(settings):
    res = recon(
        {"b": book(no="ABC/24-25/0O42")},
        {"r": row(no="ABC/24-25/0042")},
        settings,
        stages=("exact", "fuzzy"),
    ).by_book()["b"]
    assert res.stage is MatchStage.FUZZY and res.gstr2b_key == "r"
    assert res.differing_fields == ["invoice_number"]


def test_ocr_fold():
    from gst_recon.match.normalize import ocr_fold

    assert ocr_fold("ABC0O42") == ocr_fold("ABC42") == "A8C42"


def test_stage_ablation_and_unknown_stage(settings):
    res = recon({"b": book()}, {"r": row(tax="80.00")}, settings, stages=("exact",))
    assert res.by_book()["b"].status is MatchStatus.MISSING_IN_2B
    with pytest.raises(ValueError, match="unknown stages"):
        Reconciler(settings, None, ("exact", "magic"))


@pytest.mark.parametrize("assignment", ["hungarian", "greedy"])
def test_ml_stage_one_to_one(settings, assignment):
    s = settings.model_copy(
        update={"match": settings.match.model_copy(update={"assignment": assignment})}
    )
    # numbers too different for fuzzy; same GSTIN, so blocking keeps all 4 pairs
    books = {"b1": book(no="P1", taxable="1000.00"), "b2": book(no="Q2", taxable="2000.00")}
    rows = {"r1": row(no="XX9", taxable="1000.00"), "r2": row(no="YY8", taxable="2000.00")}

    class Clf:
        def predict_proba(self, x):
            # taxable_rel_diff is small for the right pairs
            i = FEATURE_NAMES.index("taxable_rel_diff")
            return np.where(x[:, i] < 0.01, 0.9, 0.2)

    res = recon(books, rows, s, Clf()).by_book()
    assert res["b1"].gstr2b_key == "r1" and res["b2"].gstr2b_key == "r2"
    assert res["b1"].stage is MatchStage.ML
    # numbers really differ: flagged for the accountant, but no ITC effect
    assert res["b1"].status is MatchStatus.MATCHED_WITH_DIFFERENCES
    assert res["b1"].differing_fields == ["invoice_number"]
    assert res["b1"].itc_at_risk == 0


def test_ml_below_threshold_stays_unmatched(settings):
    class Clf:
        def predict_proba(self, x):
            return np.full(len(x), 0.1)

    res = recon({"b": book(no="P1")}, {"r": row(no="XX9")}, settings, Clf())
    assert res.by_book()["b"].status is MatchStatus.MISSING_IN_2B


# ----------------------------------------------------------------- ITC summary


def test_itc_at_risk_rules():
    b = book()
    assert itc_at_risk(MatchStatus.MATCHED, b, row()) == 0
    assert itc_at_risk(MatchStatus.MISSING_IN_2B, b) == Decimal("180.00")
    assert itc_at_risk(MatchStatus.MATCHED_WITH_DIFFERENCES, b, row(tax="100.00")) == 0
    assert itc_at_risk(MatchStatus.IN_2B_NOT_IN_BOOKS, b, row()) == 0


def test_summary_and_drc01c(settings):
    books = {"b1": book(), "b2": book(no="Q/1", gstin=SUP2, taxable="1000000.00", tax="90000.00")}
    rows = {"r1": row(), "rx": row(no="NEW/7", gstin=SUP2)}
    out = recon(books, rows, settings)
    summ = summarise(out.results, books, rows, settings.itc)
    assert summ.count_by_status["missing_in_2b"] == 1
    assert summ.total_at_risk == Decimal("180000.00")
    assert summ.unclaimed_in_2b == Decimal("180.00")
    assert summ.books_itc == Decimal("180180.00")
    assert summ.excess_over_2b == Decimal("179820.00")
    assert summ.drc01c_indicated is False  # below the Rs 25 lakh threshold in config
    low = settings.itc.model_copy(update={"drc01c_threshold_rupees": 1000})
    assert summarise(out.results, books, rows, low).drc01c_indicated is True
    assert summ.as_dict()["total_at_risk"] == "180000.00"


# ----------------------------------------------------------------- features / classifier


def test_pair_features_shape_and_values():
    f = dict(zip(FEATURE_NAMES, pair_features(book(), row(no="ABC-42")), strict=True))
    assert f["gstin_equal"] == 1 and f["inv_norm_equal"] == 1 and f["inv_raw_equal"] == 0
    assert f["taxable_rel_diff"] == 0 and f["date_delta_days"] == 0
    g = dict(zip(FEATURE_NAMES, pair_features(book(gstin=None, date=None), row()), strict=True))
    assert g["gstin_edit_distance"] == 15 and g["date_missing"] == 1


def test_classifier_train_save_load(tmp_path):
    rng = np.random.default_rng(0)
    x = rng.random((200, len(FEATURE_NAMES)))
    y = (x[:, 0] > 0.5).astype(int)
    clf = train_classifier(x, y)
    assert clf.predict_proba(x[:5]).shape == (5,)
    assert clf.predict_proba(np.zeros((0, len(FEATURE_NAMES)))).size == 0
    path = tmp_path / "m.joblib"
    clf.save(path)
    again = PairClassifier.load(path)
    assert np.allclose(again.predict_proba(x), clf.predict_proba(x))
    with pytest.raises(ValueError, match="both"):
        train_classifier(x, np.zeros(200, dtype=int))
    with pytest.raises(ValueError, match="unknown"):
        train_classifier(x, y, kind="svm")


def test_classifier_load_rejects_other_features(tmp_path):
    import joblib

    path = tmp_path / "old.joblib"
    joblib.dump(
        {
            "version": 1,
            "feature_names": ("a",),
            "kind": "logistic",
            "model": None,
            "n_train": 0,
            "n_positive": 0,
        },
        path,
    )
    with pytest.raises(ValueError, match="retrain"):
        PairClassifier.load(path)


def test_human_decisions_override(settings):
    books = {"b": book()}
    rows = {"r1": row(), "r2": row(no="ZZZ/1")}
    # rejecting the exact pair leaves the book unmatched by the system
    res = recon(books, rows, settings, rejected=[("b", "r1")]).by_book()["b"]
    assert res.status is MatchStatus.MISSING_IN_2B
    # confirming a pair the system would never make
    res = recon(books, rows, settings, confirmed=[("b", "r2")]).by_book()["b"]
    assert (res.stage, res.gstr2b_key) == (MatchStage.HUMAN, "r2")
    assert res.differing_fields == ["invoice_number"]
    # stale decisions about unknown keys are ignored
    res = recon(books, rows, settings, confirmed=[("gone", "r1")]).by_book()["b"]
    assert res.stage is MatchStage.EXACT


def test_confirmed_duplicate_is_not_flagged(settings):
    books = {"1": book(), "2": book(no="abc-42")}
    rows = {"r1": row(), "r2": row(taxable="2000.00")}
    res = recon(books, rows, settings, confirmed=[("2", "r2")]).by_book()
    assert res["2"].stage is MatchStage.HUMAN
    assert res["1"].status is MatchStatus.MATCHED


def test_duplicates_keep_the_earliest_numeric_id(settings):
    books = {"10": book(), "9": book()}
    res = recon(books, {"r": row()}, settings).by_book()
    assert res["10"].status is MatchStatus.DUPLICATE and res["10"].duplicate_of == "9"


def test_natural_key():
    from gst_recon.match.engine import natural_key

    assert sorted(["10", "9", "D2", "D10"], key=natural_key) == ["9", "10", "D10", "D2"]
