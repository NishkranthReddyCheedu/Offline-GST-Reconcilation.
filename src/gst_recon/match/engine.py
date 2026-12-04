"""Reconcile the purchase register (books) against GSTR-2B.

Stages, each working only on what earlier stages left unmatched:

A. exact   supplier GSTIN + normalised invoice number + date + amounts (within Rs 1)
B. fuzzy   same GSTIN and same normalised number (a supplier's invoice number is
           unique within a fiscal year, so amounts/dates may differ and are flagged);
           or same GSTIN, similar number, date and amounts within tolerance;
           or same PAN (other registration of the supplier), same number, close
           date and amounts -> wrong GSTIN
C. ml      pair classifier over blocked candidates, one-to-one assignment
           (Hungarian or greedy)

Duplicates in the books (same GSTIN + normalised number) are flagged first.
Then every book invoice and every GSTR-2B row gets a status and ITC at risk.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from decimal import Decimal

import numpy as np
from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein
from scipy.optimize import linear_sum_assignment

from gst_recon.core.config import MatchConfig, Settings
from gst_recon.core.logging import get_logger
from gst_recon.core.models import Gstr2bInvoice, Invoice, MatchResult, MatchStage, MatchStatus
from gst_recon.match.classifier import PairClassifier
from gst_recon.match.features import pair_features
from gst_recon.match.itc import itc_at_risk
from gst_recon.match.normalize import normalize_invoice_number, ocr_fold

log = get_logger("match")
STAGES = ("exact", "fuzzy", "ml")
ONE_RUPEE = Decimal("1.00")


@dataclass
class Pairing:
    book_key: str
    row_key: str
    stage: MatchStage
    score: float


@dataclass
class ReconResult:
    results: list[MatchResult]
    pairings: list[Pairing] = field(default_factory=list)

    def by_book(self) -> dict[str, MatchResult]:
        return {r.book_key: r for r in self.results if r.book_key is not None}

    def unmatched_rows(self) -> list[MatchResult]:
        return [r for r in self.results if r.status is MatchStatus.IN_2B_NOT_IN_BOOKS]


def _within(a: Decimal | None, b: Decimal | None, rupees: float, percent: float) -> bool:
    if a is None or b is None:
        return False
    diff = abs(a - b)
    return diff <= Decimal(str(rupees)) or diff <= abs(b) * Decimal(str(percent)) / 100


def natural_key(key: str) -> tuple[int, int, str]:
    """Order numeric ids numerically ('9' before '10'), others alphabetically."""
    return (0, int(key), "") if key.isdigit() else (1, 0, key)


def _norm(inv_no: str | None, date: object, cfg: MatchConfig) -> str:
    return normalize_invoice_number(inv_no, cfg.strip_fiscal_year_prefix, date)  # type: ignore[arg-type]


class Reconciler:
    def __init__(
        self,
        settings: Settings,
        classifier: PairClassifier | None = None,
        stages: Iterable[str] = STAGES,
    ) -> None:
        self.cfg = settings.match
        self.settings = settings
        self.classifier = classifier
        self._rejected: set[tuple[str, str]] = set()
        self.stages = tuple(stages)
        unknown = set(self.stages) - set(STAGES)
        if unknown:
            raise ValueError(f"unknown stages {unknown}")

    # ------------------------------------------------------------------ public

    def reconcile(
        self,
        books: dict[str, Invoice],
        rows: dict[str, Gstr2bInvoice],
        confirmed: Iterable[tuple[str, str]] = (),
        rejected: Iterable[tuple[str, str]] = (),
    ) -> ReconResult:
        """`confirmed` / `rejected`: (book, row) pairs a person decided in review.
        Confirmed pairs are fixed first; rejected pairs are never proposed."""
        cfg = self.cfg
        self._rejected = set(rejected)
        bnorm = {k: _norm(b.invoice_number, b.invoice_date, cfg) for k, b in books.items()}
        rnorm = {k: _norm(r.invoice_number, r.invoice_date, cfg) for k, r in rows.items()}

        pairings: list[Pairing] = []
        human: list[Pairing] = []
        used_b: set[str] = set()
        used_r: set[str] = set()
        for bk, rk in sorted(set(confirmed)):
            if bk in books and rk in rows and bk not in used_b and rk not in used_r:
                human.append(Pairing(bk, rk, MatchStage.HUMAN, 1.0))
                used_b.add(bk)
                used_r.add(rk)
        duplicates = {k: v for k, v in self._duplicates(books, bnorm).items() if k not in used_b}
        open_books = [k for k in sorted(books, key=natural_key) if k not in duplicates]
        open_rows = set(rows)

        def take(pairs: list[Pairing]) -> None:
            for p in pairs:
                pairings.append(p)
                open_books.remove(p.book_key)
                open_rows.discard(p.row_key)

        take(human)

        if "exact" in self.stages:
            take(self._exact(books, rows, bnorm, rnorm, open_books, open_rows))
        if "fuzzy" in self.stages:
            take(self._fuzzy(books, rows, bnorm, rnorm, open_books, open_rows))
        if "ml" in self.stages and self.classifier is not None and self.cfg.ml.enabled:
            take(self._ml(books, rows, open_books, open_rows))

        results = [self._classify(p, books[p.book_key], rows[p.row_key]) for p in pairings]
        for k in open_books:
            b = books[k]
            results.append(
                MatchResult(
                    status=MatchStatus.MISSING_IN_2B,
                    book_key=k,
                    itc_at_risk=itc_at_risk(MatchStatus.MISSING_IN_2B, b),
                )
            )
        for k, orig in duplicates.items():
            results.append(
                MatchResult(
                    status=MatchStatus.DUPLICATE,
                    book_key=k,
                    duplicate_of=orig,
                    itc_at_risk=itc_at_risk(MatchStatus.DUPLICATE, books[k]),
                    note=f"same supplier GSTIN and invoice number as {orig}",
                )
            )
        for k in sorted(open_rows, key=natural_key):
            results.append(MatchResult(status=MatchStatus.IN_2B_NOT_IN_BOOKS, gstr2b_key=k))
        return ReconResult(results, pairings)

    # ------------------------------------------------------------------ duplicates

    def _duplicates(self, books: dict[str, Invoice], bnorm: dict[str, str]) -> dict[str, str]:
        groups: dict[tuple[str, str], list[str]] = defaultdict(list)
        for k in sorted(books, key=natural_key):
            g = books[k].supplier_gstin
            if g and bnorm[k]:
                groups[(g, bnorm[k])].append(k)
        dups = {}
        for keys in groups.values():
            for k in keys[1:]:
                dups[k] = keys[0]
        return dups

    # ------------------------------------------------------------------ stage A

    def _exact(
        self,
        books: dict[str, Invoice],
        rows: dict[str, Gstr2bInvoice],
        bnorm: dict[str, str],
        rnorm: dict[str, str],
        open_books: list[str],
        open_rows: set[str],
    ) -> list[Pairing]:
        index: dict[tuple[str, str, object], list[str]] = defaultdict(list)
        for k in sorted(open_rows, key=natural_key):
            r = rows[k]
            index[(r.supplier_gstin, rnorm[k], r.invoice_date)].append(k)
        out, used = [], set()
        for bk in open_books:
            b = books[bk]
            for rk in index.get((b.supplier_gstin or "", bnorm[bk], b.invoice_date), []):
                r = rows[rk]
                if (
                    rk in used
                    or (bk, rk) in self._rejected
                    or b.taxable_value is None
                    or b.total is None
                ):
                    continue
                if (
                    abs(b.taxable_value - r.taxable_value) <= ONE_RUPEE
                    and abs(b.total - r.invoice_value) <= ONE_RUPEE
                ):
                    out.append(Pairing(bk, rk, MatchStage.EXACT, 1.0))
                    used.add(rk)
                    break
        return out

    # ------------------------------------------------------------------ stage B

    def _fuzzy(
        self,
        books: dict[str, Invoice],
        rows: dict[str, Gstr2bInvoice],
        bnorm: dict[str, str],
        rnorm: dict[str, str],
        open_books: list[str],
        open_rows: set[str],
    ) -> list[Pairing]:
        by_gstin: dict[str, list[str]] = defaultdict(list)
        by_pan: dict[str, list[str]] = defaultdict(list)
        for k in open_rows:
            g = rows[k].supplier_gstin
            by_gstin[g].append(k)
            by_pan[g[2:12]].append(k)
        candidates: list[tuple[float, str, str]] = []
        for bk in open_books:
            b = books[bk]
            g = b.supplier_gstin or ""
            for rk in by_gstin.get(g, []):
                r = rows[rk]
                score = self._fuzzy_score(b, r, bnorm[bk], rnorm[rk], same_gstin=True)
                if score is not None and (bk, rk) not in self._rejected:
                    candidates.append((score, bk, rk))
            if len(g) == 15:
                for rk in by_pan.get(g[2:12], []):
                    r = rows[rk]
                    if r.supplier_gstin == g:
                        continue
                    score = self._fuzzy_score(b, r, bnorm[bk], rnorm[rk], same_gstin=False)
                    if score is not None and (bk, rk) not in self._rejected:
                        candidates.append((score, bk, rk))
        return _greedy(candidates, MatchStage.FUZZY)

    def _fuzzy_score(
        self, b: Invoice, r: Gstr2bInvoice, nb: str, nr: str, same_gstin: bool
    ) -> float | None:
        cfg = self.cfg
        if not nb or not nr:
            return None
        date_ok = (
            b.invoice_date is not None
            and abs((b.invoice_date - r.invoice_date).days) <= cfg.date_tolerance_days
        )
        amounts_ok = _within(
            b.total, r.invoice_value, cfg.amount_tolerance_rupees, cfg.amount_tolerance_percent
        ) or _within(
            b.taxable_value,
            r.taxable_value,
            cfg.amount_tolerance_rupees,
            cfg.amount_tolerance_percent,
        )
        ratio = fuzz.ratio(ocr_fold(nb), ocr_fold(nr))
        if same_gstin:
            if nb == nr:
                return 0.99
            if ocr_fold(nb) == ocr_fold(nr) and (date_ok or amounts_ok):
                return 0.97
            if ratio >= 85 and date_ok and amounts_ok:
                return ratio / 100 * 0.95
            return None
        # Same PAN, different GSTIN: only with strong agreement elsewhere.
        if nb == nr and date_ok and amounts_ok:
            return 0.9
        return None

    # ------------------------------------------------------------------ stage C

    def _blocked(self, b: Invoice, r: Gstr2bInvoice) -> bool:
        blk = self.cfg.blocking
        g = b.supplier_gstin or ""
        if g and (
            g[2:12] == r.supplier_gstin[2:12]
            or Levenshtein.distance(g, r.supplier_gstin) <= blk.max_gstin_edit_distance
        ):
            return True
        if b.total is not None and r.invoice_value > 0 and b.invoice_date is not None:
            ratio = abs(b.total - r.invoice_value) / r.invoice_value
            return (
                ratio <= Decimal(str(blk.max_amount_ratio_diff))
                and abs((b.invoice_date - r.invoice_date).days) <= 31
            )
        return False

    def _ml(
        self,
        books: dict[str, Invoice],
        rows: dict[str, Gstr2bInvoice],
        open_books: list[str],
        open_rows: set[str],
    ) -> list[Pairing]:
        if self.classifier is None:
            return []
        bl, rl = list(open_books), sorted(open_rows, key=natural_key)
        pairs = [
            (i, j)
            for i, bk in enumerate(bl)
            for j, rk in enumerate(rl)
            if (bk, rk) not in self._rejected and self._blocked(books[bk], rows[rk])
        ]
        if not pairs:
            return []
        x = np.array(
            [
                pair_features(books[bl[i]], rows[rl[j]], self.cfg.strip_fiscal_year_prefix)
                for i, j in pairs
            ]
        )
        proba = self.classifier.predict_proba(x)
        threshold = self.cfg.ml.threshold
        if self.cfg.assignment == "greedy":
            cands = [
                (float(p), bl[i], rl[j])
                for (i, j), p in zip(pairs, proba, strict=True)
                if p >= threshold
            ]
            return _greedy(cands, MatchStage.ML)
        cost = np.full((len(bl), len(rl)), 1e6)
        for (i, j), p in zip(pairs, proba, strict=True):
            if p >= threshold:
                cost[i, j] = 1.0 - float(p)
        rows_idx, cols_idx = linear_sum_assignment(cost)
        return [
            Pairing(bl[i], rl[j], MatchStage.ML, round(1.0 - float(cost[i, j]), 4))
            for i, j in zip(rows_idx, cols_idx, strict=True)
            if cost[i, j] < 1e6
        ]

    # ------------------------------------------------------------------ classification

    def _classify(self, p: Pairing, b: Invoice, r: Gstr2bInvoice) -> MatchResult:
        diffs: dict[str, tuple[str | None, str | None]] = {}
        cfg = self.cfg
        if _norm(b.invoice_number, b.invoice_date, cfg) != _norm(
            r.invoice_number, r.invoice_date, cfg
        ):
            diffs["invoice_number"] = (b.invoice_number, r.invoice_number)
        if (b.supplier_gstin or "") != r.supplier_gstin:
            diffs["supplier_gstin"] = (b.supplier_gstin, r.supplier_gstin)
        if b.invoice_date != r.invoice_date:
            diffs["invoice_date"] = (str(b.invoice_date), str(r.invoice_date))
        if b.taxable_value is None or abs(b.taxable_value - r.taxable_value) > ONE_RUPEE:
            diffs["taxable_value"] = (str(b.taxable_value), str(r.taxable_value))
        if abs(b.total_tax - r.total_tax) > ONE_RUPEE:
            diffs["tax"] = (str(b.total_tax), str(r.total_tax))
        if b.total is None or abs(b.total - r.invoice_value) > ONE_RUPEE:
            diffs["invoice_value"] = (str(b.total), str(r.invoice_value))
        if not r.itc_available:
            diffs["itc_available"] = ("Y", "N")
        # Differences that leave ITC unaffected still go to the accountant:
        # a corrected invoice number in the books is a records issue to fix.
        if "supplier_gstin" in diffs:
            status = MatchStatus.WRONG_GSTIN
        elif diffs:
            status = MatchStatus.MATCHED_WITH_DIFFERENCES
        else:
            status = MatchStatus.MATCHED
        return MatchResult(
            status=status,
            book_key=p.book_key,
            gstr2b_key=p.row_key,
            stage=p.stage,
            score=p.score,
            differing_fields=list(diffs),
            differences=diffs,
            itc_at_risk=itc_at_risk(status, b, r),
        )


def _greedy(cands: list[tuple[float, str, str]], stage: MatchStage) -> list[Pairing]:
    out, used_b, used_r = [], set(), set()
    for score, bk, rk in sorted(cands, key=lambda c: (-c[0], natural_key(c[1]), natural_key(c[2]))):
        if bk in used_b or rk in used_r:
            continue
        used_b.add(bk)
        used_r.add(rk)
        out.append(Pairing(bk, rk, stage, round(score, 4)))
    return out
