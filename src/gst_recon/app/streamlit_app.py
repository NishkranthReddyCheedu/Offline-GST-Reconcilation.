"""Streamlit review UI. Run with `make app` (or `gst-recon app`).

Everything runs on this machine: the page is served on localhost, usage
statistics are off (.streamlit/config.toml) and outbound connections are
blocked by the network guard for the whole process.

The tool flags issues for an accountant to decide on. It does not give tax
advice or file returns.
"""

from __future__ import annotations

import datetime as dt
import os
from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from gst_recon.core.config import Settings, load_settings
from gst_recon.core.models import INVOICE_FIELDS, MatchStage, MatchStatus, format_inr
from gst_recon.core.offline import disable_telemetry, network_guard
from gst_recon.db import Repository, connect, init_db
from gst_recon.review.corrections import apply_field_corrections, record_match_decision
from gst_recon.service import (
    export_all,
    import_gstr2b,
    load_classifier,
    process_file,
    reconcile_db,
)

DISCLAIMER = (
    "This tool flags possible issues for an accountant to decide on. "
    "It does not give tax advice or file returns."
)
STATUS_LABEL = {
    MatchStatus.MATCHED.value: "Matched",
    MatchStatus.MATCHED_WITH_DIFFERENCES.value: "Matched with differences",
    MatchStatus.MISSING_IN_2B.value: "Missing in GSTR-2B",
    MatchStatus.IN_2B_NOT_IN_BOOKS.value: "In GSTR-2B, not in books",
    MatchStatus.WRONG_GSTIN.value: "Wrong GSTIN",
    MatchStatus.DUPLICATE.value: "Duplicate in books",
}
MONEY_FIELDS = {"taxable_value", "cgst", "sgst", "igst", "cess", "total"}


# --------------------------------------------------------------------------- resources


@st.cache_resource
def _offline(block: bool) -> bool:
    """Install the network guard once for the whole server process."""
    disable_telemetry()
    if block:
        guard = network_guard(allow_loopback=True)
        guard.__enter__()  # kept for the process lifetime on purpose
    return block


@st.cache_resource
def get_settings() -> Settings:
    return load_settings(os.environ.get("GST_RECON_CONFIG"))


@st.cache_resource
def get_engine(_settings: Settings) -> Any:
    from gst_recon.ocr import get_engine as factory

    return factory(_settings.ocr)


@st.cache_resource
def get_model(_settings: Settings) -> Any:
    """Load the local LLM once (about 1.5 GB RAM). None if not downloaded."""
    if not _settings.model_path.is_file():
        return None
    from gst_recon.extract.llm import get_llm

    return get_llm(_settings)


@st.cache_resource
def get_classifier(_settings: Settings, mtime: float) -> Any:
    return load_classifier(_settings)


def classifier(settings: Settings) -> Any:
    path = settings.resolve(settings.match.ml.model_path)
    return get_classifier(settings, path.stat().st_mtime if path.is_file() else 0.0)


def repository(settings: Settings) -> Repository:
    conn = connect(settings.resolve(settings.paths.db_path))
    init_db(conn)
    return Repository(conn)


def rupees(value: Any) -> str:
    return "₹" + format_inr(Decimal(str(value or 0)))


# --------------------------------------------------------------------------- pages


def page_process(settings: Settings, repo: Repository) -> None:
    st.header("1. Add invoices and GSTR-2B")
    files = st.file_uploader(
        "Purchase invoices (PDF, JPG, PNG)",
        type=["pdf", "jpg", "jpeg", "png"],
        accept_multiple_files=True,
    )
    use_llm = st.checkbox(
        "Use the local language model",
        value=settings.model_path.is_file(),
        disabled=not settings.model_path.is_file(),
        help="Off: regex and table rules only (faster). The model runs on this machine.",
    )
    if files and st.button(f"Process {len(files)} file(s)", type="primary"):
        upload_dir = settings.resolve(settings.paths.data_dir) / "uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        engine = get_engine(settings)
        llm = get_model(settings) if use_llm else None
        run_id = repo.start_run("ingest", {"files": len(files), "llm": use_llm})
        bar = st.progress(0.0, text="Starting")
        results = []
        for n, f in enumerate(files, start=1):
            bar.progress((n - 1) / len(files), text=f"{f.name} ({n}/{len(files)})")
            target = upload_dir / Path(f.name).name
            target.write_bytes(f.getvalue())
            out = process_file(target, settings, repo, engine, llm, run_id)
            results.append(
                {
                    "file": out.file_name,
                    "result": "error"
                    if out.error
                    else "already processed"
                    if out.skipped
                    else "needs review"
                    if out.needs_review
                    else "ok",
                    "seconds": round(out.seconds, 1),
                    "detail": out.error or "",
                }
            )
        repo.finish_run(run_id)
        bar.progress(1.0, text="Done")
        st.dataframe(pd.DataFrame(results), hide_index=True, use_container_width=True)

    st.subheader("GSTR-2B")
    st.caption("The JSON file downloaded from the GST portal (B2B section is reconciled).")
    g = st.file_uploader("GSTR-2B JSON", type=["json"], key="gstr2b")
    if g is not None and st.button("Import GSTR-2B"):
        target = settings.resolve(settings.paths.data_dir) / "uploads" / Path(g.name).name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(g.getvalue())
        try:
            imp = import_gstr2b(target, repo)
        except ValueError as exc:
            st.error(f"Could not read this file: {exc}")
        else:
            if imp.already_imported:
                st.info(f"Already imported ({imp.n_invoices} invoices).")
            else:
                st.success(f"Imported {imp.n_invoices} B2B invoices.")
            for section, n in imp.skipped_sections.items():
                st.warning(f"Section {section} ({n} suppliers) is not reconciled by this tool.")
    returns = repo.list_gstr2b_returns()
    if returns:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "period": r["return_period"],
                        "buyer GSTIN": r["buyer_gstin"],
                        "file": r["file_name"],
                        "invoices": r["n_invoices"],
                    }
                    for r in returns
                ]
            ),
            hide_index=True,
        )


def _field_label(name: str, ev: Any) -> str:
    if ev is None:
        return name
    mark = "🟢" if ev.confidence >= 0.8 else "🟡" if ev.confidence >= 0.5 else "🔴"
    return f"{mark} {name} ({ev.confidence:.2f}, {ev.source.value})"


def page_review(settings: Settings, repo: Repository) -> None:
    st.header("2. Review extracted invoices")
    rows = repo.invoice_rows()
    if not rows:
        st.info("No invoices yet. Add some on the first page.")
        return
    only_flagged = st.toggle("Only invoices that need review", value=True)
    table = [
        {
            "id": r["id"],
            "status": r["status"],
            "file": r["file_name"],
            "supplier GSTIN": r["supplier_gstin"],
            "invoice no": r["invoice_number"],
            "date": r["invoice_date"],
            "total": rupees(r["total_paise"] / 100) if r["total_paise"] is not None else "",
            "errors": r["n_errors"],
            "lowest confidence": None
            if r["min_confidence"] is None
            else round(r["min_confidence"], 2),
        }
        for r in rows
        if not only_flagged or r["status"] == "needs_review"
    ]
    st.caption(
        f"{sum(r['status'] == 'needs_review' for r in rows)} of {len(rows)} invoices need review"
    )
    if not table:
        st.success("Nothing left to review.")
        return
    st.dataframe(pd.DataFrame(table), hide_index=True, use_container_width=True)
    invoice_id = st.selectbox(
        "Open invoice", [t["id"] for t in table], format_func=lambda i: f"#{i}"
    )
    if invoice_id is None:
        return
    inv = repo.get_invoice(invoice_id)
    info = repo.invoice_row(invoice_id)
    evidence = repo.get_evidence(invoice_id)
    issues = repo.get_issues(invoice_id)

    left, right = st.columns([3, 2])
    with left:
        doc_id = info["document_id"]
        pages = repo.get_pages(doc_id) if doc_id is not None else []
        for p in pages:
            if p["image_path"] and Path(p["image_path"]).is_file():
                st.image(
                    p["image_path"],
                    caption=f"page {p['page_no']} ({p['source']}, "
                    f"OCR confidence {p['mean_confidence']:.0f})",
                )
        if not pages:
            st.info("No page images for this invoice.")
    with right:
        for i in issues:
            (st.error if i.severity.value == "error" else st.warning)(i.message)
        with st.form(f"fields-{invoice_id}"):
            values: dict[str, str] = {}
            for name in INVOICE_FIELDS:
                current = getattr(inv, name)
                values[name] = st.text_input(
                    _field_label(name, evidence.get(name)),
                    value="" if current is None else str(current),
                    key=f"{invoice_id}-{name}",
                )
            saved = st.form_submit_button("Save and mark reviewed", type="primary")
        if saved:
            changes: dict[str, Any] = {}
            for name, text in values.items():
                text = text.strip()
                new: Any = text or None
                if new is not None and name == "invoice_date":
                    try:
                        new = dt.date.fromisoformat(text)
                    except ValueError:
                        st.error("Date must be YYYY-MM-DD")
                        return
                changes[name] = new
            try:
                apply_field_corrections(settings, repo, invoice_id, changes)
            except ValueError as exc:
                st.error(f"Not saved: {exc}")
            else:
                st.success("Saved. Corrections are kept as training data.")
                st.rerun()
        if inv.line_items:
            st.caption("Line items")
            st.dataframe(
                pd.DataFrame([li.model_dump(mode="json") for li in inv.line_items]),
                hide_index=True,
            )


def page_reconcile(settings: Settings, repo: Repository) -> None:
    st.header("3. Reconcile with GSTR-2B")
    st.caption(DISCLAIMER)
    if repo.count("gstr2b_invoices") == 0 or repo.count("invoices") == 0:
        st.info("Add invoices and import a GSTR-2B file first.")
        return
    clf = classifier(settings)
    if clf is None:
        st.warning(
            "No pair classifier yet: matching uses exact and fuzzy rules only. "
            "Train one with `gst-recon train-matcher`."
        )
    if st.button("Run reconciliation", type="primary"):
        reconcile_db(settings, repo, clf)
    run_id = repo.latest_run_id("match")
    if run_id is None:
        return
    matches = repo.get_matches(run_id)
    risk: dict[str, Decimal] = {}
    for m in matches:
        risk[m.status.value] = risk.get(m.status.value, Decimal(0)) + m.itc_at_risk
    total = sum(risk.values(), Decimal(0))
    cols = st.columns(3)
    cols[0].metric("ITC at risk", rupees(total))
    cols[1].metric("Book invoices", sum(1 for m in matches if m.book_key))
    cols[2].metric(
        "Unmatched GSTR-2B rows",
        sum(1 for m in matches if m.status is MatchStatus.IN_2B_NOT_IN_BOOKS),
    )
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "status": STATUS_LABEL[s.value],
                    "count": sum(1 for m in matches if m.status is s),
                    "ITC at risk": rupees(risk.get(s.value, 0)),
                }
                for s in MatchStatus
            ]
        ),
        hide_index=True,
    )

    high = settings.review.match_uncertain_band[1]
    uncertain = [
        m for m in matches if m.stage is MatchStage.ML and m.score is not None and m.score <= high
    ]
    st.subheader(f"Matches to confirm ({len(uncertain)})")
    st.caption(f"Model-proposed pairs with score at or below {high}.")
    for m in uncertain:
        if m.book_key is None or m.gstr2b_key is None:  # pragma: no cover - ML pairs have both
            continue
        b = repo.get_invoice(int(m.book_key))
        g = repo.get_gstr2b_invoice(int(m.gstr2b_key))
        with st.expander(
            f"#{m.book_key} {b.invoice_number} <-> {g.invoice_number} (score {m.score:.2f})"
        ):
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "": "books",
                            "GSTIN": b.supplier_gstin,
                            "number": b.invoice_number,
                            "date": str(b.invoice_date),
                            "taxable": str(b.taxable_value),
                            "total": str(b.total),
                        },
                        {
                            "": "GSTR-2B",
                            "GSTIN": g.supplier_gstin,
                            "number": g.invoice_number,
                            "date": str(g.invoice_date),
                            "taxable": str(g.taxable_value),
                            "total": str(g.invoice_value),
                        },
                    ]
                ),
                hide_index=True,
            )
            c1, c2 = st.columns(2)
            for col, same, label in ((c1, True, "Same invoice"), (c2, False, "Not the same")):
                if col.button(label, key=f"{run_id}-{m.book_key}-{m.gstr2b_key}-{same}"):
                    record_match_decision(
                        settings,
                        repo,
                        int(m.book_key),
                        int(m.gstr2b_key),
                        same_invoice=same,
                        predicted_same=True,
                    )
                    reconcile_db(settings, repo, clf)
                    st.rerun()

    missing = [m for m in matches if m.status is MatchStatus.MISSING_IN_2B and m.book_key]
    extra = [m for m in matches if m.status is MatchStatus.IN_2B_NOT_IN_BOOKS and m.gstr2b_key]
    if missing and extra:
        st.subheader("Link an invoice to a GSTR-2B row")
        st.caption("For a pair the tool could not match, for example a renumbered invoice.")
        books = {m.book_key: repo.get_invoice(int(m.book_key)) for m in missing if m.book_key}
        rows2b = {
            m.gstr2b_key: repo.get_gstr2b_invoice(int(m.gstr2b_key)) for m in extra if m.gstr2b_key
        }
        c1, c2 = st.columns(2)
        bk = c1.selectbox(
            "Invoice in books (missing in GSTR-2B)",
            list(books),
            format_func=lambda k: (
                f"#{k} {books[k].supplier_gstin} {books[k].invoice_number} {rupees(books[k].total)}"
            ),
        )
        rk = c2.selectbox(
            "GSTR-2B row (not in books)",
            list(rows2b),
            format_func=lambda k: (
                f"{rows2b[k].supplier_gstin} {rows2b[k].invoice_number} "
                f"{rupees(rows2b[k].invoice_value)}"
            ),
        )
        if st.button("These are the same invoice") and bk and rk:
            record_match_decision(
                settings, repo, int(bk), int(rk), same_invoice=True, predicted_same=False
            )
            reconcile_db(settings, repo, clf)
            st.rerun()

    st.subheader("All results")
    status_filter = st.multiselect(
        "Status",
        [s.value for s in MatchStatus],
        default=[s.value for s in MatchStatus if s is not MatchStatus.MATCHED],
        format_func=lambda v: STATUS_LABEL[v],
    )
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "status": STATUS_LABEL[m.status.value],
                    "invoice id": m.book_key,
                    "2B row": m.gstr2b_key,
                    "stage": None if m.stage is None else m.stage.value,
                    "score": m.score,
                    "differences": ", ".join(m.differing_fields),
                    "ITC at risk": rupees(m.itc_at_risk),
                }
                for m in matches
                if m.status.value in status_filter
            ]
        ),
        hide_index=True,
        use_container_width=True,
    )


def page_export(settings: Settings, repo: Repository) -> None:
    st.header("4. Export")
    st.caption(DISCLAIMER)
    if repo.latest_run_id("match") is None:
        st.info("Run a reconciliation first.")
        return
    if st.button("Create exports", type="primary"):
        res = export_all(settings, repo)
        st.session_state["export"] = res
    res = st.session_state.get("export")
    if res is None:
        return
    st.success(f"Written to {res.register.parent}")
    st.download_button(
        "Exception register (Excel)",
        res.register.read_bytes(),
        file_name=res.register.name,
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
    st.download_button(
        f"Tally XML ({res.tally_vouchers} purchase vouchers)",
        res.tally.read_bytes(),
        file_name=res.tally.name,
        mime="application/xml",
    )
    st.warning(
        "The Tally XML format is unconfirmed: verify by importing into TallyPrime "
        "(a test company first). Ledgers named in the config must exist. "
        f"Not exported: {res.tally_skipped}."
    )
    st.subheader(f"Vendor email drafts ({len(res.emails)})")
    st.caption("Drafts only. Nothing is sent from this tool.")
    for p in res.emails:
        with st.expander(p.stem):
            st.code(p.read_text(encoding="utf-8"), language=None)


PAGES = {
    "Add files": page_process,
    "Review": page_review,
    "Reconcile": page_reconcile,
    "Export": page_export,
}


def main() -> None:
    st.set_page_config(page_title="GST Reconciliation Copilot", layout="wide")
    settings = get_settings()
    _offline(settings.privacy.block_network)
    repo = repository(settings)
    st.sidebar.title("GST Reconciliation")
    st.sidebar.caption("Offline. Your invoices never leave this computer.")
    choice = st.sidebar.radio("Step", list(PAGES))
    st.sidebar.divider()
    st.sidebar.caption(DISCLAIMER)
    try:
        PAGES[choice](settings, repo)
    finally:
        repo.conn.close()


main()
