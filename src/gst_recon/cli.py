"""Command-line interface. Every pipeline stage gets a subcommand here.

The global callback loads settings, sets up logging and, unless disabled in
config, installs the network guard for the whole command so that no stage can
reach the network.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
from pathlib import Path
from typing import Annotated

import typer
import yaml

from gst_recon import __version__
from gst_recon.core.config import Settings, load_settings
from gst_recon.core.logging import setup_logging
from gst_recon.core.offline import network_guard
from gst_recon.db import Repository, connect, init_db

app = typer.Typer(
    name="gst-recon",
    help="Offline GST invoice reconciliation copilot. Runs fully on this machine.",
    no_args_is_help=True,
    add_completion=False,
)
db_app = typer.Typer(help="Database commands.", no_args_is_help=True)
app.add_typer(db_app, name="db")


def _settings(ctx: typer.Context) -> Settings:
    settings: Settings = ctx.obj["settings"]
    return settings


@app.callback()
def main(
    ctx: typer.Context,
    config: Annotated[
        Path | None,
        typer.Option("--config", "-c", help="YAML file merged over configs/default.yaml."),
    ] = None,
) -> None:
    settings = load_settings(config)
    setup_logging(settings.logging.level, settings.resolve(settings.paths.log_file))
    if settings.privacy.block_network:
        ctx.with_resource(network_guard(allow_loopback=False))
    ctx.obj = {"settings": settings, "config_path": config}


@app.command()
def version() -> None:
    """Print the version."""
    typer.echo(f"gst-recon {__version__}")


@app.command("config")
def show_config(ctx: typer.Context) -> None:
    """Print the effective configuration as YAML."""
    data = _settings(ctx).model_dump(mode="json", by_alias=True)
    typer.echo(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))


@db_app.command("init")
def db_init(ctx: typer.Context) -> None:
    """Create the SQLite database and tables (idempotent)."""
    settings = _settings(ctx)
    db_path = settings.resolve(settings.paths.db_path)
    conn = connect(db_path)
    try:
        version_ = init_db(conn)
    finally:
        conn.close()
    typer.echo(f"Database ready at {db_path} (schema v{version_})")


@app.command()
def synth(
    ctx: typer.Context,
    n: Annotated[int | None, typer.Option(help="Number of book documents.")] = None,
    seed: Annotated[int | None, typer.Option(help="Random seed.")] = None,
    out: Annotated[Path | None, typer.Option(help="Output directory.")] = None,
) -> None:
    """Generate the synthetic invoices + GSTR-2B dataset with planted mismatches."""
    from gst_recon.synthetic.generate import generate_dataset

    settings = _settings(ctx)
    overrides: dict[str, int] = {}
    if n is not None:
        overrides["n_invoices"] = n
    if seed is not None:
        overrides["seed"] = seed
    if overrides:
        settings = settings.model_copy(
            update={"synthetic": settings.synthetic.model_copy(update=overrides)}
        )
    manifest = generate_dataset(settings, out_dir=out)
    typer.echo(
        json.dumps(
            {
                k: manifest[k]
                for k in ("n_documents", "n_gstr2b_rows", "captures", "layouts", "planted")
            },
            indent=2,
        )
    )


@app.command()
def ocr(
    ctx: typer.Context,
    file: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="PDF or image.")],
) -> None:
    """Run ingest + OCR on one file and print the reading-order text."""
    from gst_recon.ingest.loader import ingest_file
    from gst_recon.ocr import get_engine
    from gst_recon.ocr.layout import document_text

    settings = _settings(ctx)
    doc = ingest_file(file, settings, get_engine(settings.ocr))
    for page in doc.pages:
        steps = ", ".join(page.preprocess.steps) if page.preprocess else "text layer"
        typer.echo(f"# page {page.text.page_no}: {page.text.source.value} ({steps})")
    typer.echo(document_text(doc.page_texts))
    typer.echo(f"# {doc.seconds:.2f}s", err=True)


@app.command("ocr-check")
def ocr_check(
    ctx: typer.Context,
    dataset: Annotated[Path | None, typer.Option(help="Synthetic dataset directory.")] = None,
    per_capture: Annotated[int | None, typer.Option(help="Documents per capture type.")] = None,
) -> None:
    """OCR quality on the synthetic set: key-field recall, confidence, speed."""
    from gst_recon.eval.ocr_quality import run_ocr_check

    settings = _settings(ctx)
    ds = dataset or settings.resolve(settings.synthetic.output_dir)
    typer.echo(json.dumps(run_ocr_check(settings, ds, per_capture=per_capture), indent=2))


@app.command()
def extract(
    ctx: typer.Context,
    file: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="PDF or image.")],
    no_llm: Annotated[bool, typer.Option("--no-llm", help="Regex only (no model).")] = False,
) -> None:
    """Extract invoice fields (with per-field confidence) from one file as JSON."""
    from gst_recon.extract.llm import get_llm
    from gst_recon.extract.pipeline import extract_document
    from gst_recon.ingest.loader import ingest_file
    from gst_recon.ocr import get_engine

    settings = _settings(ctx)
    doc = ingest_file(file, settings, get_engine(settings.ocr))
    llm = None if no_llm else get_llm(settings)
    result = extract_document(doc, settings, llm)
    typer.echo(result.model_dump_json(indent=2))


def _repo(settings: Settings) -> Repository:
    conn = connect(settings.resolve(settings.paths.db_path))
    init_db(conn)
    return Repository(conn)


SUPPORTED = {".pdf", ".jpg", ".jpeg", ".png"}


@app.command()
def process(
    ctx: typer.Context,
    paths: Annotated[list[Path], typer.Argument(exists=True, help="Files or folders.")],
    no_llm: Annotated[bool, typer.Option("--no-llm", help="Regex and table rules only.")] = False,
) -> None:
    """Ingest, OCR, extract and validate invoices into the database (model loaded once)."""
    from gst_recon.ocr import get_engine
    from gst_recon.service import process_file

    settings = _settings(ctx)
    files = sorted(
        f
        for p in paths
        for f in ([p] if p.is_file() else p.rglob("*"))
        if f.is_file() and f.suffix.lower() in SUPPORTED
    )
    if not files:
        typer.echo("no PDF/JPG/PNG files found", err=True)
        raise typer.Exit(code=1)
    llm = None
    if not no_llm and settings.model_path.is_file():
        from gst_recon.extract.llm import get_llm

        llm = get_llm(settings)
    elif not no_llm:
        typer.echo("model not downloaded (`make model`): using rules only", err=True)
    repo = _repo(settings)
    engine = get_engine(settings.ocr)
    run_id = repo.start_run("ingest", {"files": len(files), "llm": llm is not None})
    counts = {"ok": 0, "needs_review": 0, "skipped": 0, "error": 0}
    try:
        for n, f in enumerate(files, start=1):
            out = process_file(f, settings, repo, engine, llm, run_id)
            key = (
                "error"
                if out.error
                else "skipped"
                if out.skipped
                else "needs_review"
                if out.needs_review
                else "ok"
            )
            counts[key] += 1
            typer.echo(
                f"[{n}/{len(files)}] {f.name}: {key} ({out.seconds:.1f}s)"
                + (f" {out.error}" if out.error else "")
            )
    finally:
        repo.finish_run(run_id, json.dumps(counts))
        repo.conn.close()
    typer.echo(json.dumps(counts))
    if counts["error"]:
        raise typer.Exit(code=2)


@app.command("import-2b")
def import_2b(
    ctx: typer.Context,
    file: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="GSTR-2B JSON.")],
) -> None:
    """Import a GSTR-2B JSON file into the database (once per file)."""
    from gst_recon.service import import_gstr2b

    repo = _repo(_settings(ctx))
    try:
        res = import_gstr2b(file, repo)
    finally:
        repo.conn.close()
    state = "already imported" if res.already_imported else "imported"
    typer.echo(f"{state}: {res.n_invoices} B2B invoices (return id {res.return_id})")
    for section, n in res.skipped_sections.items():
        typer.echo(f"not reconciled: section {section} ({n} suppliers)")


@app.command()
def match(ctx: typer.Context) -> None:
    """Reconcile every invoice in the database against imported GSTR-2B rows."""
    from gst_recon.service import reconcile_db

    settings = _settings(ctx)
    repo = _repo(settings)
    try:
        rec = reconcile_db(settings, repo, _load_classifier(settings))
    finally:
        repo.conn.close()
    typer.echo(json.dumps(rec.summary.as_dict(), indent=2))
    if rec.summary.drc01c_indicated:
        typer.echo(
            "NOTE: ITC in books exceeds GSTR-2B beyond the configured DRC-01C "
            "thresholds. For the accountant to review; not tax advice."
        )


@app.command("eval-extract")
def eval_extract(
    ctx: typer.Context,
    dataset: Annotated[Path | None, typer.Option(help="Synthetic dataset directory.")] = None,
    per_capture: Annotated[int | None, typer.Option(help="Documents per capture type.")] = None,
    limit: Annotated[int | None, typer.Option(help="Maximum documents.")] = None,
    no_llm: Annotated[bool, typer.Option("--no-llm", help="Skip the model.")] = False,
) -> None:
    """Field-level extraction accuracy on the synthetic set (with ablations)."""
    from gst_recon.eval.extraction import run_extraction_benchmark, select_truths
    from gst_recon.extract.llm import get_llm

    settings = _settings(ctx)
    ds = dataset or settings.resolve(settings.synthetic.output_dir)
    manifest = json.loads((ds / "manifest.json").read_text())
    settings = settings.model_copy(
        update={
            "business": settings.business.model_copy(
                update={"gstin": settings.business.gstin or manifest["buyer_gstin"]}
            )
        }
    )
    truths = select_truths(ds, limit=limit, per_capture=per_capture)
    bench = run_extraction_benchmark(settings, ds, None if no_llm else get_llm(settings), truths)
    typer.echo(json.dumps({**bench.summary(), "errors": bench.errors[:30]}, indent=2))


def _load_classifier(settings: Settings):  # type: ignore[no-untyped-def]
    from gst_recon.service import load_classifier

    return load_classifier(settings)


@app.command("train-matcher")
def train_matcher(
    ctx: typer.Context,
    with_corrections: Annotated[
        bool, typer.Option(help="Also learn from match decisions saved in the review UI.")
    ] = True,
) -> None:
    """Train the GSTR-2B pair classifier (synthetic seeds + human corrections)."""
    from gst_recon.match.train import train_pair_classifier

    settings = _settings(ctx)
    conn = None
    db_path = settings.resolve(settings.paths.db_path)
    if with_corrections and db_path.is_file():
        conn = connect(db_path)
    try:
        clf = train_pair_classifier(settings, conn=conn)
    finally:
        if conn is not None:
            conn.close()
    path = settings.resolve(settings.match.ml.model_path)
    clf.save(path)
    typer.echo(
        f"saved {clf.kind} classifier to {path} "
        f"({clf.n_train} pairs, {clf.n_positive} matches, "
        f"{clf.meta['human_corrections']} human corrections)"
    )


@app.command()
def reconcile(
    ctx: typer.Context,
    books: Annotated[Path, typer.Argument(help="Directory of invoice JSON files (books).")],
    gstr2b: Annotated[Path, typer.Argument(help="GSTR-2B JSON downloaded from the portal.")],
    out: Annotated[Path | None, typer.Option(help="Write all results as JSON here.")] = None,
) -> None:
    """Match book invoices against GSTR-2B and summarise ITC at risk."""
    from gst_recon.core.models import Invoice
    from gst_recon.ingest.gstr2b import load_gstr2b
    from gst_recon.match.engine import Reconciler
    from gst_recon.match.itc import summarise

    settings = _settings(ctx)
    book_map: dict[str, Invoice] = {}
    for path in sorted(books.glob("*.json")):
        data = json.loads(path.read_text())
        book_map[path.stem] = Invoice.model_validate(data.get("invoice", data))
    parsed = load_gstr2b(gstr2b)
    rows = {f"2B-{i:05d}": r for i, r in enumerate(parsed.invoices, start=1)}
    result = Reconciler(settings, _load_classifier(settings)).reconcile(book_map, rows)
    summary = summarise(result.results, book_map, rows, settings.itc)
    if out:
        out.write_text(json.dumps([r.model_dump(mode="json") for r in result.results], indent=2))
    typer.echo(json.dumps(summary.as_dict(), indent=2))
    if summary.drc01c_indicated:
        typer.echo(
            "NOTE: ITC in books exceeds GSTR-2B beyond the configured DRC-01C "
            "thresholds. For the accountant to review; not tax advice."
        )


@app.command()
def retrain(ctx: typer.Context) -> None:
    """Learn from review corrections: retrain the matcher, export field corrections."""
    from gst_recon.review.retrain import retrain as run_retrain

    settings = _settings(ctx)
    conn = connect(settings.resolve(settings.paths.db_path))
    init_db(conn)
    try:
        report = run_retrain(settings, conn)
    finally:
        conn.close()
    typer.echo(json.dumps(report.as_dict(), indent=2))


@app.command("app")
def run_app(ctx: typer.Context) -> None:
    """Start the review UI on http://localhost:8501 (offline)."""
    import subprocess
    import sys

    script = Path(__file__).parent / "app" / "streamlit_app.py"
    env = {**os.environ, "STREAMLIT_BROWSER_GATHER_USAGE_STATS": "false"}
    if ctx.obj and ctx.obj.get("config_path"):
        env["GST_RECON_CONFIG"] = str(ctx.obj["config_path"])
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(script),
        "--server.address",
        "localhost",
        "--browser.gatherUsageStats",
        "false",
    ]
    raise typer.Exit(subprocess.call(cmd, env=env))  # noqa: S603 - fixed arguments


@app.command()
def export(
    ctx: typer.Context,
    out: Annotated[Path | None, typer.Option(help="Output directory.")] = None,
) -> None:
    """Excel exception register, vendor email drafts and Tally XML (latest reconciliation)."""
    from gst_recon.service import export_all

    settings = _settings(ctx)
    repo = _repo(settings)
    try:
        res = export_all(settings, repo, out)
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    finally:
        repo.conn.close()
    typer.echo(f"register: {res.register}")
    typer.echo(f"email drafts: {len(res.emails)} in {res.register.parent / 'vendor_emails'}")
    typer.echo(f"tally: {res.tally} ({res.tally_vouchers} vouchers, skipped {res.tally_skipped})")
    typer.echo("Tally XML format is unconfirmed: verify by importing into TallyPrime.")


@app.command("eval-match")
def eval_match(
    ctx: typer.Context,
    dataset: Annotated[Path | None, typer.Option(help="Synthetic dataset directory.")] = None,
) -> None:
    """Matching accuracy per planted mismatch type and ITC caught (stage ablations)."""
    from gst_recon.eval.matching import run_matching_benchmark, run_noisy_pairing_benchmark

    settings = _settings(ctx)
    ds = dataset or settings.resolve(settings.synthetic.output_dir)
    clf = _load_classifier(settings)
    out = {
        "truth_books": run_matching_benchmark(settings, ds, clf),
        "noisy_books_pairing": run_noisy_pairing_benchmark(settings, ds, clf),
    }
    typer.echo(json.dumps(out, indent=2))


@app.command()
def benchmark(
    ctx: typer.Context,
    dataset: Annotated[Path | None, typer.Option(help="Synthetic dataset directory.")] = None,
    out: Annotated[Path, typer.Option(help="Report directory.")] = Path("reports"),
    per_capture: Annotated[
        int, typer.Option(help="Documents per capture type for the extraction ablation.")
    ] = 8,
    e2e_mode: Annotated[
        str, typer.Option(help="llm.mode for the end-to-end run: always | fallback.")
    ] = "fallback",
    skip_e2e: Annotated[bool, typer.Option(help="Skip the end-to-end run.")] = False,
    e2e_limit: Annotated[
        int | None, typer.Option(help="Only the first N documents (no matching score).")
    ] = None,
) -> None:
    """Full benchmark: extraction ablation, end-to-end run, matching ablations.
    Writes reports/benchmark.md, CSVs and results.json."""
    from gst_recon.eval.endtoend import run_end_to_end
    from gst_recon.eval.extraction import run_extraction_benchmark, select_truths
    from gst_recon.eval.matching import run_matching_benchmark, run_noisy_pairing_benchmark
    from gst_recon.eval.report import hardware, now, write_report
    from gst_recon.extract.llm import get_llm
    from gst_recon.match.train import train_pair_classifier

    settings = _settings(ctx)
    ds = dataset or settings.resolve(settings.synthetic.output_dir)
    manifest = json.loads((ds / "manifest.json").read_text())
    settings = settings.model_copy(
        update={
            "business": settings.business.model_copy(
                update={"gstin": settings.business.gstin or manifest["buyer_gstin"]}
            )
        }
    )
    clf = _load_classifier(settings) or train_pair_classifier(settings)
    llm = get_llm(settings) if settings.model_path.is_file() else None
    results: dict[str, object] = {
        "generated": now(),
        "hardware": hardware(),
        "dataset": {"path": str(ds), "n_documents": len(list((ds / "truth").glob("*.json")))},
        "end_to_end_mode": e2e_mode,
    }
    if llm is not None and per_capture > 0:
        truths = select_truths(ds, per_capture=per_capture)
        results["extraction_sample"] = run_extraction_benchmark(settings, ds, llm, truths).summary()
    if not skip_e2e:
        e2e_settings = settings.model_copy(
            update={"llm": settings.llm.model_copy(update={"mode": e2e_mode})}
        )
        results["end_to_end"] = run_end_to_end(e2e_settings, ds, llm, clf, e2e_limit)
    results["matching_truth"] = run_matching_benchmark(settings, ds, clf)
    results["matching_noisy"] = run_noisy_pairing_benchmark(settings, ds, clf)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=2, default=str))
    path = write_report(out, results, settings)
    typer.echo(f"wrote {path}")


def _total_ram_gb() -> float | None:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3
    except (ValueError, OSError, AttributeError):
        return None


@app.command()
def doctor(ctx: typer.Context) -> None:
    """Check that the machine has what the pipeline needs. Exit 1 if not."""
    settings = _settings(ctx)
    ok = True

    def report(name: str, passed: bool, detail: str) -> None:
        nonlocal ok
        ok &= passed
        typer.echo(f"[{'OK' if passed else 'MISSING'}] {name}: {detail}")

    report("python", True, platform.python_version())
    tesseract = shutil.which("tesseract")
    report("tesseract", tesseract is not None, tesseract or "install tesseract-ocr")
    model = settings.model_path
    report("llm model", model.is_file(), str(model) if model.is_file() else "run `make model`")
    ram = _total_ram_gb()
    report("ram", True, f"{ram:.1f} GB total" if ram else "unknown")
    report("network guard", True, "on" if settings.privacy.block_network else "OFF (config)")
    if not ok:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
