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
from gst_recon.db import connect, init_db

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
    ctx.obj = {"settings": settings}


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
