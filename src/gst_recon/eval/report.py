"""Write the benchmark report (Markdown + CSV) from measured results only."""

from __future__ import annotations

import csv
import datetime as dt
import os
import platform
import re
from pathlib import Path
from typing import Any

from gst_recon import __version__
from gst_recon.core.config import Settings
from gst_recon.core.models import INVOICE_FIELDS


def hardware() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": platform.python_version(),
        "os": f"{platform.system()} {platform.release()}",
        "logical_cpus": os.cpu_count(),
    }
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        text = cpuinfo.read_text()
        m = re.search(r"model name\s*:\s*(.+)", text)
        info["cpu"] = m.group(1).strip() if m else None
        cores = {
            (p, c)
            for p, c in re.findall(r"physical id\s*:\s*(\d+).*?core id\s*:\s*(\d+)", text, re.S)
        }
        info["physical_cores"] = len(cores) or None
    try:
        info["ram_gb"] = round(
            os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3, 1
        )
    except (ValueError, OSError, AttributeError):
        info["ram_gb"] = None
    try:
        import pytesseract

        info["tesseract"] = f"Tesseract {pytesseract.get_tesseract_version()}"
    except Exception:  # missing binary: report, do not fail the benchmark
        info["tesseract"] = None
    return info


def _f(x: Any, digits: int = 3) -> str:
    if x is None:
        return "n/a"
    if isinstance(x, float):
        return f"{x:.{digits}f}"
    return str(x)


def _table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(_f(c) for c in r) + " |" for r in rows]
    return [*out, ""]


def _write_csv(path: Path, headers: list[str], rows: list[list[Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(rows)


def write_report(out_dir: Path, results: dict[str, Any], settings: Settings) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    hw = results["hardware"]
    md: list[str] = [
        "# Benchmark report",
        "",
        f"Generated {results['generated']} by `gst-recon benchmark` (v{__version__}). "
        "Every number below was measured by this run on synthetic data.",
        "",
        "## Setup",
        "",
        f"- CPU: {hw.get('cpu')} ({hw.get('physical_cores')} physical cores, "
        f"{hw.get('logical_cpus')} logical), RAM {hw.get('ram_gb')} GB",
        f"- {hw.get('os')}, Python {hw.get('python')}, {hw.get('tesseract')}",
        f"- LLM: {settings.llm.filename} via llama.cpp, CPU only, "
        f"{settings.llm.n_threads or 'auto'} threads",
        f"- Dataset: {results['dataset']['n_documents']} synthetic invoices "
        f"(seed {settings.synthetic.seed}), GSTR-2B with planted mismatches",
        "",
    ]
    csvs: list[str] = []

    ext = results.get("extraction_sample")
    if ext:
        md += [
            "## Extraction ablation (sample)",
            "",
            f"{ext['documents']} documents (equal numbers of digital PDFs, scans and phone "
            "photos). Field-level precision / recall / F1 over the 12 header fields; line "
            "items matched on taxable value and GST rate.",
            "",
        ]
        rows = []
        for mode, s in ext["modes"].items():
            o = s["overall"]
            rows.append(
                [
                    mode,
                    o["precision"],
                    o["recall"],
                    o["f1"],
                    s["line_items"]["f1"],
                    f"{s['documents_all_fields_correct']}/{s['documents']}",
                ]
            )
        md += _table(
            ["mode", "precision", "recall", "F1", "line-item F1", "documents fully correct"], rows
        )
        frows = [
            [
                mode,
                f,
                s["per_field"][f]["precision"],
                s["per_field"][f]["recall"],
                s["per_field"][f]["f1"],
            ]
            for mode, s in ext["modes"].items()
            for f in INVOICE_FIELDS
        ]
        _write_csv(
            out_dir / "extraction_fields.csv", ["mode", "field", "precision", "recall", "f1"], frows
        )
        csvs.append("extraction_fields.csv")
        crows = [
            [cap, mode, v["precision"], v["recall"], v["f1"], v["line_f1"]]
            for cap, modes in ext["by_capture"].items()
            for mode, v in modes.items()
        ]
        md += ["By capture type (F1):", ""]
        modes = list(ext["modes"])
        md += _table(
            ["capture", *modes],
            [
                [cap, *[ext["by_capture"][cap].get(m, {}).get("f1") for m in modes]]
                for cap in ext["by_capture"]
            ],
        )
        _write_csv(
            out_dir / "extraction_by_capture.csv",
            ["capture", "mode", "precision", "recall", "f1", "line_f1"],
            crows,
        )
        csvs.append("extraction_by_capture.csv")
        rv = ext.get("review", {})
        if "wrong_values_flagged" in rv:
            md += [
                f"Review queue (confidence below "
                f"{settings.review.field_confidence_threshold}): "
                f"{_f(rv['share_of_invoices'] * 100, 1)}% of invoices and "
                f"{_f(rv['share_of_fields'] * 100, 1)}% of fields are flagged. Of the wrong "
                f"values in `llm_regex_val`, {rv['wrong_values_flagged']} were flagged and "
                f"{rv['wrong_values_accepted']} would pass without review; "
                f"{rv['correct_values_flagged']} correct values were flagged anyway.",
                "",
                "Flagged fields: "
                + ", ".join(f"{k} {v}" for k, v in rv["flagged_by_field"].items()),
                "",
            ]
        t = ext["seconds_per_invoice"]
        md += [
            "Seconds per invoice on this sample (`llm.mode: always`): "
            f"median {_f(t['median'], 1)}, p95 {_f(t['p95'], 1)} "
            f"(OCR median {_f(t['ocr_median'], 1)}, LLM median {_f(t['llm_median'], 1)}). "
            f"In `fallback` mode: median {_f(t['fallback_mode_median'], 1)}, "
            f"p95 {_f(t['fallback_mode_p95'], 1)}, model used on "
            f"{_f((t['fallback_mode_llm_share'] or 0) * 100, 0)}% of invoices.",
            "",
        ]

    e2e = results.get("end_to_end")
    if e2e:
        t = e2e["seconds_per_invoice"]
        o = e2e["extraction"]["overall"]
        md += [
            "## End to end (every document)",
            "",
            f"{e2e['documents']} documents through ingest, OCR, extraction "
            f"(`llm.mode: {results['end_to_end_mode']}`), validation and matching.",
            "",
            f"- Extraction F1 {_f(o['f1'])} (precision {_f(o['precision'])}, recall "
            f"{_f(o['recall'])}); line-item F1 {_f(e2e['extraction']['line_items']['f1'])}",
            f"- Seconds per invoice: median {_f(t['median'], 1)}, p95 {_f(t['p95'], 1)}; "
            f"model used on {_f(e2e['llm_share'] * 100, 1)}% of invoices",
            f"- Invoices flagged for review: {_f(e2e['review_share'] * 100, 1)}%",
            f"- Peak RAM of the benchmark process: {_f(e2e['peak_rss_mb'], 0)} MB",
            f"- Failures: {len(e2e['failures'])}",
            "",
        ]
        md += ["Extraction F1 by capture type:", ""]
        md += _table(
            ["capture", "precision", "recall", "F1", "line-item F1"],
            [
                [c, v["precision"], v["recall"], v["f1"], v["line_f1"]]
                for c, v in e2e["extraction_by_capture"].items()
            ],
        )

    match_sets = [
        (k, v)
        for k, v in (
            ("truth books", results.get("matching_truth")),
            ("extracted books", (e2e or {}).get("matching")),
        )
        if v
    ]
    if match_sets:
        md += [
            "## Matching",
            "",
            "Recall per planted mismatch type (correct status and, where expected, the "
            'right GSTR-2B row). "truth books" isolates matching; "extracted books" '
            "uses the end-to-end extraction output.",
            "",
        ]
        mrows = []
        for name, res in match_sets:
            abl = list(res)
            types = sorted(next(iter(res.values()))["recall_by_planted_type"])
            md += [f"### {name}", ""]
            md += _table(
                ["planted type", "n", *abl],
                [
                    [
                        ty,
                        res[abl[0]]["recall_by_planted_type"][ty]["n"],
                        *[res[a]["recall_by_planted_type"][ty]["recall"] for a in abl],
                    ]
                    for ty in types
                ],
            )
            md += _table(
                ["ablation", "accuracy", "ITC planted (Rs)", "ITC caught (Rs)", "ITC caught %"],
                [
                    [
                        a,
                        res[a]["overall_accuracy"],
                        res[a]["itc_planted_rupees"],
                        res[a]["itc_caught_rupees"],
                        res[a]["itc_caught_percent"],
                    ]
                    for a in abl
                ],
            )
            md += ["Precision per predicted status (full pipeline):", ""]
            last = res[abl[-1]]["precision_by_predicted_status"]
            md += _table(
                ["status", "predicted", "correct", "precision"],
                [[k, v["n"], v["correct"], v["precision"]] for k, v in last.items()],
            )
            for a in abl:
                for ty, v in res[a]["recall_by_planted_type"].items():
                    mrows.append([name, a, ty, v["n"], v["correct"], v["recall"]])
        _write_csv(
            out_dir / "matching.csv",
            ["books", "ablation", "planted_type", "n", "correct", "recall"],
            mrows,
        )
        csvs.append("matching.csv")

    noisy = results.get("matching_noisy")
    if noisy:
        md += [
            "### Pairing under simulated extraction noise",
            "",
            "Ground-truth books with OCR-style errors injected (invoice number "
            "characters, amounts, dates, GSTIN characters, names) at the given rate.",
            "",
        ]
        rows = [
            [rate, a, v["pair_recall"], v["pair_precision"], v["wrong"]]
            for rate, abl in noisy.items()
            for a, v in abl.items()
        ]
        md += _table(
            ["noise rate", "ablation", "pair recall", "pair precision", "wrong pairings"], rows
        )
        _write_csv(
            out_dir / "matching_noise.csv",
            ["noise_rate", "ablation", "pair_recall", "pair_precision", "wrong"],
            rows,
        )
        csvs.append("matching_noise.csv")

    md += ["## Files", "", *[f"- `{c}`" for c in csvs], "- `results.json` (everything above)", ""]
    path = out_dir / "benchmark.md"
    path.write_text("\n".join(md), encoding="utf-8")
    return path


def now() -> str:
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M")
