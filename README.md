# Offline GST Invoice Reconciliation Copilot

![offline](https://img.shields.io/badge/runs-100%25%20offline-2ea44f)
![cpu](https://img.shields.io/badge/hardware-CPU--only%2C%208%20GB%20RAM-blue)
![keys](https://img.shields.io/badge/API%20keys-none-lightgrey)

Turns a small business's purchase invoices (PDFs, scans, phone photos) into a clean
purchase register, reconciles it against GSTR-2B, and flags input tax credit (ITC) at
risk. Everything runs on a CPU-only laptop. No data leaves the machine.

> **Status:** Phases 0-1 done (scaffold, synthetic data). The full README (problem statement, demo, results)
> comes in Phase 8. Every metric stays **[PLACEHOLDER]** until the benchmark produces it.

## How it works

```mermaid
flowchart LR
    A[PDF / scan / photo] --> B[ingest<br/>text-layer check, PDF→image,<br/>deskew, rotate, binarise]
    B -->|text layer| D
    B -->|image| C[ocr<br/>Tesseract adapter<br/>words + boxes + conf]
    C --> D[extract<br/>regex/heuristics + local LLM<br/>JSON-schema constrained]
    D --> E[validate<br/>GSTIN checksum, state/POS,<br/>tax arithmetic, totals, dates]
    E --> F[(SQLite)]
    G[GSTR-2B JSON] --> F
    F --> H[match<br/>exact → fuzzy → ML pair classifier<br/>blocking + 1:1 assignment]
    H --> I[review<br/>Streamlit queue, corrections<br/>→ training labels]
    I --> F
    I --> J[export<br/>Excel register, vendor emails,<br/>Tally XML]
```

| Concern | Choice |
|---|---|
| LLM | Qwen3-1.7B Q4_K_M GGUF (Apache-2.0) via llama-cpp-python, in-process, schema-constrained JSON; swappable in `configs/default.yaml` |
| OCR | Tesseract 5 (default); RapidOCR adapter pluggable |
| Storage / UI | SQLite (money as integer paise) / Streamlit (usage stats off, localhost only) |

## Setup

Requirements: Linux, macOS or WSL; Python 3.11–3.13; 8 GB RAM; no GPU.

```bash
make setup      # installs Tesseract if missing, pinned deps, downloads + verifies the model, creates the DB
```

`make setup` is the only step that uses the network. In Codespaces the devcontainer runs it automatically.

## Commands

```bash
make test           # fast unit + integration tests
make offline-test   # pipeline with all sockets blocked; fails on any network attempt
make lint           # ruff
.venv/bin/gst-recon doctor   # check tesseract, model, RAM
.venv/bin/gst-recon config   # show effective configuration
```

## Privacy

- **Runtime network calls:** none. The CLI installs a socket guard (`privacy.block_network`)
  that raises on any outbound connection or DNS lookup.
- **Tests:** every test runs under that guard.
- **Telemetry:** Streamlit usage statistics and Hugging Face telemetry are switched off.

## Unconfirmed rules and formats (verify before relying on them)

These are kept in `configs/default.yaml`, tagged `VERIFY`:

- **Rule 88D / DRC-01C trigger:** ₹25 lakh **and** 20% (as understood from
  Notification 38/2023-CT); reply window of 7 days.
- **GST rate slabs:** historic and current rates are accepted (rates changed in September 2025).
- **GSTR-2B JSON field names.** The generator and parser use the B2B structure
  `data.docdata.b2b[].{ctin, trdnm, inv[].{inum, dt, val, pos, rev, itcavl, items[].{rt, txval, igst, cgst, sgst, cess}}}`,
  with `rtnprd` in MMYYYY and dates in DD-MM-YYYY.
  - **Unconfirmed:** `version`, `chksum`, `gendt`, `supfildt`, `supprd`, `typ`, `rsn`, `srctyp`,
    `diffprcnt`, `irn`, `irngendate`. They are generated as placeholders and the parser does not rely on them.
  - **Omitted:** the `itcsumm` section.
- **HSN codes and GST rates in the synthetic catalogue** are illustrative, not a tax reference.
- **Tally XML:** verify by importing into TallyPrime (Phase 7).

## Disclaimer

This tool flags issues for an accountant to decide on. It is not tax advice and does
not file returns. All data in this repository is synthetic.

## License

MIT. The model is downloaded separately under its own license (Apache-2.0).
