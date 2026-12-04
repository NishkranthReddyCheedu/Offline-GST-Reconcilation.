#!/usr/bin/env bash
# Install system packages the pipeline needs: Tesseract OCR (+ English data).
# Idempotent: does nothing if tesseract is already on PATH.
set -euo pipefail

if command -v tesseract >/dev/null 2>&1; then
  echo "tesseract found: $(tesseract --version 2>&1 | head -1)"
  exit 0
fi

SUDO=""
if [ "$(id -u)" -ne 0 ] && command -v sudo >/dev/null 2>&1; then SUDO="sudo"; fi

if command -v apt-get >/dev/null 2>&1; then
  $SUDO apt-get update -qq
  $SUDO env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq tesseract-ocr tesseract-ocr-eng
elif command -v brew >/dev/null 2>&1; then
  brew install tesseract
elif command -v dnf >/dev/null 2>&1; then
  $SUDO dnf install -y tesseract tesseract-langpack-eng
else
  echo "Please install Tesseract OCR 5.x manually and re-run 'make setup'." >&2
  echo "  Windows: use WSL, or https://github.com/UB-Mannheim/tesseract/wiki" >&2
  exit 1
fi
tesseract --version | head -1
