#!/usr/bin/env bash
# Runs once when the Codespace / dev container is created.
# Installs Tesseract + build tools, Python deps, and downloads the model.
set -euo pipefail
sudo apt-get update -qq
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
  tesseract-ocr tesseract-ocr-eng build-essential cmake
make setup
