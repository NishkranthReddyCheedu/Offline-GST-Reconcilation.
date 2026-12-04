"""Download the local LLM once and verify its SHA-256.

This is the ONLY step in the project that uses the network, and it runs only
from `make setup` / `make model`. Repo, pinned revision, file name and checksum
come from configs/default.yaml (or --config). Uses only the standard library.

Usage: python scripts/download_model.py [--config my.yaml] [--force]
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

from gst_recon.core.config import load_settings

CHUNK = 1 << 20


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: Path) -> None:
    if not url.startswith("https://huggingface.co/"):
        raise ValueError(f"refusing to download from unexpected URL: {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "gst-recon-setup"})  # noqa: S310
    with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as out:  # noqa: S310
        total = int(resp.headers.get("Content-Length", 0))
        done = 0
        while block := resp.read(CHUNK):
            out.write(block)
            done += len(block)
            if total:
                print(f"\r  {done / 1e6:7.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print()
    tmp.replace(dest)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--force", action="store_true", help="re-download even if present")
    args = parser.parse_args()

    settings = load_settings(args.config)
    llm = settings.llm
    dest = settings.model_path
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.is_file() and not args.force:
        print(f"Model present at {dest}; verifying checksum...")
        if sha256_of(dest) == llm.sha256:
            print("Checksum OK. Nothing to do.")
            return 0
        print("Checksum mismatch; re-downloading.")

    url = f"https://huggingface.co/{llm.repo_id}/resolve/{llm.revision}/{llm.filename}"
    print(f"Downloading {llm.filename} ({llm.license}) from {llm.repo_id}@{llm.revision[:8]}")
    download(url, dest)
    actual = sha256_of(dest)
    if actual != llm.sha256:
        dest.unlink()
        print(f"ERROR: checksum mismatch (expected {llm.sha256}, got {actual}).", file=sys.stderr)
        return 1
    print(f"Saved and verified: {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
