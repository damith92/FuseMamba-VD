#!/usr/bin/env python3
"""Download FuseMamba-VD pretrained checkpoints.

The released checkpoints are hosted on Google Drive. This script uses ``gdown``
for Google Drive URLs and falls back to ``urllib`` for ordinary direct URLs.

Examples:
    bash scripts/download_weights.sh

    python tools/download_pretrained.py --output-dir pretrained

    python tools/download_pretrained.py \
        --combined-url https://example.org/fusemamba_vd_combined.pth \
        --dvd-url https://example.org/fusemamba_vd_dvd.pth
"""

from __future__ import annotations

import argparse
import re
import sys
import urllib.request
from pathlib import Path
from urllib.parse import parse_qs, urlparse

DEFAULT_COMBINED_URL = "https://drive.google.com/file/d/1PfTNAoJs9vyYoYxGybPCTmXitp2U-kaT/view?usp=sharing"
DEFAULT_DVD_URL = "https://drive.google.com/file/d/1iyoT7J_1THiP9eGHlQn7aSh-PRF4n44h/view?usp=sharing"


def extract_google_drive_file_id(url: str) -> str | None:
    """Extract a Google Drive file id from common share/download URL formats."""
    parsed = urlparse(url)
    if "drive.google.com" not in parsed.netloc:
        return None

    # https://drive.google.com/file/d/<ID>/view?usp=sharing
    match = re.search(r"/file/d/([^/]+)", parsed.path)
    if match:
        return match.group(1)

    # https://drive.google.com/open?id=<ID>
    # https://drive.google.com/uc?id=<ID>&export=download
    query_id = parse_qs(parsed.query).get("id")
    if query_id:
        return query_id[0]

    return None


def download_google_drive(url: str, output_path: Path) -> None:
    try:
        import gdown
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(
            "Google Drive checkpoint downloads require gdown. "
            "Install dependencies with `pip install -r requirements.txt` "
            "or run `pip install gdown`."
        ) from exc

    file_id = extract_google_drive_file_id(url)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading Google Drive checkpoint -> {output_path}")
    if file_id:
        result = gdown.download(id=file_id, output=str(output_path), quiet=False)
    else:
        result = gdown.download(url=url, output=str(output_path), quiet=False, fuzzy=True)
    if result is None or not output_path.exists():
        raise RuntimeError(
            f"gdown could not download {url}. Check that the file is shared as "
            "'Anyone with the link can view' and that Google Drive quota has not been exceeded."
        )


def download_direct(url: str, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url} -> {output_path}")
    urllib.request.urlretrieve(url, output_path)


def download(url: str, output_path: Path, *, force: bool = False) -> None:
    if not url or url.startswith("<"):
        print(f"Skipping placeholder URL for {output_path.name}")
        return

    if output_path.exists() and not force:
        size_mb = output_path.stat().st_size / (1024 ** 2)
        print(f"Skipping existing {output_path} ({size_mb:.1f} MB). Use --force to re-download.")
        return

    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    if extract_google_drive_file_id(url):
        download_google_drive(url, tmp_path)
    else:
        download_direct(url, tmp_path)

    if not tmp_path.exists() or tmp_path.stat().st_size == 0:
        raise RuntimeError(f"Downloaded file is empty: {tmp_path}")

    tmp_path.replace(output_path)
    print(f"Saved {output_path} ({output_path.stat().st_size / (1024 ** 2):.1f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download FuseMamba-VD pretrained checkpoints")
    parser.add_argument(
        "--combined-url",
        default=DEFAULT_COMBINED_URL,
        help="URL for the combined-dataset checkpoint",
    )
    parser.add_argument(
        "--dvd-url",
        default=DEFAULT_DVD_URL,
        help="URL for the DVD checkpoint",
    )
    parser.add_argument(
        "--output-dir",
        default="pretrained",
        help="Directory where checkpoints will be saved",
    )
    parser.add_argument("--force", action="store_true", help="Re-download even when files already exist")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    try:
        download(args.combined_url, out_dir / "fusemamba_vd_combined.pth", force=args.force)
        download(args.dvd_url, out_dir / "fusemamba_vd_dvd.pth", force=args.force)
    except Exception as exc:  # pragma: no cover - depends on network/filesystem
        print(f"Download failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
