#!/usr/bin/env python3
"""Download HAGS F606W DRZ images individually with resumable cURL transfers.

Reads the existing MAST inventory CSV, skips files with the exact expected size,
and resumes smaller files using `curl --continue-at -`.
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import shutil
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import quote

ROOT = Path("data/raw/HAGS")
IMAGE_DIR = ROOT / "images"
INVENTORY = ROOT / "hags_images_inventory.csv"
DOWNLOAD_ENDPOINT = "https://mast.stsci.edu/api/v0.1/Download/file?uri="
LOCK_FILE = ROOT / ".resumable_download.lock"


def load_images() -> list[dict[str, object]]:
    if not INVENTORY.is_file():
        raise FileNotFoundError(f"Inventory not found: {INVENTORY}")

    images: list[dict[str, object]] = []
    with INVENTORY.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"productFilename", "size", "dataURI"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(
                f"Inventory is missing required columns: {', '.join(sorted(missing))}"
            )

        for row in reader:
            filename = (row.get("productFilename") or "").strip()
            data_uri = (row.get("dataURI") or "").strip()
            size_text = (row.get("size") or "").strip()

            if not filename.lower().endswith("_f606w_v1_drz.fits"):
                continue
            if not filename or not data_uri or not size_text:
                raise ValueError(f"Incomplete inventory row: {row}")

            expected_size = int(size_text)
            if expected_size <= 0:
                raise ValueError(f"Invalid expected size for {filename}: {size_text}")

            images.append(
                {
                    "filename": Path(filename).name,
                    "expected_size": expected_size,
                    "data_uri": data_uri,
                }
            )

    if not images:
        raise RuntimeError("No HAGS F606W DRZ images found in the inventory.")

    images.sort(key=lambda item: str(item["filename"]))
    return images


def human_bytes(value: int) -> str:
    amount = float(value)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if amount < 1024 or unit == "TiB":
            return f"{amount:.2f} {unit}"
        amount /= 1024
    return f"{amount:.2f} TiB"


def download_one(
    item: dict[str, object],
    attempts: int,
    stall_seconds: int,
    min_speed: int,
) -> bool:
    filename = str(item["filename"])
    expected = int(item["expected_size"])
    data_uri = str(item["data_uri"])
    destination = IMAGE_DIR / filename

    current = destination.stat().st_size if destination.exists() else 0

    if current == expected:
        print(f"SKIP complete: {filename} ({human_bytes(expected)})", flush=True)
        return True
    if current > expected:
        print(
            f"ERROR oversized file, leaving untouched: {filename} "
            f"({human_bytes(current)} > {human_bytes(expected)})",
            flush=True,
        )
        return False

    url = DOWNLOAD_ENDPOINT + quote(data_uri, safe=":/")
    print(
        f"\nDOWNLOAD: {filename}\n"
        f"  Existing:  {human_bytes(current)}\n"
        f"  Expected:  {human_bytes(expected)}\n"
        f"  Remaining: {human_bytes(expected - current)}",
        flush=True,
    )

    for attempt in range(1, attempts + 1):
        # Deliberately do NOT use curl's --retry-all-errors here. We restart
        # cURL ourselves so every new attempt can inspect the current file size
        # and resume from that exact offset with --continue-at -.
        command = [
            "curl",
            "--fail",
            "--location",
            "--show-error",
            "--connect-timeout",
            "30",
            "--speed-time",
            str(stall_seconds),
            "--speed-limit",
            str(min_speed),
            "--continue-at",
            "-",
            "--output",
            str(destination),
            url,
        ]

        print(f"  Attempt {attempt}/{attempts}; resuming from current file size...", flush=True)
        result = subprocess.run(command, check=False)
        current = destination.stat().st_size if destination.exists() else 0

        if result.returncode == 0 and current == expected:
            print(f"COMPLETE: {filename} ({human_bytes(current)})", flush=True)
            return True

        if current > expected:
            print(
                f"ERROR: {filename} is larger than its inventory size; "
                "leaving it untouched.",
                flush=True,
            )
            return False

        print(
            f"  Attempt failed (curl exit {result.returncode}); "
            f"local size is now {human_bytes(current)} of {human_bytes(expected)}.",
            flush=True,
        )
        if attempt < attempts:
            delay = min(15 * attempt, 120)
            print(f"  Retrying in {delay} seconds. Partial bytes are preserved.", flush=True)
            time.sleep(delay)

    print(f"FAILED after {attempts} attempts: {filename}", flush=True)
    return False


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Resume-download HAGS F606W DRZ FITS images from the MAST inventory."
    )
    parser.add_argument(
        "--only",
        help="Download only this exact FITS filename (useful for the first resume test).",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=0,
        help="Limit the number of selected files (0 means all).",
    )
    parser.add_argument(
        "--attempts",
        type=int,
        default=8,
        help="Maximum cURL attempts per file (default: 8).",
    )
    parser.add_argument(
        "--stall-seconds",
        type=int,
        default=300,
        help="Abort an attempt if speed stays below the threshold for this many seconds (default: 300).",
    )
    parser.add_argument(
        "--min-speed",
        type=int,
        default=64,
        help="Minimum transfer speed in bytes/second before stall timeout applies (default: 64).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show which files would be skipped or downloaded without making network requests.",
    )
    args = parser.parse_args()

    if args.attempts < 1 or args.stall_seconds < 1 or args.min_speed < 1:
        parser.error("--attempts, --stall-seconds and --min-speed must be positive.")
    if args.max_files < 0:
        parser.error("--max-files cannot be negative.")
    if shutil.which("curl") is None:
        print("ERROR: curl is not installed or not on PATH.", file=sys.stderr)
        return 2

    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    images = load_images()

    if args.only:
        images = [item for item in images if item["filename"] == args.only]
        if not images:
            print(f"ERROR: filename not found in inventory: {args.only}", file=sys.stderr)
            return 2
    if args.max_files:
        images = images[: args.max_files]

    print(f"Inventory images selected: {len(images)}", flush=True)

    if args.dry_run:
        for item in images:
            path = IMAGE_DIR / str(item["filename"])
            expected = int(item["expected_size"])
            current = path.stat().st_size if path.exists() else 0
            if current == expected:
                status = "COMPLETE / SKIP"
            elif current < expected:
                status = f"RESUME from {human_bytes(current)}"
            else:
                status = "OVERSIZED / MANUAL REVIEW"
            print(f"{status}: {path.name} | expected {human_bytes(expected)}")
        return 0

    # Linux file lock prevents accidentally running two copies of this script.
    with LOCK_FILE.open("w", encoding="utf-8") as lock_handle:
        try:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("ERROR: another resumable HAGS downloader holds the lock.", file=sys.stderr)
            return 2

        completed = skipped_or_completed = failed = 0
        for index, item in enumerate(images, start=1):
            print(f"\n[{index}/{len(images)}]", flush=True)
            ok = download_one(
                item,
                attempts=args.attempts,
                stall_seconds=args.stall_seconds,
                min_speed=args.min_speed,
            )
            if ok:
                completed += 1
            else:
                failed += 1
                # Continue to the next product; a later run will resume this one.
            if index < len(images):
                time.sleep(2)

        print("\n=== DOWNLOAD SUMMARY ===", flush=True)
        print(f"Selected: {len(images)}", flush=True)
        print(f"Complete or already complete: {completed}", flush=True)
        print(f"Failed / require another run: {failed}", flush=True)
        return 0 if failed == 0 else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted. Partial files are preserved; rerun to resume.", file=sys.stderr)
        raise SystemExit(130)
