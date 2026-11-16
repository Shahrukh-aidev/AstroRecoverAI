
"""Build one reliable validity-metadata packet per original HAGS observation.

Each packet represents the full-resolution SCI/WHT validity mask for one
original FITS observation. Packets are not generated per training patch.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os

from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits

from astrorecover.transmission.validity_metadata import (
    deserialize_validity_mask,
    serialize_validity_mask,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_IMAGE_DIR = Path("data/raw/HAGS/images")
DEFAULT_MANIFEST = Path(
    "data/processed/HAGS/hags_usable_manifest.csv"
)
DEFAULT_OUTPUT_DIR = Path(
    "data/processed/HAGS/validity_metadata"
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def atomic_write(path: Path, data: bytes) -> None:
    """Write a file atomically so interrupted runs do not leave partial packets."""

    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = path.with_name(
        f".{path.name}.tmp.{os.getpid()}"
    )

    try:
        temporary.write_bytes(data)
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def read_manifest(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(f"Manifest not found: {path}")

    filenames: list[str] = []

    with path.open(
        "r",
        newline="",
        encoding="utf-8",
    ) as stream:

        reader = csv.DictReader(stream)

        required = {"filename", "status"}
        available = set(reader.fieldnames or [])
        missing = required - available

        if missing:
            raise ValueError(
                f"Manifest is missing columns: {sorted(missing)}"
            )

        seen: set[str] = set()

        for row in reader:
            filename = (row.get("filename") or "").strip()
            status = (row.get("status") or "").strip().upper()

            if not filename:
                raise ValueError(
                    "Manifest contains an empty filename"
                )

            if filename in seen:
                raise ValueError(
                    f"Duplicate manifest filename: {filename}"
                )

            seen.add(filename)

            if status == "VALID":
                if Path(filename).name != filename:
                    raise ValueError(
                        f"Unsafe FITS filename in manifest: {filename}"
                    )

                filenames.append(filename)

    if not filenames:
        raise ValueError("Manifest has no VALID observations")

    return sorted(filenames)


def build_one_packet(
    fits_path: Path,
    packet_path: Path,
    *,
    image_id: str,
    force: bool,
) -> dict[str, Any]:
    """Generate or validate one packet for the entire original observation."""

    source_stat = fits_path.stat()

    if not force and packet_path.is_file():

        packet = packet_path.read_bytes()

        valid = deserialize_validity_mask(
            packet,
            expected_image_id=image_id,
        )

        return {
            "filename": image_id,
            "packet_path": packet_path.name,
            "height": int(valid.shape[0]),
            "width": int(valid.shape[1]),
            "validity_payload_bytes": (
                valid.size + 7
            ) // 8,
            "packet_bytes": len(packet),
            "packet_sha256": sha256_bytes(packet),
            "source_size_bytes": source_stat.st_size,
            "source_mtime_ns": source_stat.st_mtime_ns,
            "action": "reused",
        }

    with fits.open(
        fits_path,
        memmap=True,
        lazy_load_hdus=True,
    ) as hdul:

        if "SCI" not in hdul or "WHT" not in hdul:
            raise ValueError(
                f"SCI/WHT extension missing: {fits_path.name}"
            )

        sci_hdu = hdul["SCI"]
        wht_hdu = hdul["WHT"]

        if sci_hdu.data is None or wht_hdu.data is None:
            raise ValueError(
                f"SCI/WHT data missing: {fits_path.name}"
            )

        if (
            sci_hdu.data.ndim != 2
            or sci_hdu.data.shape != wht_hdu.data.shape
        ):
            raise ValueError(
                f"SCI/WHT shape mismatch or non-2D arrays: "
                f"{fits_path.name}"
            )

        # Compute the full-observation validity map.
        # Original SCI values are never modified.
        valid = np.isfinite(sci_hdu.data)
        valid &= np.isfinite(wht_hdu.data)
        valid &= wht_hdu.data > 0

        valid = np.ascontiguousarray(valid, dtype=np.bool_)

    packet = serialize_validity_mask(
        valid,
        image_id=image_id,
    )

    # Verify packet integrity before storing it.
    decoded = deserialize_validity_mask(
        packet,
        expected_image_id=image_id,
    )

    if not np.array_equal(decoded, valid):
        raise RuntimeError(
            f"Validity packet round-trip mismatch: {image_id}"
        )

    atomic_write(packet_path, packet)

    return {
        "filename": image_id,
        "packet_path": packet_path.name,
        "height": int(valid.shape[0]),
        "width": int(valid.shape[1]),
        "validity_payload_bytes": (
            valid.size + 7
        ) // 8,
        "packet_bytes": len(packet),
        "packet_sha256": sha256_bytes(packet),
        "source_size_bytes": source_stat.st_size,
        "source_mtime_ns": source_stat.st_mtime_ns,
        "action": "created",
    }


def write_index(
    output_path: Path,
    rows: list[dict[str, Any]],
) -> None:
    fields = [
        "filename",
        "packet_path",
        "height",
        "width",
        "validity_payload_bytes",
        "packet_bytes",
        "packet_sha256",
        "source_size_bytes",
        "source_mtime_ns",
        "action",
    ]

    temporary = output_path.with_name(
        f".{output_path.name}.tmp.{os.getpid()}"
    )

    try:
        with temporary.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as stream:

            writer = csv.DictWriter(
                stream,
                fieldnames=fields,
            )

            writer.writeheader()
            writer.writerows(rows)

        temporary.replace(output_path)

    finally:
        if temporary.exists():
            temporary.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--image-dir",
        type=Path,
        default=PROJECT_ROOT / DEFAULT_IMAGE_DIR,
    )

    parser.add_argument(
        "--manifest",
        type=Path,
        default=PROJECT_ROOT / DEFAULT_MANIFEST,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / DEFAULT_OUTPUT_DIR,
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Regenerate existing validity packets",
    )

    args = parser.parse_args()

    image_dir = args.image_dir.expanduser().resolve()
    manifest_path = args.manifest.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    filenames = read_manifest(manifest_path)

    rows: list[dict[str, Any]] = []

    print("=" * 65)
    print("HAGS FULL-OBSERVATION VALIDITY METADATA")
    print("=" * 65)
    print(f"Valid observations: {len(filenames)}")
    print(f"Output directory: {output_dir}")

    for index, filename in enumerate(filenames, start=1):

        fits_path = image_dir / filename
        packet_path = output_dir / f"{filename}.arvm"

        if not fits_path.is_file():
            raise FileNotFoundError(
                f"FITS observation not found: {fits_path}"
            )

        result = build_one_packet(
            fits_path,
            packet_path,
            image_id=filename,
            force=args.force,
        )

        rows.append(result)

        print(
            f"[{index:03d}/{len(filenames):03d}] "
            f"{result['action'].upper():6s} "
            f"{filename} | "
            f"{result['height']}x{result['width']} | "
            f"{result['packet_bytes']:,} bytes"
        )

    index_path = output_dir / "manifest.csv"
    write_index(index_path, rows)

    total_bytes = sum(
        int(row["packet_bytes"])
        for row in rows
    )

    created = sum(
        row["action"] == "created"
        for row in rows
    )

    reused = len(rows) - created

    print("=" * 65)
    print("VALIDITY METADATA BUILD COMPLETE")
    print(f"Observations: {len(rows)}")
    print(f"New packets: {created}")
    print(f"Reused packets: {reused}")
    print(f"Total side-channel bytes: {total_bytes:,}")
    print(f"Total side-channel MiB: {total_bytes / (1024 ** 2):.3f}")
    print(f"Packet index: {index_path}")
    print("=" * 65)


if __name__ == "__main__":
    main()
