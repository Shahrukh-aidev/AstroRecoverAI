#!/usr/bin/env python3
"""Audit HAGS F606W DRZ files against the MAST inventory and FITS structure.

The script does not modify or delete raw FITS files. It scans SCI/WHT in row
blocks to keep memory usage manageable on low-RAM machines.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from astropy.io import fits

ROOT = Path("data/raw/HAGS")
IMAGE_DIR = ROOT / "images"
INVENTORY = ROOT / "hags_images_inventory.csv"
OUT_DIR = Path("data/processed/HAGS")
BLOCK_ROWS = 256
REQUIRED_EXTENSIONS = {"SCI", "WHT", "CTX", "HDRTAB"}


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    if not INVENTORY.is_file():
        raise FileNotFoundError(f"Inventory not found: {INVENTORY}")

    with INVENTORY.open("r", newline="", encoding="utf-8") as handle:
        inventory = list(csv.DictReader(handle))

    image_rows = [
        row for row in inventory
        if (row.get("productFilename") or "").lower().endswith("_f606w_v1_drz.fits")
    ]

    if not image_rows:
        raise RuntimeError("No HAGS F606W DRZ images found in the inventory.")

    audit: list[dict] = []
    usable: list[dict] = []
    counts = {
        "inventory_images": len(image_rows),
        "missing": 0,
        "partial": 0,
        "oversized": 0,
        "fits_error": 0,
        "valid": 0,
    }

    for index, row in enumerate(image_rows, start=1):
        filename = Path(row["productFilename"]).name
        expected = int(row["size"])
        path = IMAGE_DIR / filename
        actual = path.stat().st_size if path.exists() else 0
        result = {
            "filename": filename,
            "data_uri": row.get("dataURI", ""),
            "expected_bytes": expected,
            "actual_bytes": actual,
            "status": "",
            "shape": "",
            "dtype": "",
            "bunit": "",
            "instrument": "",
            "detector": "",
            "filter": "",
            "target": "",
            "finite_fraction": "",
            "valid_weight_fraction": "",
            "error": "",
        }

        if not path.exists():
            result["status"] = "MISSING"
            counts["missing"] += 1
            audit.append(result)
            continue
        if actual < expected:
            result["status"] = "PARTIAL"
            counts["partial"] += 1
            audit.append(result)
            continue
        if actual > expected:
            result["status"] = "OVERSIZED"
            counts["oversized"] += 1
            audit.append(result)
            continue

        try:
            with fits.open(path, mode="readonly", memmap=True) as hdul:
                names = {hdu.name.upper() for hdu in hdul}
                missing_extensions = REQUIRED_EXTENSIONS - names
                if missing_extensions:
                    raise ValueError(
                        "Missing FITS extensions: " + ", ".join(sorted(missing_extensions))
                    )

                sci_hdu = hdul["SCI"]
                wht_hdu = hdul["WHT"]
                ctx_hdu = hdul["CTX"]
                hdrtab_hdu = hdul["HDRTAB"]
                sci = sci_hdu.data
                wht = wht_hdu.data

                if sci is None or wht is None or ctx_hdu.data is None or hdrtab_hdu.data is None:
                    raise ValueError("One or more expected FITS extensions have no data")
                if sci.ndim != 2:
                    raise ValueError(f"SCI is not 2D: shape={sci.shape}")
                if sci.shape != wht.shape or sci.shape != ctx_hdu.shape:
                    raise ValueError(
                        f"Extension shape mismatch: SCI={sci.shape}, WHT={wht.shape}, CTX={ctx_hdu.shape}"
                    )

                total_pixels = 0
                finite_pixels = 0
                valid_pixels = 0
                for y0 in range(0, sci.shape[0], BLOCK_ROWS):
                    y1 = min(y0 + BLOCK_ROWS, sci.shape[0])
                    sci_block = np.asarray(sci[y0:y1, :])
                    wht_block = np.asarray(wht[y0:y1, :])
                    finite = np.isfinite(sci_block)
                    valid = finite & np.isfinite(wht_block) & (wht_block > 0)
                    total_pixels += sci_block.size
                    finite_pixels += int(np.count_nonzero(finite))
                    valid_pixels += int(np.count_nonzero(valid))

                primary = hdul[0].header
                sci_header = sci_hdu.header
                result.update({
                    "status": "VALID",
                    "shape": f"{sci.shape[0]}x{sci.shape[1]}",
                    "dtype": str(sci.dtype),
                    "bunit": str(sci_header.get("BUNIT", "")),
                    "instrument": str(primary.get("INSTRUME", sci_header.get("INSTRUME", ""))),
                    "detector": str(primary.get("DETECTOR", sci_header.get("DETECTOR", ""))),
                    "filter": str(primary.get("FILTER", sci_header.get("FILTER", ""))),
                    "target": str(primary.get("TARGNAME", sci_header.get("TARGNAME", ""))),
                    "finite_fraction": round(finite_pixels / total_pixels, 6),
                    "valid_weight_fraction": round(valid_pixels / total_pixels, 6),
                })
                counts["valid"] += 1
                usable.append(result.copy())

        except Exception as exc:  # record the file-specific problem and keep auditing
            result["status"] = "FITS_ERROR"
            result["error"] = f"{type(exc).__name__}: {exc}"
            counts["fits_error"] += 1

        audit.append(result)
        print(f"[{index}/{len(image_rows)}] {result['status']}: {filename}", flush=True)

    fields = [
        "filename", "data_uri", "expected_bytes", "actual_bytes", "status",
        "shape", "dtype", "bunit", "instrument", "detector", "filter",
        "target", "finite_fraction", "valid_weight_fraction", "error",
    ]
    write_csv(OUT_DIR / "hags_full_audit.csv", audit, fields)
    write_csv(OUT_DIR / "hags_usable_manifest.csv", usable, fields)

    summary = {
        **counts,
        "audit_csv": str(OUT_DIR / "hags_full_audit.csv"),
        "usable_manifest_csv": str(OUT_DIR / "hags_usable_manifest.csv"),
        "note": "VALID means exact inventory size, expected extensions, matching image shapes, and successful block-wise SCI/WHT reads. It is not a checksum-based provenance guarantee.",
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "hags_audit_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    print("\n=== HAGS AUDIT SUMMARY ===")
    for key, value in counts.items():
        print(f"{key}: {value}")
    print(f"\nReports written under: {OUT_DIR}")
    return 0 if counts["fits_error"] == 0 and counts["oversized"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
