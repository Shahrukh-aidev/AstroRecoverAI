#!/usr/bin/env python3
"""Estimate training-only asinh normalization candidates for HAGS.

This is a calibration/report step. It DOES NOT modify FITS files and does
not choose/freeze a final normalization parameter automatically.

The sampled robust dispersion is a scale of the pixel-intensity distribution,
not an estimate of astronomical background noise.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = PROJECT_ROOT / "data/processed/HAGS/hags_usable_manifest.csv"
TRAIN_SPLIT_PATH = PROJECT_ROOT / "data/splits/train.txt"
OUTPUT_DIR = PROJECT_ROOT / "reports/normalization"


def read_manifest(path: Path) -> dict[str, dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Manifest not found: {path}")
    with path.open("r", newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        required = {"filename", "status", "actual_bytes", "expected_bytes", "bunit"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Manifest is missing columns: {sorted(missing)}")
        return {row["filename"]: row for row in reader}


def get_training_files(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(f"Training split not found: {path}")
    files = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not files:
        raise ValueError(f"Training split is empty: {path}")
    if len(files) != len(set(files)):
        raise ValueError("Training split contains duplicate filenames.")
    return files


def collect_training_sample(
    filenames: list[str],
    manifest: dict[str, dict[str, str]],
    image_dir: Path,
    stride: int,
    seed: int,
) -> tuple[np.ndarray, list[dict[str, Any]], list[str]]:
    rng = np.random.default_rng(seed)
    samples: list[np.ndarray] = []
    per_image: list[dict[str, Any]] = []
    units: list[str] = []

    for index, filename in enumerate(filenames, start=1):
        row = manifest.get(filename)
        if row is None:
            raise ValueError(f"Training image missing from manifest: {filename}")
        if row["status"].strip().upper() != "VALID":
            raise ValueError(f"Training image is not marked VALID in manifest: {filename}")

        image_path = image_dir / filename
        if not image_path.is_file():
            raise FileNotFoundError(f"Training FITS file missing: {image_path}")

        expected = int(row["expected_bytes"])
        actual = image_path.stat().st_size
        if actual != expected:
            raise ValueError(
                f"File size changed for {filename}: expected {expected}, found {actual}. "
                "Re-run the dataset audit before fitting normalization."
            )

        with fits.open(image_path, memmap=True) as hdul:
            if "SCI" not in hdul or "WHT" not in hdul:
                raise ValueError(f"Missing SCI or WHT extension: {filename}")

            sci = hdul["SCI"].data
            wht = hdul["WHT"].data
            if sci is None or wht is None or sci.shape != wht.shape:
                raise ValueError(f"SCI/WHT data missing or shape mismatch: {filename}")

            bunit = str(hdul["SCI"].header.get("BUNIT", "")).strip()
            units.append(bunit)

            # Use a deterministic, per-image offset before strided sampling so
            # every image is sampled reproducibly without always hitting the
            # same pixel-grid phase.
            row_offset = int(rng.integers(0, stride))
            col_offset = int(rng.integers(0, stride))
            sci_sample = np.asarray(sci[row_offset::stride, col_offset::stride], dtype=np.float32)
            wht_sample = np.asarray(wht[row_offset::stride, col_offset::stride], dtype=np.float32)
            valid = np.isfinite(sci_sample) & np.isfinite(wht_sample) & (wht_sample > 0)
            values = sci_sample[valid]

            if values.size == 0:
                raise ValueError(f"No valid sampled SCI pixels in {filename}")

            # Copy the small sample before the FITS file is closed.
            values = np.asarray(values, dtype=np.float32).copy()
            samples.append(values)
            per_image.append(
                {
                    "filename": filename,
                    "sampled_valid_pixels": int(values.size),
                    "sample_median_electrons_per_s": float(np.median(values)),
                    "sample_negative_fraction": float(np.mean(values < 0)),
                    "sampling_stride": stride,
                    "row_offset": row_offset,
                    "col_offset": col_offset,
                }
            )

        if index % 10 == 0 or index == len(filenames):
            print(f"Sampled {index}/{len(filenames)} training images: {filename}")

    distinct_units = sorted({unit for unit in units if unit})
    if len(distinct_units) != 1:
        raise ValueError(
            f"Expected one consistent non-empty SCI BUNIT across training data; found {distinct_units}"
        )

    return np.concatenate(samples), per_image, distinct_units


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fit training-only asinh scale candidates and write a diagnostic report."
    )
    parser.add_argument("--stride", type=int, default=16, help="Spatial sampling stride (default: 16).")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic sampling seed (default: 42).")
    parser.add_argument("--image-dir", type=Path, default=PROJECT_ROOT / "data/raw/HAGS/images")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--train-split", type=Path, default=TRAIN_SPLIT_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    if args.stride < 1:
        parser.error("--stride must be at least 1")

    try:
        manifest = read_manifest(args.manifest)
        train_files = get_training_files(args.train_split)
        print(f"Fitting from TRAIN split only: {len(train_files)} images")
        print(f"Sampling every {args.stride} pixels with deterministic per-image offsets")

        values, per_image, units = collect_training_sample(
            train_files, manifest, args.image_dir, args.stride, args.seed
        )

        median = float(np.median(values))
        mad = float(np.median(np.abs(values - median)))
        robust_dispersion = float(1.4826 * mad)
        if not np.isfinite(robust_dispersion) or robust_dispersion <= 0:
            raise ValueError(f"Invalid robust pixel dispersion: {robust_dispersion}")

        # These are candidate scales for review, not an automatically selected
        # production setting. The dispersion is not a background-noise sigma.
        candidates = {
            "half_robust_dispersion": robust_dispersion / 2.0,
            "robust_dispersion": robust_dispersion,
            "twice_robust_dispersion": robust_dispersion * 2.0,
        }

        raw_percentiles = np.percentile(values, [0.1, 1, 5, 25, 50, 75, 95, 99, 99.9, 99.99])
        raw_stats = {
            "sample_count": int(values.size),
            "median_electrons_per_s": median,
            "mad_about_median_electrons_per_s": mad,
            "robust_pixel_dispersion_mad_electrons_per_s": robust_dispersion,
            "negative_fraction": float(np.mean(values < 0)),
            "percentiles": {
                label: float(value)
                for label, value in zip(
                    ["p0.1", "p1", "p5", "p25", "p50", "p75", "p95", "p99", "p99.9", "p99.99"],
                    raw_percentiles,
                )
            },
        }

        transformed_stats: dict[str, Any] = {}
        for name, a in candidates.items():
            transformed = np.arcsinh(values / a)
            q = np.percentile(transformed, [0.1, 1, 50, 99, 99.9, 99.99])
            transformed_stats[name] = {
                "a_electrons_per_s": float(a),
                "transformed_percentiles": {
                    label: float(value)
                    for label, value in zip(
                        ["p0.1", "p1", "p50", "p99", "p99.9", "p99.99"], q
                    )
                },
                "negative_fraction": float(np.mean(transformed < 0)),
            }

        report = {
            "purpose": "Exploratory asinh normalization calibration; no final scale selected.",
            "fit_scope": "Training split only. Validation and test images were not read.",
            "training_image_count": len(train_files),
            "training_files": train_files,
            "sampling": {
                "method": "deterministic per-image spatial grid with seeded row/column offsets",
                "stride": args.stride,
                "seed": args.seed,
                "validity_rule": "finite SCI AND finite WHT AND WHT > 0",
            },
            "science_unit": units[0],
            "raw_training_sample_statistics": raw_stats,
            "scale_definition": "a_base = 1.4826 * median(abs(sample - median(sample))) on sampled valid TRAIN SCI pixels",
            "interpretation_warning": "This robust pixel-intensity dispersion describes the sampled image-value distribution. It is NOT an estimate of background noise or detector noise.",
            "asinh_candidates": transformed_stats,
            "selected_a": None,
            "per_image_sampling_summary": per_image,
        }

        args.output_dir.mkdir(parents=True, exist_ok=True)
        json_path = args.output_dir / "asinh_candidate_report.json"
        png_path = args.output_dir / "asinh_candidate_histograms.png"
        json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

        # Diagnostic plots use training samples only. Clip display range for
        # readability; all samples remain in the stored statistics.
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
        lo, hi = np.percentile(values, [0.5, 99.5])
        display_values = values[(values >= lo) & (values <= hi)]
        axes[0].hist(display_values, bins=180, density=True, histtype="step")
        axes[0].set_title("Training SCI sample (display clipped to p0.5-p99.5)")
        axes[0].set_xlabel(f"SCI intensity ({units[0]})")
        axes[0].set_ylabel("Density")
        axes[0].grid(alpha=0.25)

        for name, a in candidates.items():
            transformed = np.arcsinh(display_values / a)
            axes[1].hist(transformed, bins=180, density=True, histtype="step", label=f"{name}: a={a:.5g}")
        axes[1].set_title("Asinh candidate distributions (training only)")
        axes[1].set_xlabel("asinh(SCI / a)")
        axes[1].set_ylabel("Density")
        axes[1].legend(fontsize=8)
        axes[1].grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(png_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

        print("\n=== ASINH CALIBRATION REPORT ===")
        print(f"Training images: {len(train_files)}")
        print(f"Sampled valid SCI pixels: {values.size:,}")
        print(f"SCI unit: {units[0]}")
        print(f"Training sample median: {median:.8g}")
        print(f"Robust pixel dispersion (NOT background noise): {robust_dispersion:.8g}")
        for name, a in candidates.items():
            print(f"  {name}: a={a:.8g}")
        print("\nNo final normalization scale was selected or applied.")
        print(f"JSON report: {json_path.relative_to(PROJECT_ROOT)}")
        print(f"Plot:        {png_path.relative_to(PROJECT_ROOT)}")
        return 0

    except Exception as exc:  # Keep failures readable for a CLI research script.
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
