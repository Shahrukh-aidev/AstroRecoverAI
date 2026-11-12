#!/usr/bin/env python3
"""Characterize valid HAGS FITS images using the frozen grouped splits.

This script is descriptive only: it does NOT alter raw FITS files, split files,
normalization parameters, or training data. SCI/WHT arrays are scanned in row
blocks so the full image collection is never loaded into RAM at once.

Outputs (under data/processed/HAGS/):
  - hags_intensity_statistics.csv: one row per image
  - hags_intensity_summary.json: pooled sample statistics by split
  - hags_intensity_histograms.png: sampled SCI distributions by split
  - hags_valid_fraction.png: per-image valid-pixel fractions by split

Important: the reported MAD is a robust dispersion of sampled pixel
intensities, NOT a background-noise estimate.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits

ROOT = Path(__file__).resolve().parents[1]
IMAGE_DIR = ROOT / "data/raw/HAGS/images"
PROCESSED_DIR = ROOT / "data/processed/HAGS"
USABLE_MANIFEST = PROCESSED_DIR / "hags_usable_manifest.csv"
GROUP_MANIFEST = PROCESSED_DIR / "hags_group_manifest.csv"
METADATA_PATH = PROCESSED_DIR / "hags_field_metadata.csv"
OUT_CSV = PROCESSED_DIR / "hags_intensity_statistics.csv"
OUT_JSON = PROCESSED_DIR / "hags_intensity_summary.json"
OUT_HIST = PROCESSED_DIR / "hags_intensity_histograms.png"
OUT_VALID = PROCESSED_DIR / "hags_valid_fraction.png"

BLOCK_ROWS = 256
SAMPLE_STRIDE = 16  # deterministic spatial sample: every 16th row and column
PERCENTILES = [0.1, 1, 5, 25, 50, 75, 95, 99, 99.9]


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path}")
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def table_unique_values(hdul: fits.HDUList, column_name: str) -> list[str]:
    """Return unique non-empty values from HDRTAB column if available."""
    if "HDRTAB" not in hdul:
        return []
    table = hdul["HDRTAB"].data
    if table is None or table.names is None:
        return []
    column_lookup = {name.upper(): name for name in table.names}
    actual_name = column_lookup.get(column_name.upper())
    if actual_name is None:
        return []
    values: set[str] = set()
    for value in table[actual_name]:
        if isinstance(value, bytes):
            value = value.decode("utf-8", errors="replace")
        text = str(value).strip()
        if text and text not in {"N/A", "None"}:
            values.add(text)
    return sorted(values)


def header_value(hdul: fits.HDUList, key: str, default: str = "") -> str:
    for hdu_name in ("PRIMARY", "SCI"):
        try:
            value = hdul[hdu_name].header.get(key)
        except (KeyError, IndexError):
            value = None
        if value not in (None, ""):
            return str(value).strip()
    return default


def load_split_assignments(valid_rows: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    group_rows = read_csv(GROUP_MANIFEST)
    expected = {row["filename"] for row in valid_rows}
    assignments: dict[str, dict[str, str]] = {}

    for row in group_rows:
        filename = row.get("filename", "")
        if not filename:
            raise ValueError("Group manifest contains an empty filename.")
        if filename in assignments:
            raise ValueError(f"Duplicate filename in group manifest: {filename}")
        split = row.get("split", "").strip().lower()
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Invalid split for {filename}: {split!r}")
        if not row.get("group_id"):
            raise ValueError(f"Missing group_id for {filename}")
        assignments[filename] = {
            "split": split,
            "group_id": row["group_id"],
            "target": row.get("target", ""),
        }

    if set(assignments) != expected:
        missing = sorted(expected - set(assignments))[:10]
        extra = sorted(set(assignments) - expected)[:10]
        raise ValueError(
            "Group manifest does not match VALID manifest. "
            f"Missing examples={missing}; extra examples={extra}"
        )

    group_splits: dict[str, set[str]] = defaultdict(set)
    for filename, item in assignments.items():
        group_splits[item["group_id"]].add(item["split"])
    leakage = {g: s for g, s in group_splits.items() if len(s) > 1}
    if leakage:
        raise ValueError(f"Group leakage detected: {leakage}")
    return assignments


def summarize_samples(values: np.ndarray) -> dict[str, float | int]:
    if values.size == 0:
        return {"sample_count": 0}
    q = np.percentile(values, PERCENTILES)
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    result: dict[str, float | int] = {"sample_count": int(values.size)}
    for percentile, value in zip(PERCENTILES, q):
        label = str(percentile).replace(".", "p")
        result[f"p{label}"] = float(value)
    result["negative_fraction"] = float(np.mean(values < 0))
    result["exact_zero_fraction"] = float(np.mean(values == 0))
    result["robust_pixel_dispersion_mad"] = float(1.4826 * mad)
    return result


def scan_image(path: Path) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Scan SCI/WHT in blocks; return image stats and sampled SCI/WHT values."""
    sci_samples: list[np.ndarray] = []
    wht_samples: list[np.ndarray] = []
    total = finite_sci_count = finite_both_count = valid_count = wht_positive_count = 0
    total_zero_sci = 0

    with fits.open(path, memmap=True, mode="readonly", lazy_load_hdus=False) as hdul:
        if not all(name in hdul for name in ("SCI", "WHT", "CTX", "HDRTAB")):
            raise ValueError("Required SCI/WHT/CTX/HDRTAB extension missing")

        sci_hdu = hdul["SCI"]
        wht_hdu = hdul["WHT"]
        sci_shape = tuple(int(x) for x in sci_hdu.data.shape)
        wht_shape = tuple(int(x) for x in wht_hdu.data.shape)
        if len(sci_shape) != 2 or sci_shape != wht_shape:
            raise ValueError(f"SCI/WHT shape mismatch: SCI={sci_shape}, WHT={wht_shape}")

        ny, nx = sci_shape
        for y0 in range(0, ny, BLOCK_ROWS):
            y1 = min(y0 + BLOCK_ROWS, ny)
            sci_block = np.asarray(sci_hdu.data[y0:y1, :], dtype=np.float32)
            wht_block = np.asarray(wht_hdu.data[y0:y1, :], dtype=np.float32)

            finite_sci = np.isfinite(sci_block)
            finite_wht = np.isfinite(wht_block)
            valid = finite_sci & finite_wht & (wht_block > 0)
            block_total = int(sci_block.size)

            total += block_total
            finite_sci_count += int(finite_sci.sum())
            finite_both_count += int((finite_sci & finite_wht).sum())
            valid_count += int(valid.sum())
            wht_positive_count += int((finite_wht & (wht_block > 0)).sum())
            total_zero_sci += int((finite_sci & (sci_block == 0)).sum())

            # Maintain a global, deterministic spatial sampling grid across blocks.
            first_global_row = y0 + ((-y0) % SAMPLE_STRIDE)
            if first_global_row < y1:
                local_rows = np.arange(first_global_row - y0, y1 - y0, SAMPLE_STRIDE)
                sci_grid = sci_block[local_rows, ::SAMPLE_STRIDE]
                wht_grid = wht_block[local_rows, ::SAMPLE_STRIDE]
                valid_grid = (
                    np.isfinite(sci_grid)
                    & np.isfinite(wht_grid)
                    & (wht_grid > 0)
                )
                if np.any(valid_grid):
                    sci_samples.append(sci_grid[valid_grid].astype(np.float32, copy=False))
                    wht_samples.append(wht_grid[valid_grid].astype(np.float32, copy=False))

        sci_sample = np.concatenate(sci_samples) if sci_samples else np.array([], dtype=np.float32)
        wht_sample = np.concatenate(wht_samples) if wht_samples else np.array([], dtype=np.float32)

        sci_header = sci_hdu.header
        wht_header = wht_hdu.header
        filter1 = table_unique_values(hdul, "FILTER1")
        filter2 = table_unique_values(hdul, "FILTER2")
        row: dict[str, Any] = {
            "filename": path.name,
            "shape": f"{ny}x{nx}",
            "sci_dtype": str(sci_hdu.data.dtype),
            "wht_dtype": str(wht_hdu.data.dtype),
            "bunit": str(sci_header.get("BUNIT", "")),
            "instrument": header_value(hdul, "INSTRUME"),
            "detector": header_value(hdul, "DETECTOR"),
            "filter1": ";".join(filter1),
            "filter2": ";".join(filter2),
            "target": header_value(hdul, "TARGNAME"),
            "proposid": header_value(hdul, "PROPOSID"),
            "date_obs": header_value(hdul, "DATE-OBS"),
            "total_pixels": total,
            "finite_sci_fraction": finite_sci_count / total if total else 0.0,
            "finite_sci_wht_fraction": finite_both_count / total if total else 0.0,
            "valid_weight_fraction": valid_count / total if total else 0.0,
            "positive_wht_fraction": wht_positive_count / total if total else 0.0,
            "exact_zero_sci_fraction_all_pixels": total_zero_sci / total if total else 0.0,
            "sample_stride": SAMPLE_STRIDE,
            "valid_sample_count": int(sci_sample.size),
        }

    sci_summary = summarize_samples(sci_sample)
    wht_summary = summarize_samples(wht_sample)
    for key, value in sci_summary.items():
        if key != "sample_count":
            row[f"sci_{key}"] = value
    row["sci_sample_count"] = sci_summary.get("sample_count", 0)
    for key, value in wht_summary.items():
        if key != "sample_count":
            row[f"wht_{key}"] = value
    row["wht_sample_count"] = wht_summary.get("sample_count", 0)
    return row, sci_sample, wht_sample


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise RuntimeError("No statistics were generated; refusing to write an empty CSV.")
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    manifest_rows = read_csv(USABLE_MANIFEST)
    valid_rows = [r for r in manifest_rows if r.get("status", "").upper() == "VALID"]
    if not valid_rows:
        raise RuntimeError("No VALID images found in usable manifest.")
    assignments = load_split_assignments(valid_rows)

    by_split_samples: dict[str, list[np.ndarray]] = {s: [] for s in ("train", "val", "test")}
    by_split_wht: dict[str, list[np.ndarray]] = {s: [] for s in ("train", "val", "test")}
    stats_rows: list[dict[str, Any]] = []
    split_valid_fractions: dict[str, list[float]] = {s: [] for s in ("train", "val", "test")}

    print(f"Analyzing {len(valid_rows)} VALID FITS images using frozen splits...")
    for index, manifest_row in enumerate(valid_rows, start=1):
        filename = manifest_row["filename"]
        split_info = assignments[filename]
        path = IMAGE_DIR / filename
        if not path.is_file():
            raise FileNotFoundError(f"Manifest image missing from disk: {path}")
        expected = int(manifest_row["expected_bytes"])
        actual = path.stat().st_size
        if actual != expected:
            raise ValueError(
                f"File size changed since validation: {filename}: "
                f"actual={actual}, expected={expected}. Re-run validate_hags.py."
            )

        row, sci_sample, wht_sample = scan_image(path)
        row["split"] = split_info["split"]
        row["group_id"] = split_info["group_id"]
        stats_rows.append(row)
        by_split_samples[split_info["split"]].append(sci_sample)
        by_split_wht[split_info["split"]].append(wht_sample)
        split_valid_fractions[split_info["split"]].append(row["valid_weight_fraction"])

        if index % 10 == 0 or index == len(valid_rows):
            print(f"  Analyzed {index}/{len(valid_rows)}: {filename}")

    write_csv(OUT_CSV, stats_rows)

    summary: dict[str, Any] = {
        "description": "Descriptive HAGS SCI/WHT analysis using deterministic spatial samples.",
        "valid_image_count": len(stats_rows),
        "sample_stride": SAMPLE_STRIDE,
        "block_rows": BLOCK_ROWS,
        "mad_note": "robust_pixel_dispersion_mad is a dispersion of sampled image intensities, not an estimate of background noise.",
        "split_counts": {},
        "filter1_values": dict(Counter(row["filter1"] for row in stats_rows)),
        "filter2_values": dict(Counter(row["filter2"] for row in stats_rows)),
        "bunit_values": dict(Counter(row["bunit"] for row in stats_rows)),
    }

    pooled_for_plot: dict[str, np.ndarray] = {}
    for split_name in ("train", "val", "test"):
        sci_parts = by_split_samples[split_name]
        wht_parts = by_split_wht[split_name]
        pooled_sci = np.concatenate(sci_parts) if sci_parts else np.array([], dtype=np.float32)
        pooled_wht = np.concatenate(wht_parts) if wht_parts else np.array([], dtype=np.float32)
        pooled_for_plot[split_name] = pooled_sci
        summary["split_counts"][split_name] = {
            "image_count": sum(1 for row in stats_rows if row["split"] == split_name),
            "group_count": len({row["group_id"] for row in stats_rows if row["split"] == split_name}),
            "median_valid_weight_fraction_per_image": float(np.median(split_valid_fractions[split_name])) if split_valid_fractions[split_name] else None,
            "min_valid_weight_fraction_per_image": float(np.min(split_valid_fractions[split_name])) if split_valid_fractions[split_name] else None,
            "max_valid_weight_fraction_per_image": float(np.max(split_valid_fractions[split_name])) if split_valid_fractions[split_name] else None,
            "pooled_sci_sample_statistics": summarize_samples(pooled_sci),
            "pooled_wht_sample_statistics": summarize_samples(pooled_wht),
        }

    with OUT_JSON.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, allow_nan=False)
        handle.write("\n")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        nonempty = [v for v in pooled_for_plot.values() if v.size]
        all_sample = np.concatenate(nonempty) if nonempty else np.array([], dtype=np.float32)
        if all_sample.size:
            lo, hi = np.percentile(all_sample, [0.5, 99.5])
            if not np.isfinite(lo) or not np.isfinite(hi) or lo >= hi:
                lo, hi = float(np.min(all_sample)), float(np.max(all_sample))
            fig, ax = plt.subplots(figsize=(10, 6))
            for split_name in ("train", "val", "test"):
                values = pooled_for_plot[split_name]
                if values.size:
                    ax.hist(values, bins=220, range=(lo, hi), density=True,
                            histtype="step", linewidth=1.5, label=split_name)
            ax.set_xlabel("SCI intensity (ELECTRONS/S; clipped to pooled 0.5th–99.5th percentiles)")
            ax.set_ylabel("Density")
            ax.set_title("HAGS sampled SCI intensity distributions by split")
            ax.legend()
            ax.grid(True, alpha=0.25)
            fig.tight_layout()
            fig.savefig(OUT_HIST, dpi=150)
            plt.close(fig)

        fig, ax = plt.subplots(figsize=(8, 5))
        vals = [split_valid_fractions[s] for s in ("train", "val", "test")]
        ax.boxplot(vals, tick_labels=["train", "val", "test"])
        ax.set_ylabel("Valid pixel fraction (finite SCI and finite WHT > 0)")
        ax.set_title("Per-image observational validity by split")
        ax.grid(True, axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(OUT_VALID, dpi=150)
        plt.close(fig)
        plots_status = "written"
    except ImportError:
        plots_status = "not written: matplotlib is not installed"

    print("\n=== HAGS INTENSITY ANALYSIS SUMMARY ===")
    print("Images analyzed:", len(stats_rows))
    for split_name in ("train", "val", "test"):
        item = summary["split_counts"][split_name]
        sci_stats = item["pooled_sci_sample_statistics"]
        print(
            f"{split_name.upper():5}: images={item['image_count']}, "
            f"groups={item['group_count']}, "
            f"valid_fraction_median={item['median_valid_weight_fraction_per_image']:.6f}, "
            f"SCI_sample_median={sci_stats.get('p50', float('nan')):.6g}, "
            f"SCI_sample_p99={sci_stats.get('p99', float('nan')):.6g}"
        )
    print("\nReports:")
    print(" ", OUT_CSV.relative_to(ROOT))
    print(" ", OUT_JSON.relative_to(ROOT))
    if plots_status == "written":
        print(" ", OUT_HIST.relative_to(ROOT))
        print(" ", OUT_VALID.relative_to(ROOT))
    else:
        print(" ", plots_status)
    print("\nAnalysis is descriptive only. No normalization parameters were fitted.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
