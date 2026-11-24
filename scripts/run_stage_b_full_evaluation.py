#!/usr/bin/env python
"""Coverage-aware, observation-independent Stage B photometry for the frozen HAGS test split.

Each observation gets its own original-image background model, Gaussian-filtered
reference detection image, segmentation map, SourceCatalog, and fixed Kron geometry.
Those reference definitions are then used unchanged for damaged, U-Net, NAFNet,
and Restormer products for that same observation.

The runner is incremental and resumable: each observation is written to a temporary
folder and atomically promoted only after all validation and measurements succeed.
It does not train models or modify Stage A FITS products.

Scientific limitations:
- SCI fluxes are in ELECTRONS/S and measurements are not aperture-corrected totals.
- WHT is used only in the validity rule finite(SCI) & finite(WHT) & (WHT > 0).
- No photometric uncertainties or S/N values are calculated.
- Damaged flux is the raw measured sum over received pixels; it is never divided
  by coverage.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import shutil
import sys
import traceback
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from astropy.convolution import Gaussian2DKernel, convolve
from astropy.io import fits
from astropy.stats import SigmaClip
from astropy.table import Table
from astropy.wcs import WCS
from photutils.background import Background2D, MedianBackground
from photutils.segmentation import SegmentationImage, SourceCatalog, SourceFinder

ROOT = Path(__file__).resolve().parents[1]

# Frozen Stage B reference-detection protocol, matching the one-observation pilot.
BACKGROUND_BOX = (64, 64)
BACKGROUND_FILTER = (3, 3)
BACKGROUND_EXCLUDE_PERCENTILE = 30.0
SIGMA_CLIP = 3.0
SIGMA_CLIP_MAXITERS = 10
GAUSSIAN_SIGMA_PIX = 1.0
GAUSSIAN_SIZE = 5
DETECTION_THRESHOLD_RMS = 3.0
DETECTION_NPIXELS = 10
DEBLEND = True
DEBLEND_NLEVELS = 32
DEBLEND_CONTRAST = 0.001
KRON_PARAMS = (2.5, 1.4, 0.0)
MODELS = ("unet", "nafnet", "restormer")
PILOT_STEM = "hlsp_hags_hst_acs_arp-madore0135-650_f606w_v1_drz"
CONDITIONS = ("damaged", "unet", "nafnet", "restormer")
MEASURES = ("segment", "kron")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("reports/stage_b_full"))
    parser.add_argument("--only-stem", help="Process just one filename stem, without the .fits suffix.")
    parser.add_argument("--start-index", type=int, default=1, help="1-based inclusive test-split index.")
    parser.add_argument("--end-index", type=int, help="1-based inclusive test-split index.")
    parser.add_argument("--max-observations", type=int, help="Process at most this many observations from the selected range.")
    parser.add_argument("--continue-on-error", action="store_true", help="Record a failed observation and continue.")
    parser.add_argument("--no-save-reference-images", action="store_true", help="Do not save per-observation segmentation/background FITS files.")
    return parser.parse_args()


def native_float32(array: Any) -> np.ndarray:
    return np.ascontiguousarray(array, dtype=np.dtype("=f4"))


def array_values(value: Any, dtype: Any = np.float64) -> np.ndarray:
    if hasattr(value, "value"):
        value = value.value
    return np.asarray(value, dtype=dtype)


def require_file(path: Path, description: str) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"{description} not found: {path}")
    return path


def relative_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path.resolve())


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        x = float(value)
        return x if math.isfinite(x) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if value is None or isinstance(value, (str, int)):
        return value
    return str(value)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(json_safe(payload), indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def read_test_split(path: Path) -> list[str]:
    require_file(path, "Frozen test split")
    names = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not names:
        raise ValueError(f"Test split is empty: {path}")
    if len(names) != len(set(names)):
        raise ValueError("Duplicate filenames found in frozen test split")
    if any(Path(name).name != name or not name.lower().endswith(".fits") for name in names):
        raise ValueError("Test split must contain plain FITS filenames, one per line")
    return names


def model_product_path(stem: str, model: str) -> Path:
    filename = f"{stem}_{model}_recovered.fits"
    candidates = [
        ROOT / "outputs/stage_a" / model / stem / filename,
        ROOT / "outputs/stage_a_remaining24" / model / stem / filename,
    ]
    found = [p for p in candidates if p.is_file() and p.stat().st_size > 0]
    if not found:
        raise FileNotFoundError(f"No {model} Stage A product found for {stem}; checked: {candidates}")
    if len(found) > 1:
        # Prefer the canonical Stage A location, but record the duplicate so it is visible.
        print(f"  WARNING: duplicate {model} products found; using {found[0]}", flush=True)
    return found[0]


def safe_relative_error(measured: float, reference: float) -> float:
    if not np.isfinite(measured) or not np.isfinite(reference) or abs(reference) <= 1e-12:
        return float("nan")
    return 100.0 * (measured - reference) / abs(reference)


def weighted_aperture_coverage(aperture: Any, valid: np.ndarray, received: np.ndarray) -> float:
    """Fractional-area Kron coverage, restricted to valid original-image pixels."""
    if aperture is None:
        return float("nan")
    aper_mask = aperture.to_mask(method="exact")
    overlap = aper_mask.get_overlap_slices(valid.shape)
    if overlap is None or overlap[0] is None:
        return float("nan")
    large_slices, small_slices = overlap
    weights = np.asarray(aper_mask.data[small_slices], dtype=np.float64)
    local_valid = valid[large_slices]
    local_received = received[large_slices]
    denominator = float(np.sum(weights * local_valid, dtype=np.float64))
    if denominator <= 0.0:
        return float("nan")
    numerator = float(np.sum(weights * local_valid * local_received, dtype=np.float64))
    return numerator / denominator


def coverage_bin(value: float) -> str:
    if not np.isfinite(value):
        return "NO_GEOMETRY"
    if value <= 0.0:
        return "ZERO"
    if value >= 1.0 - 1e-10:
        return "FULL"
    return "PARTIAL"


def brightness_bins(flux: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    """Per-field flux quantile bins, not S/N categories."""
    flux = np.asarray(flux, dtype=np.float64)
    labels = np.full(flux.shape, "NONPOSITIVE_OR_INVALID", dtype=object)
    good = np.isfinite(flux) & (flux > 1e-12)
    if not good.any():
        return labels, {"q33": float("nan"), "q67": float("nan")}
    q33, q67 = np.quantile(flux[good], [1.0 / 3.0, 2.0 / 3.0])
    labels[good & (flux <= q33)] = "FAINT"
    labels[good & (flux > q33) & (flux <= q67)] = "MIDDLE"
    labels[good & (flux > q67)] = "BRIGHT"
    return labels, {"q33": float(q33), "q67": float(q67)}


def summarize_errors(reference: Iterable[float], measured: Iterable[float]) -> dict[str, Any]:
    ref = np.asarray(list(reference), dtype=np.float64)
    val = np.asarray(list(measured), dtype=np.float64)
    if ref.shape != val.shape:
        raise ValueError("Reference and measured arrays have different shapes")
    good = np.isfinite(ref) & np.isfinite(val) & (np.abs(ref) > 1e-12)
    missing_measured = np.isfinite(ref) & (np.abs(ref) > 1e-12) & ~np.isfinite(val)
    n_ref = int(np.count_nonzero(np.isfinite(ref) & (np.abs(ref) > 1e-12)))
    if not good.any():
        return {
            "n_reference_valid": n_ref,
            "n_measured_valid": 0,
            "n_missing_measurement": int(missing_measured.sum()),
            "median_signed_error_pct": float("nan"),
            "median_absolute_error_pct": float("nan"),
            "mean_absolute_error_pct": float("nan"),
            "p90_absolute_error_pct": float("nan"),
            "flux_weighted_absolute_error_pct": float("nan"),
            "aggregate_signed_flux_bias_pct": float("nan"),
        }
    delta = val[good] - ref[good]
    errors = 100.0 * delta / np.abs(ref[good])
    denominator = float(np.sum(np.abs(ref[good]), dtype=np.float64))
    return {
        "n_reference_valid": n_ref,
        "n_measured_valid": int(good.sum()),
        "n_missing_measurement": int(missing_measured.sum()),
        "median_signed_error_pct": float(np.median(errors)),
        "median_absolute_error_pct": float(np.median(np.abs(errors))),
        "mean_absolute_error_pct": float(np.mean(np.abs(errors))),
        "p90_absolute_error_pct": float(np.percentile(np.abs(errors), 90)),
        "flux_weighted_absolute_error_pct": float(100.0 * np.sum(np.abs(delta)) / denominator) if denominator else float("nan"),
        "aggregate_signed_flux_bias_pct": float(100.0 * np.sum(delta) / denominator) if denominator else float("nan"),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()), extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def as_float(value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return result


def make_reference_catalog(
    original_sci: np.ndarray,
    valid: np.ndarray,
    background: np.ndarray,
    background_rms: np.ndarray,
    sci_header: fits.Header,
) -> tuple[np.ndarray, SegmentationImage, SourceCatalog, dict[str, Any]]:
    """Build the per-observation reference detections from its original SCI image."""
    residual = np.subtract(original_sci, background, dtype=np.float32)
    residual[~valid] = np.nan
    kernel = Gaussian2DKernel(
        x_stddev=GAUSSIAN_SIGMA_PIX,
        y_stddev=GAUSSIAN_SIGMA_PIX,
        x_size=GAUSSIAN_SIZE,
        y_size=GAUSSIAN_SIZE,
    )
    convolved = convolve(
        residual,
        kernel,
        nan_treatment="interpolate",
        mask=~valid,
        preserve_nan=True,
    ).astype(np.float32, copy=False)
    threshold = np.multiply(background_rms, DETECTION_THRESHOLD_RMS, dtype=np.float32)
    threshold[~valid] = np.inf
    finder = SourceFinder(
        n_pixels=DETECTION_NPIXELS,
        connectivity=8,
        deblend=DEBLEND,
        n_levels=DEBLEND_NLEVELS,
        contrast=DEBLEND_CONTRAST,
        contrast_method=None,
        mode="exponential",
        n_threads=1,
    )
    segmentation_image = finder(convolved, threshold, mask=~valid)
    if segmentation_image is None:
        raise RuntimeError("SourceFinder returned no detections for this observation")
    if not isinstance(segmentation_image, SegmentationImage):
        segmentation_image = SegmentationImage(np.asarray(segmentation_image, dtype=np.int32))
    segmentation = np.ascontiguousarray(segmentation_image.data, dtype=np.int32)
    if segmentation.shape != original_sci.shape:
        raise ValueError("Generated segmentation shape differs from original SCI")
    if not np.any(segmentation > 0):
        raise RuntimeError("Generated segmentation contains no positive source labels")

    reference_catalog = SourceCatalog(
        residual,
        segmentation_image,
        convolved_data=convolved,
        mask=~valid,
        background=background,
        wcs=WCS(sci_header),
        aperture_mask_method="correct",
        kron_params=KRON_PARAMS,
        n_threads=1,
    )
    labels = array_values(reference_catalog.labels, dtype=np.int32)
    positive_labels = np.unique(segmentation[segmentation > 0])
    if not np.array_equal(np.sort(labels), positive_labels):
        raise RuntimeError("SourceCatalog labels do not match generated segmentation labels")

    source_info = {
        "labels": labels,
        "x": array_values(reference_catalog.xcentroid),
        "y": array_values(reference_catalog.ycentroid),
        "area": array_values(reference_catalog.area),
        "semimajor": array_values(reference_catalog.semimajor_axis),
        "semiminor": array_values(reference_catalog.semiminor_axis),
        "orientation": array_values(reference_catalog.orientation),
        "eccentricity": array_values(reference_catalog.eccentricity),
        "flags": array_values(reference_catalog.flags, dtype=np.int32),
        "segment_flux": array_values(reference_catalog.segment_flux),
        "kron_flux": array_values(reference_catalog.kron_flux),
    }
    n = len(labels)
    for key, value in source_info.items():
        if np.asarray(value).shape != (n,):
            raise RuntimeError(f"Reference catalogue property {key} has unexpected shape {np.asarray(value).shape}")
    metadata = {
        "source_count": int(n),
        "positive_segmentation_labels": int(len(positive_labels)),
        "segmentation_assigned_pixels": int(np.count_nonzero(segmentation > 0)),
        "detection": {
            "background_estimator": "Background2D + MedianBackground",
            "background_box_yx": list(BACKGROUND_BOX),
            "background_filter_yx": list(BACKGROUND_FILTER),
            "background_exclude_percentile": BACKGROUND_EXCLUDE_PERCENTILE,
            "sigma_clip_sigma": SIGMA_CLIP,
            "sigma_clip_maxiters": SIGMA_CLIP_MAXITERS,
            "gaussian_sigma_pixels": GAUSSIAN_SIGMA_PIX,
            "gaussian_kernel_size": GAUSSIAN_SIZE,
            "threshold_multiple_of_local_background_rms": DETECTION_THRESHOLD_RMS,
            "minimum_connected_pixels": DETECTION_NPIXELS,
            "connectivity": 8,
            "deblend": DEBLEND,
            "deblend_nlevels": DEBLEND_NLEVELS,
            "deblend_contrast": DEBLEND_CONTRAST,
            "deblend_contrast_method": "basin_default",
            "deblend_mode": "exponential",
            "source_finder_threads": 1,
            "source_catalog_kron_params": list(KRON_PARAMS),
            "aperture_mask_method": "correct",
        },
    }
    return segmentation, segmentation_image, reference_catalog, {**metadata, **source_info}


def validate_against_saved_pilot(
    stem: str,
    segmentation: np.ndarray,
    info: dict[str, Any],
    median_background: float,
    median_background_rms: float,
) -> dict[str, Any]:
    """For the first pilot field, prove the generalized detector reproduces the frozen pilot."""
    if stem != PILOT_STEM:
        return {"applicable": False, "reason": "not_the_original_pilot_observation"}

    pilot_dir = ROOT / "reports/stage_b_pilot"
    seg_path = require_file(pilot_dir / "reference_segmentation.fits", "Saved pilot segmentation")
    cat_path = require_file(pilot_dir / "reference_sources.ecsv", "Saved pilot reference catalogue")
    metadata_path = require_file(pilot_dir / "detection_metadata.json", "Saved pilot detection metadata")

    with fits.open(seg_path, memmap=True) as hdul:
        saved_seg = next(hdu.data for hdu in hdul if hdu.data is not None)
        saved_seg = np.asarray(saved_seg, dtype=np.int32)
    if saved_seg.shape != segmentation.shape:
        raise RuntimeError("Generated pilot segmentation shape differs from saved pilot segmentation")
    segmentation_exact = bool(np.array_equal(segmentation, saved_seg))
    if not segmentation_exact:
        different = int(np.count_nonzero(segmentation != saved_seg))
        raise RuntimeError(
            "Generated pilot segmentation does not exactly reproduce the frozen pilot "
            f"({different:,} differing pixels). Do not process the remaining fields until "
            "the source-detection implementation is reconciled with build_stage_b_reference_catalog.py."
        )

    saved_catalogue = Table.read(cat_path, format="ascii.ecsv")
    saved_labels = np.asarray(saved_catalogue["label"], dtype=np.int32)
    generated_labels = np.asarray(info["labels"], dtype=np.int32)
    if not np.array_equal(saved_labels, generated_labels):
        raise RuntimeError("Generated pilot source-label order differs from saved pilot ECSV")
    segment_match = bool(np.allclose(
        info["segment_flux"], np.asarray(saved_catalogue["segment_flux"], dtype=np.float64),
        rtol=5e-4, atol=1e-4, equal_nan=True,
    ))
    kron_match = bool(np.allclose(
        info["kron_flux"], np.asarray(saved_catalogue["kron_flux"], dtype=np.float64),
        rtol=5e-4, atol=1e-4, equal_nan=True,
    ))
    if not segment_match or not kron_match:
        raise RuntimeError(
            "Generated pilot reference fluxes do not reproduce the saved pilot catalogue "
            f"(segment_match={segment_match}, kron_match={kron_match}). Stop before full evaluation."
        )

    saved_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    expected_bkg = float(saved_metadata["background"]["median_background_electrons_per_s_per_pixel"])
    expected_rms = float(saved_metadata["background"]["median_background_rms_electrons_per_s_per_pixel"])
    background_match = bool(np.isclose(median_background, expected_bkg, rtol=1e-5, atol=1e-7))
    rms_match = bool(np.isclose(median_background_rms, expected_rms, rtol=1e-5, atol=1e-7))
    if not background_match or not rms_match:
        raise RuntimeError(
            "Generated pilot background statistics differ from saved pilot metadata "
            f"(background_match={background_match}, rms_match={rms_match})."
        )
    return {
        "applicable": True,
        "segmentation_exact_match": segmentation_exact,
        "saved_catalogue_labels_match": True,
        "segment_flux_matches_saved_catalogue": segment_match,
        "kron_flux_matches_saved_catalogue": kron_match,
        "median_background_matches_saved_metadata": background_match,
        "median_background_rms_matches_saved_metadata": rms_match,
        "tolerances": {"rtol": 5e-4, "atol": 1e-4},
    }


def create_reference_table(info: dict[str, Any], source_coverage: np.ndarray, kron_coverage: np.ndarray) -> Table:
    return Table({
        "label": info["labels"],
        "x_centroid": info["x"],
        "y_centroid": info["y"],
        "area": info["area"],
        "semimajor_axis": info["semimajor"],
        "semiminor_axis": info["semiminor"],
        "orientation": info["orientation"],
        "eccentricity": info["eccentricity"],
        "flags": info["flags"],
        "segment_flux": info["segment_flux"],
        "kron_flux": info["kron_flux"],
        "segment_coverage_received_fraction": source_coverage,
        "kron_geometric_coverage_received_fraction": kron_coverage,
    })


def measure_image(
    image: np.ndarray,
    valid: np.ndarray,
    background: np.ndarray,
    segmentation_image: SegmentationImage,
    reference_catalog: SourceCatalog,
) -> tuple[np.ndarray, np.ndarray]:
    background_subtracted = np.subtract(image, background, dtype=np.float32)
    data_mask = (~valid) | (~np.isfinite(background_subtracted))
    background_subtracted[data_mask] = np.nan
    image_catalog = SourceCatalog(
        np.ascontiguousarray(background_subtracted, dtype=np.float32),
        segmentation_image,
        mask=data_mask,
        background=background,
        detection_catalog=reference_catalog,
        n_threads=1,
    )
    segment_flux = array_values(image_catalog.segment_flux)
    kron_flux = array_values(image_catalog.kron_flux)
    image_catalog.release_cache()
    del image_catalog, background_subtracted, data_mask
    return segment_flux, kron_flux


def build_source_rows(
    stem: str,
    info: dict[str, Any],
    area_by_label: np.ndarray,
    source_coverage: np.ndarray,
    kron_coverage: np.ndarray,
    measurements: dict[str, dict[str, np.ndarray]],
) -> list[dict[str, Any]]:
    segment_brightness, segment_quantiles = brightness_bins(info["segment_flux"])
    kron_brightness, kron_quantiles = brightness_bins(info["kron_flux"])
    rows: list[dict[str, Any]] = []
    for i, label in enumerate(info["labels"]):
        label_int = int(label)
        ref_seg = float(info["segment_flux"][i])
        ref_kron = float(info["kron_flux"][i])
        out: dict[str, Any] = {
            "observation": f"{stem}.fits",
            "label": label_int,
            "x_centroid": float(info["x"][i]),
            "y_centroid": float(info["y"][i]),
            "area_pixels": int(area_by_label[label_int]),
            "semimajor_axis_pixels": float(info["semimajor"][i]),
            "semiminor_axis_pixels": float(info["semiminor"][i]),
            "axis_ratio": float(info["semiminor"][i] / info["semimajor"][i]) if info["semimajor"][i] > 0 else float("nan"),
            "orientation_deg": float(info["orientation"][i]),
            "eccentricity": float(info["eccentricity"][i]),
            "reference_flags": int(info["flags"][i]),
            "reference_flag_class": "UNFLAGGED" if int(info["flags"][i]) == 0 else "FLAGGED",
            "segment_coverage_received_fraction": float(source_coverage[i]),
            "segment_coverage_bin": coverage_bin(float(source_coverage[i])),
            "kron_geometric_coverage_received_fraction": float(kron_coverage[i]),
            "kron_coverage_bin": coverage_bin(float(kron_coverage[i])),
            "reference_segment_flux_electrons_per_s": ref_seg,
            "reference_kron_flux_electrons_per_s": ref_kron,
            "segment_flux_brightness_bin": str(segment_brightness[i]),
            "kron_flux_brightness_bin": str(kron_brightness[i]),
        }
        for condition in ("damaged", *MODELS):
            seg = float(measurements[condition]["segment_flux"][i])
            kron = float(measurements[condition]["kron_flux"][i])
            out[f"{condition}_segment_flux_electrons_per_s"] = seg
            out[f"{condition}_segment_flux_error_pct"] = safe_relative_error(seg, ref_seg)
            out[f"{condition}_kron_flux_electrons_per_s"] = kron
            out[f"{condition}_kron_flux_error_pct"] = safe_relative_error(kron, ref_kron)
        rows.append(out)
    return rows


def build_summary_rows(source_rows: list[dict[str, Any]], stem: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    model_rows: list[dict[str, Any]] = []
    coverage_rows: list[dict[str, Any]] = []
    subgroup_rows: list[dict[str, Any]] = []
    for condition in CONDITIONS:
        for measure in MEASURES:
            ref_key = f"reference_{measure}_flux_electrons_per_s"
            val_key = f"{condition}_{measure}_flux_electrons_per_s"
            ref = [as_float(r[ref_key]) for r in source_rows]
            val = [as_float(r[val_key]) for r in source_rows]
            stats = summarize_errors(ref, val)
            model_rows.append({"observation": stem, "condition": condition, "measurement": measure, **stats})

            cov_key = "segment_coverage_bin" if measure == "segment" else "kron_coverage_bin"
            for bin_name in ("FULL", "PARTIAL", "ZERO", "NO_GEOMETRY"):
                selected = [r for r in source_rows if r[cov_key] == bin_name]
                if not selected:
                    continue
                stats_cov = summarize_errors(
                    [as_float(r[ref_key]) for r in selected],
                    [as_float(r[val_key]) for r in selected],
                )
                coverage_rows.append({
                    "observation": stem,
                    "condition": condition,
                    "measurement": measure,
                    "coverage_bin": bin_name,
                    "n_sources_in_bin": len(selected),
                    **stats_cov,
                })

            brightness_key = "segment_flux_brightness_bin" if measure == "segment" else "kron_flux_brightness_bin"
            for bin_name in ("FAINT", "MIDDLE", "BRIGHT", "NONPOSITIVE_OR_INVALID"):
                selected = [r for r in source_rows if r[brightness_key] == bin_name]
                if not selected:
                    continue
                stats_b = summarize_errors(
                    [as_float(r[ref_key]) for r in selected],
                    [as_float(r[val_key]) for r in selected],
                )
                subgroup_rows.append({
                    "observation": stem,
                    "condition": condition,
                    "measurement": measure,
                    "subgroup_type": "reference_flux_tertile",
                    "subgroup": bin_name,
                    "n_sources_in_bin": len(selected),
                    **stats_b,
                })

            selected_flag_groups = (
                ("UNFLAGGED", [r for r in source_rows if r["reference_flag_class"] == "UNFLAGGED"]),
                ("FLAGGED", [r for r in source_rows if r["reference_flag_class"] == "FLAGGED"]),
            )
            for flag_group, selected in selected_flag_groups:
                if not selected:
                    continue
                stats_f = summarize_errors(
                    [as_float(r[ref_key]) for r in selected],
                    [as_float(r[val_key]) for r in selected],
                )
                subgroup_rows.append({
                    "observation": stem,
                    "condition": condition,
                    "measurement": measure,
                    "subgroup_type": "reference_flag_class",
                    "subgroup": flag_group,
                    "n_sources_in_bin": len(selected),
                    **stats_f,
                })
    return model_rows, coverage_rows, subgroup_rows


def save_reference_products(
    out_dir: Path,
    segmentation: np.ndarray,
    background: np.ndarray,
    background_rms: np.ndarray,
    reference_table: Table,
) -> dict[str, str]:
    paths: dict[str, str] = {}
    seg_path = out_dir / "reference_segmentation.fits"
    fits.HDUList([
        fits.PrimaryHDU(),
        fits.ImageHDU(segmentation.astype(np.int32, copy=False), name="SEGMENTATION"),
    ]).writeto(seg_path, overwrite=True, checksum=True)
    paths["segmentation_fits"] = seg_path.name

    bg_path = out_dir / "reference_background_model.fits"
    fits.HDUList([
        fits.PrimaryHDU(),
        fits.ImageHDU(background.astype(np.float32, copy=False), name="BACKGROUND"),
        fits.ImageHDU(background_rms.astype(np.float32, copy=False), name="BACKGROUND_RMS"),
    ]).writeto(bg_path, overwrite=True, checksum=True)
    paths["background_model_fits"] = bg_path.name

    cat_path = out_dir / "reference_sources.ecsv"
    reference_table.write(cat_path, format="ascii.ecsv", overwrite=True)
    paths["reference_catalogue_ecsv"] = cat_path.name
    return paths


def process_observation(stem: str, out_dir: Path, save_reference_images: bool) -> dict[str, Any]:
    print(f"\n========== STAGE B: {stem} ==========" , flush=True)
    original_path = require_file(ROOT / "data/raw/HAGS/images" / f"{stem}.fits", "Original HAGS FITS")
    product_paths = {model: model_product_path(stem, model) for model in MODELS}
    print("Original:", relative_path(original_path), flush=True)
    for model, path in product_paths.items():
        print(f"{model.upper():10s}: {relative_path(path)}", flush=True)

    with fits.open(original_path, memmap=True, lazy_load_hdus=True) as hdul:
        if "SCI" not in hdul or "WHT" not in hdul:
            raise ValueError("Original FITS must contain SCI and WHT extensions")
        original_sci = native_float32(hdul["SCI"].data)
        original_wht = native_float32(hdul["WHT"].data)
        sci_header = hdul["SCI"].header.copy()
        bunit = str(sci_header.get("BUNIT", "")).strip().upper()
    if bunit != "ELECTRONS/S":
        raise ValueError(f"Unexpected SCI BUNIT {bunit!r}; expected ELECTRONS/S")
    if original_sci.shape != original_wht.shape:
        raise ValueError("Original SCI/WHT shapes differ")
    valid = np.isfinite(original_sci) & np.isfinite(original_wht) & (original_wht > 0)
    del original_wht
    gc.collect()
    if not valid.any():
        raise ValueError("Original validity mask contains no valid pixels")

    print("[1/6] Building this observation's original background model...", flush=True)
    background_model = Background2D(
        original_sci,
        box_size=BACKGROUND_BOX,
        filter_size=BACKGROUND_FILTER,
        mask=~valid,
        sigma_clip=SigmaClip(sigma=SIGMA_CLIP, maxiters=SIGMA_CLIP_MAXITERS),
        bkg_estimator=MedianBackground(),
        exclude_percentile=BACKGROUND_EXCLUDE_PERCENTILE,
    )
    background = native_float32(background_model.background)
    background_rms = native_float32(background_model.background_rms)
    del background_model
    gc.collect()
    if not np.isfinite(background[valid]).all() or not np.isfinite(background_rms[valid]).all():
        raise FloatingPointError("Background or background RMS contains non-finite values on valid pixels")
    median_background = float(np.median(background[valid]))
    median_background_rms = float(np.median(background_rms[valid]))
    print(f"  Shape: {original_sci.shape}; valid pixels: {int(valid.sum()):,}/{valid.size:,}", flush=True)
    print(f"  Median background: {median_background:.10g}; median RMS: {median_background_rms:.10g} e-/s/pixel", flush=True)

    print("[2/6] Detecting sources independently in this original field...", flush=True)
    segmentation, segmentation_image, reference_catalog, info = make_reference_catalog(
        original_sci, valid, background, background_rms, sci_header
    )
    print(f"  Detections: {info['source_count']:,}; assigned pixels: {info['segmentation_assigned_pixels']:,}", flush=True)
    pilot_validation = validate_against_saved_pilot(
        stem, segmentation, info, median_background, median_background_rms
    )
    if pilot_validation.get("applicable"):
        print("  Saved-pilot parity: segmentation exact; label/segment/Kron/background checks passed", flush=True)
    labels = np.asarray(info["labels"], dtype=np.int32)
    max_label = int(np.max(labels))
    area_by_label = np.bincount(segmentation[valid], minlength=max_label + 1)

    print("[3/6] Validating the shared Stage A loss masks and calculating coverage...", flush=True)
    unet_path = product_paths["unet"]
    with fits.open(unet_path, memmap=True, lazy_load_hdus=True) as hdul:
        required = ("SCI_DAMAGED", "SCI_RECOVERED", "CHUNK_RECEIVED", "RECOVERY_MASK")
        missing = [name for name in required if name not in hdul]
        if missing:
            raise KeyError(f"U-Net product missing extensions: {missing}")
        received_reference = np.asarray(hdul["CHUNK_RECEIVED"].data, dtype=np.uint8) > 0
        recovery_reference = np.asarray(hdul["RECOVERY_MASK"].data, dtype=np.uint8) > 0
    if received_reference.shape != original_sci.shape or recovery_reference.shape != original_sci.shape:
        raise ValueError("U-Net loss masks do not match original SCI shape")
    expected_recovery = valid & ~received_reference
    if not np.array_equal(recovery_reference, expected_recovery):
        raise RuntimeError("U-Net RECOVERY_MASK is not exactly valid & ~CHUNK_RECEIVED")

    received_area = np.bincount(segmentation[valid & received_reference], minlength=max_label + 1)
    source_coverage = np.divide(
        received_area[labels], area_by_label[labels],
        out=np.full(len(labels), np.nan, dtype=np.float64),
        where=area_by_label[labels] > 0,
    )
    kron_coverage = np.full(len(labels), np.nan, dtype=np.float64)
    for i, aperture in enumerate(reference_catalog.kron_aperture):
        kron_coverage[i] = weighted_aperture_coverage(aperture, valid, received_reference)

    measurements: dict[str, dict[str, np.ndarray]] = {}
    print("[4/6] Measuring damaged and recovered products with fixed reference geometry...", flush=True)
    for model in MODELS:
        product = product_paths[model]
        with fits.open(product, memmap=True, lazy_load_hdus=True) as hdul:
            required = ("SCI_DAMAGED", "SCI_RECOVERED", "CHUNK_RECEIVED", "RECOVERY_MASK")
            missing = [name for name in required if name not in hdul]
            if missing:
                raise KeyError(f"{model} product missing extensions: {missing}")
            received = np.asarray(hdul["CHUNK_RECEIVED"].data, dtype=np.uint8) > 0
            recovery_mask = np.asarray(hdul["RECOVERY_MASK"].data, dtype=np.uint8) > 0
            if not np.array_equal(received, received_reference):
                raise RuntimeError(f"{model}: CHUNK_RECEIVED differs from U-Net shared mask")
            if not np.array_equal(recovery_mask, expected_recovery):
                raise RuntimeError(f"{model}: RECOVERY_MASK differs from valid & ~received")
            if hdul["SCI_DAMAGED"].data.shape != original_sci.shape or hdul["SCI_RECOVERED"].data.shape != original_sci.shape:
                raise ValueError(f"{model}: SCI_DAMAGED/SCI_RECOVERED shape mismatch")

            # Damaged baseline is common across all models. Measure it from U-Net once.
            if model == "unet":
                damaged = native_float32(hdul["SCI_DAMAGED"].data)
                damaged_expected_finite = valid & received_reference
                if not np.array_equal(np.isfinite(damaged), damaged_expected_finite):
                    raise RuntimeError("SCI_DAMAGED finite-pixel mask differs from valid & received")
                measurements["damaged"] = {}
                seg_flux, kron_flux = measure_image(
                    damaged, valid, background, segmentation_image, reference_catalog
                )
                measurements["damaged"]["segment_flux"] = seg_flux
                measurements["damaged"]["kron_flux"] = kron_flux
                del damaged, seg_flux, kron_flux
                gc.collect()

            recovered = native_float32(hdul["SCI_RECOVERED"].data)
            if not np.array_equal(np.isfinite(recovered), valid):
                raise RuntimeError(f"{model}: SCI_RECOVERED finite-pixel mask differs from original valid mask")
            seg_flux, kron_flux = measure_image(
                recovered, valid, background, segmentation_image, reference_catalog
            )
            measurements[model] = {"segment_flux": seg_flux, "kron_flux": kron_flux}
            del recovered, seg_flux, kron_flux
        print(f"  {model.upper()} measurements complete", flush=True)
        gc.collect()

    measurements["original"] = {
        "segment_flux": np.asarray(info["segment_flux"], dtype=np.float64),
        "kron_flux": np.asarray(info["kron_flux"], dtype=np.float64),
    }
    print("[5/6] Writing source-level measurements and stratified summaries...", flush=True)
    source_rows = build_source_rows(stem, info, area_by_label, source_coverage, kron_coverage, measurements)
    source_csv = out_dir / "source_photometry.csv"
    write_csv(source_csv, source_rows)
    model_rows, coverage_rows, subgroup_rows = build_summary_rows(source_rows, stem)
    write_csv(out_dir / "model_summary.csv", model_rows)
    if coverage_rows:
        write_csv(out_dir / "coverage_stratified_summary.csv", coverage_rows)
    if subgroup_rows:
        write_csv(out_dir / "source_subgroup_summary.csv", subgroup_rows)

    reference_table = create_reference_table(info, source_coverage, kron_coverage)
    saved_reference_files: dict[str, str] = {}
    if save_reference_images:
        saved_reference_files = save_reference_products(out_dir, segmentation, background, background_rms, reference_table)
    else:
        cat_path = out_dir / "reference_sources.ecsv"
        reference_table.write(cat_path, format="ascii.ecsv", overwrite=True)
        saved_reference_files["reference_catalogue_ecsv"] = cat_path.name

    print("[6/6] Writing observation manifest and completion marker...", flush=True)
    _, segment_flux_quantiles = brightness_bins(info["segment_flux"])
    _, kron_flux_quantiles = brightness_bins(info["kron_flux"])
    manifest = {
        "observation": f"{stem}.fits",
        "original_path": relative_path(original_path),
        "stage_a_products": {model: relative_path(path) for model, path in product_paths.items()},
        "science_unit": bunit,
        "image_shape_yx": list(original_sci.shape),
        "valid_pixel_rule": "finite(SCI) & finite(WHT) & (WHT > 0)",
        "valid_pixel_count": int(valid.sum()),
        "received_valid_pixel_count": int(np.count_nonzero(valid & received_reference)),
        "reconstructed_valid_pixel_count": int(np.count_nonzero(expected_recovery)),
        "source_count": int(info["source_count"]),
        "segmentation_positive_labels": int(info["positive_segmentation_labels"]),
        "segmentation_assigned_pixels": int(info["segmentation_assigned_pixels"]),
        "reference_background": {
            "median_electrons_per_s_per_pixel": median_background,
            "median_rms_electrons_per_s_per_pixel": median_background_rms,
        },
        "reference_detection": info["detection"],
        "saved_pilot_parity_validation": pilot_validation,
        "reference_geometry_policy": "Each observation uses only its own original SCI-derived SourceFinder segmentation and SourceCatalog. The same detection catalog/geometry is used unchanged for its damaged and recovered measurements.",
        "conditions": ["original", "damaged", "unet", "nafnet", "restormer"],
        "damaged_flux_policy": "Raw partial sum on received pixels; never divided by coverage.",
        "coverage_policy": "Segmentation-pixel coverage and fractional Kron geometric coverage are reported separately.",
        "uncertainty_policy": "No photometric uncertainty or S/N reported; WHT is used only for validity and is not assumed to be inverse variance.",
        "flux_interpretation": "Background-subtracted segmentation-footprint and fixed-reference Kron-aperture flux sums in ELECTRONS/S; not aperture-corrected total astrophysical flux or calibrated magnitude.",
        "brightness_bins": {
            "definition": "Per-observation reference-flux tertiles; these are brightness strata, not S/N classes.",
            "segment_flux_q33_electrons_per_s": segment_flux_quantiles["q33"],
            "segment_flux_q67_electrons_per_s": segment_flux_quantiles["q67"],
            "kron_flux_q33_electrons_per_s": kron_flux_quantiles["q33"],
            "kron_flux_q67_electrons_per_s": kron_flux_quantiles["q67"],
        },
        "source_rows": int(len(source_rows)),
        "source_csv": source_csv.name,
        "model_summary_csv": "model_summary.csv",
        "coverage_summary_csv": "coverage_stratified_summary.csv" if coverage_rows else None,
        "subgroup_summary_csv": "source_subgroup_summary.csv" if subgroup_rows else None,
        "reference_files": saved_reference_files,
    }
    write_json(out_dir / "observation_manifest.json", manifest)
    # This marker is written last; its presence means the observation is complete.
    write_json(out_dir / "COMPLETE.json", {
        "observation": f"{stem}.fits",
        "source_rows": len(source_rows),
        "source_csv": "source_photometry.csv",
        "manifest": "observation_manifest.json",
        "protocol_sha256": protocol_hash(),
    })

    # Free the large field arrays before the next observation.
    reference_catalog.release_cache()
    del original_sci, valid, background, background_rms, segmentation, segmentation_image
    del reference_catalog, measurements, info, source_rows, reference_table
    gc.collect()
    return {
        "observation": f"{stem}.fits",
        "status": "complete",
        "source_count": int(manifest["source_count"]),
        "valid_pixel_count": int(manifest["valid_pixel_count"]),
        "source_csv": relative_path(source_csv),
    }


def protocol_payload() -> dict[str, Any]:
    return {
        "runner_version": "0.1.0",
        "background_box": BACKGROUND_BOX,
        "background_filter": BACKGROUND_FILTER,
        "background_exclude_percentile": BACKGROUND_EXCLUDE_PERCENTILE,
        "sigma_clip": SIGMA_CLIP,
        "sigma_clip_maxiters": SIGMA_CLIP_MAXITERS,
        "gaussian_sigma_pixels": GAUSSIAN_SIGMA_PIX,
        "gaussian_kernel_size": GAUSSIAN_SIZE,
        "detection_threshold_rms": DETECTION_THRESHOLD_RMS,
        "detection_npixels": DETECTION_NPIXELS,
        "deblend": DEBLEND,
        "deblend_nlevels": DEBLEND_NLEVELS,
        "deblend_contrast": DEBLEND_CONTRAST,
        "kron_params": KRON_PARAMS,
        "models": MODELS,
        "valid_pixel_rule": "finite(SCI) & finite(WHT) & (WHT > 0)",
    }


def protocol_hash() -> str:
    encoded = json.dumps(json_safe(protocol_payload()), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def aggregate_results(output_dir: Path, expected_stems: list[str]) -> dict[str, Any]:
    per_obs_dir = output_dir / "per_observation"
    complete_rows: list[dict[str, str]] = []
    per_observation_summaries: list[dict[str, str]] = []
    coverage_summaries: list[dict[str, str]] = []
    subgroup_summaries: list[dict[str, str]] = []
    completed_stems: list[str] = []
    for stem in expected_stems:
        obs_dir = per_obs_dir / stem
        marker = obs_dir / "COMPLETE.json"
        source_file = obs_dir / "source_photometry.csv"
        if not marker.is_file() or not source_file.is_file():
            continue
        completed_stems.append(stem)
        complete_rows.extend(read_csv_rows(source_file))
        model_file = obs_dir / "model_summary.csv"
        if model_file.is_file():
            per_observation_summaries.extend(read_csv_rows(model_file))
        cov_file = obs_dir / "coverage_stratified_summary.csv"
        if cov_file.is_file():
            coverage_summaries.extend(read_csv_rows(cov_file))
        sub_file = obs_dir / "source_subgroup_summary.csv"
        if sub_file.is_file():
            subgroup_summaries.extend(read_csv_rows(sub_file))

    aggregate_dir = output_dir / "aggregate"
    aggregate_dir.mkdir(parents=True, exist_ok=True)
    if not complete_rows:
        return {"completed_observations": completed_stems, "aggregate_rows": 0}

    write_csv(aggregate_dir / "source_photometry_all.csv", complete_rows)
    if per_observation_summaries:
        write_csv(aggregate_dir / "per_observation_model_summary.csv", per_observation_summaries)
    if coverage_summaries:
        write_csv(aggregate_dir / "per_observation_coverage_summary.csv", coverage_summaries)
    if subgroup_summaries:
        write_csv(aggregate_dir / "per_observation_subgroup_summary.csv", subgroup_summaries)

    # Source-weighted (micro) metrics pooled across observations.
    aggregate_model_rows: list[dict[str, Any]] = []
    aggregate_coverage_rows: list[dict[str, Any]] = []
    aggregate_brightness_rows: list[dict[str, Any]] = []
    aggregate_flag_rows: list[dict[str, Any]] = []
    for condition in CONDITIONS:
        for measure in MEASURES:
            ref_key = f"reference_{measure}_flux_electrons_per_s"
            val_key = f"{condition}_{measure}_flux_electrons_per_s"
            ref_values = [as_float(r[ref_key]) for r in complete_rows]
            val_values = [as_float(r[val_key]) for r in complete_rows]
            stats = summarize_errors(ref_values, val_values)
            # Macro summaries give each observation equal weight, regardless of source count.
            per_obs = [
                as_float(r["median_absolute_error_pct"])
                for r in per_observation_summaries
                if r["condition"] == condition and r["measurement"] == measure
            ]
            per_obs_mean = float(np.nanmean(per_obs)) if np.isfinite(per_obs).any() else float("nan")
            per_obs_median = float(np.nanmedian(per_obs)) if np.isfinite(per_obs).any() else float("nan")
            aggregate_model_rows.append({
                "condition": condition,
                "measurement": measure,
                "completed_observations": len(completed_stems),
                "total_source_rows": len(complete_rows),
                **stats,
                "mean_per_observation_median_absolute_error_pct": per_obs_mean,
                "median_per_observation_median_absolute_error_pct": per_obs_median,
            })

            coverage_key = "segment_coverage_bin" if measure == "segment" else "kron_coverage_bin"
            for cov_bin in ("FULL", "PARTIAL", "ZERO", "NO_GEOMETRY"):
                selected = [r for r in complete_rows if r[coverage_key] == cov_bin]
                if not selected:
                    continue
                stats_cov = summarize_errors(
                    [as_float(r[ref_key]) for r in selected],
                    [as_float(r[val_key]) for r in selected],
                )
                aggregate_coverage_rows.append({
                    "condition": condition,
                    "measurement": measure,
                    "coverage_bin": cov_bin,
                    "n_sources_in_bin": len(selected),
                    **stats_cov,
                })

            brightness_key = "segment_flux_brightness_bin" if measure == "segment" else "kron_flux_brightness_bin"
            for b_bin in ("FAINT", "MIDDLE", "BRIGHT", "NONPOSITIVE_OR_INVALID"):
                selected = [r for r in complete_rows if r[brightness_key] == b_bin]
                if not selected:
                    continue
                stats_b = summarize_errors(
                    [as_float(r[ref_key]) for r in selected],
                    [as_float(r[val_key]) for r in selected],
                )
                aggregate_brightness_rows.append({
                    "condition": condition,
                    "measurement": measure,
                    "brightness_bin": b_bin,
                    "n_sources_in_bin": len(selected),
                    **stats_b,
                })

            for flag_class in ("UNFLAGGED", "FLAGGED"):
                selected = [r for r in complete_rows if r["reference_flag_class"] == flag_class]
                if not selected:
                    continue
                stats_f = summarize_errors(
                    [as_float(r[ref_key]) for r in selected],
                    [as_float(r[val_key]) for r in selected],
                )
                aggregate_flag_rows.append({
                    "condition": condition,
                    "measurement": measure,
                    "reference_flag_class": flag_class,
                    "n_sources_in_bin": len(selected),
                    **stats_f,
                })

    write_csv(aggregate_dir / "aggregate_model_summary.csv", aggregate_model_rows)
    if aggregate_coverage_rows:
        write_csv(aggregate_dir / "aggregate_coverage_stratified_summary.csv", aggregate_coverage_rows)
    if aggregate_brightness_rows:
        write_csv(aggregate_dir / "aggregate_brightness_stratified_summary.csv", aggregate_brightness_rows)
    if aggregate_flag_rows:
        write_csv(aggregate_dir / "aggregate_flag_stratified_summary.csv", aggregate_flag_rows)

    return {
        "completed_observations": completed_stems,
        "aggregate_source_rows": len(complete_rows),
        "aggregate_model_summary": relative_path(aggregate_dir / "aggregate_model_summary.csv"),
        "aggregate_source_csv": relative_path(aggregate_dir / "source_photometry_all.csv"),
    }


def main() -> int:
    args = parse_args()
    if args.start_index < 1:
        raise ValueError("--start-index must be >= 1")
    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    output_dir = output_dir.resolve()
    split_names = read_test_split(ROOT / "data/splits/test.txt")
    all_stems = [Path(name).stem for name in split_names]
    if args.only_stem:
        if args.only_stem not in all_stems:
            raise ValueError(f"--only-stem {args.only_stem!r} is not in the frozen test split")
        selected_names = [args.only_stem]
    else:
        end_index = args.end_index if args.end_index is not None else len(all_stems)
        if end_index < args.start_index or end_index > len(all_stems):
            raise ValueError(f"Invalid index range {args.start_index}..{end_index} for {len(all_stems)} observations")
        selected_names = all_stems[args.start_index - 1:end_index]
        if args.max_observations is not None:
            if args.max_observations < 1:
                raise ValueError("--max-observations must be >= 1")
            selected_names = selected_names[:args.max_observations]
    if not selected_names:
        raise ValueError("No observations selected")

    output_dir.mkdir(parents=True, exist_ok=True)
    state_path = output_dir / "run_state.json"
    expected_hash = protocol_hash()
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("protocol_sha256") != expected_hash:
            raise RuntimeError(
                "Existing Stage B output directory was created with a different protocol. "
                "Do not mix results; choose a new --output-dir or archive the old one."
            )
        if state.get("test_split") != split_names:
            raise RuntimeError("Existing run_state test split differs from frozen data/splits/test.txt")
    else:
        state = {
            "project": "AstroRecoverAI",
            "stage": "B full photometry",
            "test_split": split_names,
            "protocol": protocol_payload(),
            "protocol_sha256": expected_hash,
            "status": "in_progress",
            "completed_observations": [],
            "failed_observations": [],
        }
        write_json(state_path, state)

    print("========== ASTRORECOVERAI STAGE B FULL EVALUATION ==========")
    print(f"Frozen test observations: {len(split_names)}")
    print(f"Selected this invocation: {len(selected_names)}")
    print(f"Output directory: {output_dir}")
    print(f"Protocol SHA-256: {expected_hash}")
    print("Resume policy: completed observations with valid COMPLETE.json markers are skipped.")

    per_obs_dir = output_dir / "per_observation"
    per_obs_dir.mkdir(parents=True, exist_ok=True)
    errors: list[tuple[str, str]] = []
    for index, stem in enumerate(selected_names, start=1):
        final_dir = per_obs_dir / stem
        complete_marker = final_dir / "COMPLETE.json"
        if complete_marker.is_file():
            marker = json.loads(complete_marker.read_text(encoding="utf-8"))
            if marker.get("protocol_sha256") == expected_hash and (final_dir / "source_photometry.csv").is_file():
                print(f"\n[SKIP] {stem}: already complete for this protocol", flush=True)
                continue
            raise RuntimeError(f"Existing output for {stem} has an invalid/mismatched completion marker: {final_dir}")

        temp_dir = per_obs_dir / f".{stem}.tmp"
        if temp_dir.exists():
            shutil.rmtree(temp_dir)
        temp_dir.mkdir(parents=True, exist_ok=True)
        try:
            result = process_observation(
                stem,
                temp_dir,
                save_reference_images=not args.no_save_reference_images,
            )
            if final_dir.exists():
                raise FileExistsError(f"Output exists but is not marked complete: {final_dir}. Inspect it manually; refusing to overwrite.")
            os.replace(temp_dir, final_dir)
            print(f"[COMPLETE] {stem}: {result['source_count']:,} sources", flush=True)
            state.setdefault("completed_observations", [])
            if stem not in state["completed_observations"]:
                state["completed_observations"].append(stem)
            state["failed_observations"] = [x for x in state.get("failed_observations", []) if x.get("stem") != stem]
            state["status"] = "in_progress"
            write_json(state_path, state)
        except Exception as exc:
            error_text = f"{type(exc).__name__}: {exc}"
            errors.append((stem, error_text))
            print(f"[FAILED] {stem}: {error_text}", file=sys.stderr, flush=True)
            traceback.print_exc()
            failed_record = {"stem": stem, "error": error_text}
            state.setdefault("failed_observations", [])
            state["failed_observations"] = [x for x in state["failed_observations"] if x.get("stem") != stem]
            state["failed_observations"].append(failed_record)
            write_json(state_path, state)
            if temp_dir.exists():
                shutil.rmtree(temp_dir, ignore_errors=True)
            if not args.continue_on_error:
                break

    # Aggregate all observations completed so far, not just those selected this run.
    aggregate_status = aggregate_results(output_dir, all_stems)
    completed_count = len(aggregate_status.get("completed_observations", []))
    state["completed_observations"] = aggregate_status.get("completed_observations", [])
    state["aggregate"] = aggregate_status
    state["status"] = "complete" if completed_count == len(all_stems) else "partial"
    state["updated_observations_in_this_invocation"] = selected_names
    write_json(state_path, state)

    print("\n========== STAGE B RUN STATUS ==========")
    print(f"Completed observations: {completed_count}/{len(all_stems)}")
    print(f"Aggregate source rows: {aggregate_status.get('aggregate_source_rows', 0):,}")
    print(f"Status: {state['status'].upper()}")
    print(f"Run state: {relative_path(state_path)}")
    if errors:
        print("Failures:")
        for stem, message in errors:
            print(f"  {stem}: {message}")
        return 2
    return 0 if completed_count == len(all_stems) else 0


if __name__ == "__main__":
    raise SystemExit(main())
