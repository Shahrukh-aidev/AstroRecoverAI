#!/usr/bin/env python
"""Run matched, coverage-aware Stage B photometry on the first HAGS pilot.

The original SCI image defines the fixed source segmentation, centroids,
morphology, and Kron apertures. The exact same source definitions are then
used on the damaged, U-Net, NAFNet, and Restormer images.

No photometric uncertainties are reported: the HAGS WHT semantics have not
been validated as an inverse-variance map and the original SourceCatalog was
created without a pixel-level error array.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.convolution import Gaussian2DKernel, convolve
from astropy.io import fits
from astropy.stats import SigmaClip
from astropy.table import Table
from astropy.wcs import WCS
from photutils.background import Background2D, MedianBackground
from photutils.segmentation import SegmentationImage, SourceCatalog

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STEM = "hlsp_hags_hst_acs_arp-madore0135-650_f606w_v1_drz"

BACKGROUND_BOX = (64, 64)
BACKGROUND_FILTER = (3, 3)
BACKGROUND_EXCLUDE_PERCENTILE = 30.0
SIGMA_CLIP = 3.0
SIGMA_CLIP_MAXITERS = 10
GAUSSIAN_SIGMA_PIX = 1.0
GAUSSIAN_SIZE = 5
KRON_PARAMS = (2.5, 1.4, 0.0)

MODEL_PATHS = {
    "unet": Path("outputs/stage_a/unet"),
    "nafnet": Path("outputs/stage_a/nafnet"),
    "restormer": Path("outputs/stage_a/restormer"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stem", default=DEFAULT_STEM)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/stage_b_pilot/photometry"),
    )
    parser.add_argument(
        "--rtol-catalog-check",
        type=float,
        default=5e-4,
        help="Relative tolerance when checking reconstructed original catalogue fluxes.",
    )
    parser.add_argument(
        "--atol-catalog-check",
        type=float,
        default=1e-4,
        help="Absolute tolerance when checking reconstructed original catalogue fluxes.",
    )
    parser.add_argument("--force", action="store_true", help="Replace existing output files.")
    return parser.parse_args()


def require_file(path: Path, description: str) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"{description} not found: {path}")
    return path


def native_float32(array: np.ndarray) -> np.ndarray:
    """Return a native-endian C-contiguous float32 array."""
    return np.ascontiguousarray(array, dtype=np.dtype("=f4"))


def load_image_hdu(path: Path, ext: str) -> np.ndarray:
    with fits.open(path, memmap=True, lazy_load_hdus=True) as hdul:
        if ext not in hdul:
            raise KeyError(f"Required FITS extension {ext!r} missing from {path}")
        if hdul[ext].data is None:
            raise ValueError(f"FITS extension {ext!r} has no data in {path}")
        return native_float32(hdul[ext].data)


def safe_relative_error(value: float, reference: float) -> float:
    if not np.isfinite(value) or not np.isfinite(reference) or abs(reference) < 1e-12:
        return float("nan")
    return 100.0 * (value - reference) / abs(reference)


def array_values(value: Any) -> np.ndarray:
    """Convert Astropy Quantity/masked-like properties to plain float64."""
    if hasattr(value, "value"):
        value = value.value
    return np.asarray(value, dtype=np.float64)


def summarize_flux_errors(reference: np.ndarray, measured: np.ndarray) -> dict[str, float | int]:
    reference = np.asarray(reference, dtype=np.float64)
    measured = np.asarray(measured, dtype=np.float64)
    good = np.isfinite(reference) & np.isfinite(measured) & (np.abs(reference) > 1e-12)
    if not np.any(good):
        return {
            "n_valid_sources": 0,
            "median_signed_error_pct": float("nan"),
            "median_absolute_error_pct": float("nan"),
            "mean_absolute_error_pct": float("nan"),
            "p90_absolute_error_pct": float("nan"),
        }
    errors = 100.0 * (measured[good] - reference[good]) / np.abs(reference[good])
    return {
        "n_valid_sources": int(good.sum()),
        "median_signed_error_pct": float(np.median(errors)),
        "median_absolute_error_pct": float(np.median(np.abs(errors))),
        "mean_absolute_error_pct": float(np.mean(np.abs(errors))),
        "p90_absolute_error_pct": float(np.percentile(np.abs(errors), 90)),
    }


def weighted_aperture_coverage(aperture: Any, valid: np.ndarray, received: np.ndarray) -> float:
    """Geometric Kron-aperture coverage, weighted by fractional pixel overlap."""
    if aperture is None:
        return float("nan")
    aperture_mask = aperture.to_mask(method="exact")
    overlap = aperture_mask.get_overlap_slices(valid.shape)
    if overlap is None or overlap[0] is None:
        return float("nan")
    large_slices, small_slices = overlap
    weights = np.asarray(aperture_mask.data[small_slices], dtype=np.float64)
    local_valid = valid[large_slices]
    local_received = received[large_slices]
    denominator = float(np.sum(weights * local_valid, dtype=np.float64))
    if denominator <= 0:
        return float("nan")
    numerator = float(np.sum(weights * local_valid * local_received, dtype=np.float64))
    return numerator / denominator


def load_group_membership(path: Path) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = {}
    with path.open("r", newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        required = {"region", "label"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Group catalogue must contain columns {sorted(required)}")
        for row in reader:
            groups.setdefault(row["region"], []).append(int(row["label"]))
    return groups


def make_group_specs(groups: dict[str, list[int]]) -> list[tuple[str, str, list[int]]]:
    specs: list[tuple[str, str, list[int]]] = []
    for region, labels in groups.items():
        if region.startswith("E_"):
            kind = "crowded_region_union"
        elif region.startswith(("A_", "D_")):
            kind = "neighborhood_union_not_single_object"
        else:
            kind = "neighborhood_union_not_single_object"
        specs.append((region, kind, sorted(set(labels))))

    # Explicit candidate-pair unions. These are diagnostics, not declarations
    # that either pair is a single astrophysical object.
    pair_specs = [
        ("B_pair_candidate_776_777", "blend_candidate_pair_union", [776, 777]),
        ("C_pair_candidate_940_941", "blend_candidate_pair_union", [940, 941]),
        ("F_pair_candidate_1080_1081", "blend_candidate_pair_union", [1080, 1081]),
    ]
    specs.extend(pair_specs)
    return specs


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    stem = args.stem
    original_path = ROOT / "data/raw/HAGS/images" / f"{stem}.fits"
    segmentation_path = ROOT / "reports/stage_b_pilot/reference_segmentation.fits"
    catalogue_path = ROOT / "reports/stage_b_pilot/reference_sources.ecsv"
    group_path = ROOT / "reports/stage_b_pilot/source_group_review/source_group_cutout_catalogue.csv"
    metadata_path = ROOT / "reports/stage_b_pilot/detection_metadata.json"

    require_file(original_path, "Original HAGS FITS")
    require_file(segmentation_path, "Reference segmentation FITS")
    require_file(catalogue_path, "Reference ECSV catalogue")
    require_file(group_path, "Source-group membership CSV")
    require_file(metadata_path, "Detection metadata JSON")

    output_dir = (ROOT / args.output_dir).resolve() if not args.output_dir.is_absolute() else args.output_dir
    if output_dir.exists() and any(output_dir.iterdir()) and not args.force:
        raise FileExistsError(
            f"Output directory is not empty: {output_dir}. Use --force to replace its contents."
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    print("========== STAGE B PILOT PHOTOMETRY ==========")
    print("Observation:", original_path.name)
    print("Output directory:", output_dir)

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    catalogue = Table.read(catalogue_path, format="ascii.ecsv")
    required_catalogue_columns = {
        "label", "x_centroid", "y_centroid", "area", "semimajor_axis",
        "semiminor_axis", "orientation", "eccentricity", "segment_flux", "kron_flux", "flags",
    }
    missing = required_catalogue_columns - set(catalogue.colnames)
    if missing:
        raise ValueError(f"Reference catalogue missing columns: {sorted(missing)}")

    # Read original SCI/WHT and define validity exactly as Stage A/Stage B did.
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
    if list(original_sci.shape) != metadata["shape_yx"]:
        raise ValueError("Original FITS shape does not match detection metadata")
    if int(valid.sum()) != int(metadata["valid_pixel_count"]):
        raise ValueError("Original validity count does not match the frozen detection metadata")

    # Read and validate segmentation.
    with fits.open(segmentation_path, memmap=True) as hdul:
        seg_data = next(hdu.data for hdu in hdul if hdu.data is not None)
        segmentation = np.ascontiguousarray(seg_data, dtype=np.int32)
    segmentation_image = SegmentationImage(segmentation)
    if segmentation.shape != original_sci.shape:
        raise ValueError("Segmentation shape does not match original SCI")

    catalogue_labels = np.asarray(catalogue["label"], dtype=np.int32)
    positive_labels = np.unique(segmentation[segmentation > 0])
    if not np.array_equal(np.sort(catalogue_labels), positive_labels):
        raise ValueError("ECSV labels and positive segmentation labels do not match")

    # Rebuild the exact reference background model from the frozen settings.
    print("\n[1/6] Rebuilding original Background2D model...")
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
    if not np.isfinite(background[valid]).all() or not np.isfinite(background_rms[valid]).all():
        raise FloatingPointError("Recomputed background contains non-finite values on valid pixels")

    observed_median_bkg = float(np.median(background[valid]))
    observed_median_rms = float(np.median(background_rms[valid]))
    expected_median_bkg = float(metadata["background"]["median_background_electrons_per_s_per_pixel"])
    expected_median_rms = float(metadata["background"]["median_background_rms_electrons_per_s_per_pixel"])
    print(f"  Median background: {observed_median_bkg:.12g} e-/s/pixel (metadata {expected_median_bkg:.12g})")
    print(f"  Median background RMS: {observed_median_rms:.12g} e-/s/pixel (metadata {expected_median_rms:.12g})")

    # Reconstruct the filtered detection image so the reference SourceCatalog
    # has the same centroid/morphology/Kron definitions as the saved catalogue.
    print("\n[2/6] Rebuilding fixed reference SourceCatalog...")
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

    reference_catalog = SourceCatalog(
        residual,
        segmentation_image,
        convolved_data=convolved,
        mask=~valid,
        background=background,
        wcs=WCS(sci_header),
        aperture_mask_method="correct",
        kron_params=KRON_PARAMS,
    )
    ref_labels = np.asarray(reference_catalog.labels, dtype=np.int32)
    if not np.array_equal(ref_labels, catalogue_labels):
        raise ValueError("Rebuilt SourceCatalog label order differs from saved ECSV catalogue")

    ref_segment_flux = array_values(reference_catalog.segment_flux)
    ref_kron_flux = array_values(reference_catalog.kron_flux)
    saved_segment_flux = np.asarray(catalogue["segment_flux"], dtype=np.float64)
    saved_kron_flux = np.asarray(catalogue["kron_flux"], dtype=np.float64)

    segment_match = np.allclose(
        ref_segment_flux, saved_segment_flux,
        rtol=args.rtol_catalog_check, atol=args.atol_catalog_check, equal_nan=True,
    )
    kron_match = np.allclose(
        ref_kron_flux, saved_kron_flux,
        rtol=args.rtol_catalog_check, atol=args.atol_catalog_check, equal_nan=True,
    )
    print(f"  Recomputed segment_flux matches saved ECSV: {segment_match}")
    print(f"  Recomputed kron_flux matches saved ECSV:    {kron_match}")
    if not segment_match:
        delta = np.abs(ref_segment_flux - saved_segment_flux)
        finite = np.isfinite(delta)
        max_delta = float(np.max(delta[finite])) if finite.any() else float("nan")
        raise RuntimeError(
            "Reference segment_flux does not reproduce the saved ECSV "
            f"(max absolute difference {max_delta:.6g}). Stop: inspect the original "
            "catalogue convolution/background settings before measuring other images."
        )
    if not kron_match:
        delta = np.abs(ref_kron_flux - saved_kron_flux)
        finite = np.isfinite(delta)
        max_delta = float(np.max(delta[finite])) if finite.any() else float("nan")
        print(
            "  WARNING: Kron flux differs from ECSV (max absolute difference "
            f"{max_delta:.6g}). The pilot will record the rebuilt fixed-reference "
            "Kron measurement; investigate this discrepancy before freezing Kron results."
        )

    # Cache label->row mapping and exact source-footprint pixel coverage.
    max_label = int(positive_labels.max())
    valid_labels = segmentation[valid]
    area_by_label = np.bincount(valid_labels, minlength=max_label + 1)

    groups = load_group_membership(group_path)
    group_specs = make_group_specs(groups)

    # Reference condition is taken from the rebuilt SourceCatalog.
    measurement_by_condition: dict[str, dict[str, np.ndarray]] = {
        "original": {
            "segment_flux": ref_segment_flux.copy(),
            "kron_flux": ref_kron_flux.copy(),
        }
    }

    # Geometric Kron aperture coverage is calculated once because the masks are
    # fixed from the original reference SourceCatalog and the loss mask is shared.
    print("\n[3/6] Calculating fixed source and Kron-aperture coverage...")
    with fits.open(
        MODEL_PATHS["unet"] / stem / f"{stem}_unet_recovered.fits",
        memmap=True,
        lazy_load_hdus=True,
    ) as hdul:
        received_reference = np.asarray(hdul["CHUNK_RECEIVED"].data, dtype=np.uint8) > 0
    received_area_by_label = np.bincount(
        segmentation[valid & received_reference], minlength=max_label + 1
    )
    source_coverage = np.divide(
        received_area_by_label[catalogue_labels],
        area_by_label[catalogue_labels],
        out=np.full(len(catalogue_labels), np.nan, dtype=np.float64),
        where=area_by_label[catalogue_labels] > 0,
    )

    kron_apertures = reference_catalog.kron_aperture
    kron_coverage = np.full(len(catalogue_labels), np.nan, dtype=np.float64)
    for index, aperture in enumerate(kron_apertures):
        kron_coverage[index] = weighted_aperture_coverage(
            aperture, valid, received_reference
        )

    # Damaged SCI is common to all model products. Read it once from the
    # U-Net FITS container; read each recovered SCI from its own model product.
    conditions = [
        ("damaged", "unet", "SCI_DAMAGED"),
        ("unet", "unet", "SCI_RECOVERED"),
        ("nafnet", "nafnet", "SCI_RECOVERED"),
        ("restormer", "restormer", "SCI_RECOVERED"),
    ]

    print("\n[4/6] Measuring damaged and recovered images with fixed reference geometry...")

    for condition_key, artifact_key, ext_name in conditions:
        model_path = MODEL_PATHS[artifact_key] / stem / (
            f"{stem}_{artifact_key}_recovered.fits"
        )
        require_file(model_path, f"{condition_key} FITS source")
        print(
            f"  Processing {condition_key.upper()} "
            f"from {artifact_key.upper()} product..."
        )

        with fits.open(model_path, memmap=True, lazy_load_hdus=True) as hdul:
            for required_ext in [
                ext_name,
                "CHUNK_RECEIVED",
                "RECOVERY_MASK",
            ]:
                if required_ext not in hdul:
                    raise KeyError(f"{required_ext} missing in {model_path}")

            received = np.asarray(
                hdul["CHUNK_RECEIVED"].data, dtype=np.uint8
            ) > 0

            recovery_mask = np.asarray(
                hdul["RECOVERY_MASK"].data, dtype=np.uint8
            ) > 0

            selected_data = native_float32(hdul[ext_name].data)

        if not np.array_equal(received, received_reference):
            raise RuntimeError(
                f"{condition_key}: CHUNK_RECEIVED differs from shared reference mask"
            )

        if not np.array_equal(recovery_mask, valid & ~received):
            raise RuntimeError(
                f"{condition_key}: RECOVERY_MASK does not equal valid & ~received"
            )

        background_subtracted = np.subtract(
            selected_data, background, dtype=np.float32
        )

        data_mask = (~valid) | (~np.isfinite(background_subtracted))
        background_subtracted[data_mask] = np.nan
        background_subtracted = np.ascontiguousarray(
            background_subtracted, dtype=np.float32
        )

        image_catalog = SourceCatalog(
            background_subtracted,
            segmentation_image,
            mask=data_mask,
            background=background,
            detection_catalog=reference_catalog,
            n_threads=1,
        )

        measurement_by_condition[condition_key] = {
            "segment_flux": array_values(image_catalog.segment_flux),
            "kron_flux": array_values(image_catalog.kron_flux),
        }

        image_catalog.release_cache()
        del image_catalog, background_subtracted, selected_data
    # Build per-source CSV.
    print("\n[5/6] Writing per-source, group, and model comparison tables...")
    source_rows: list[dict[str, Any]] = []
    ref_seg = measurement_by_condition["original"]["segment_flux"]
    ref_kron = measurement_by_condition["original"]["kron_flux"]
    for i, row in enumerate(catalogue):
        out: dict[str, Any] = {
            "label": int(row["label"]),
            "x_centroid": float(row["x_centroid"]),
            "y_centroid": float(row["y_centroid"]),
            "area_pixels": int(area_by_label[int(row["label"])]),
            "semimajor_axis_pixels": float(row["semimajor_axis"]),
            "semiminor_axis_pixels": float(row["semiminor_axis"]),
            "orientation_deg": float(row["orientation"]),
            "eccentricity": float(row["eccentricity"]),
            "reference_flags": int(row["flags"]),
            "segment_coverage_received_fraction": float(source_coverage[i]),
            "kron_geometric_coverage_received_fraction": float(kron_coverage[i]),
            "reference_segment_flux_electrons_per_s": float(ref_seg[i]),
            "reference_kron_flux_electrons_per_s": float(ref_kron[i]),
            "saved_catalogue_segment_flux_electrons_per_s": float(saved_segment_flux[i]),
            "saved_catalogue_kron_flux_electrons_per_s": float(saved_kron_flux[i]),
        }
        for condition in ["damaged", "unet", "nafnet", "restormer"]:
            seg_flux = float(measurement_by_condition[condition]["segment_flux"][i])
            kron_flux = float(measurement_by_condition[condition]["kron_flux"][i])
            out[f"{condition}_segment_flux_electrons_per_s"] = seg_flux
            out[f"{condition}_segment_flux_error_pct"] = safe_relative_error(seg_flux, ref_seg[i])
            out[f"{condition}_kron_flux_electrons_per_s"] = kron_flux
            out[f"{condition}_kron_flux_error_pct"] = safe_relative_error(kron_flux, ref_kron[i])
        source_rows.append(out)

    source_csv = output_dir / "source_photometry_pilot.csv"
    write_csv(source_csv, source_rows)

    # Group unions are sums over disjoint segmentation labels. Pair unions are
    # explicitly labeled candidate-pair diagnostics, not total galaxy fluxes.
    group_rows: list[dict[str, Any]] = []
    label_to_index = {int(label): i for i, label in enumerate(catalogue_labels)}
    for group_name, group_kind, labels in group_specs:
        valid_labels_in_group = [label for label in labels if label in label_to_index]
        indices = [label_to_index[label] for label in valid_labels_in_group]
        if not indices:
            continue
        out = {
            "group_id": group_name,
            "group_kind": group_kind,
            "source_count": len(indices),
            "labels": ";".join(map(str, valid_labels_in_group)),
            "segmentation_area_pixels": int(sum(area_by_label[valid_labels_in_group])),
        }
        group_area = int(out["segmentation_area_pixels"])
        group_received_area = int(sum(received_area_by_label[valid_labels_in_group]))
        out["received_segmentation_coverage_fraction"] = (
            group_received_area / group_area if group_area else float("nan")
        )
        for condition in ["original", "damaged", "unet", "nafnet", "restormer"]:
            values = measurement_by_condition[condition]["segment_flux"][indices]
            flux = float(np.nansum(values)) if np.isfinite(values).any() else float("nan")
            out[f"{condition}_segment_flux_electrons_per_s"] = flux
            if condition != "original":
                out[f"{condition}_segment_flux_error_pct"] = safe_relative_error(
                    flux, out["original_segment_flux_electrons_per_s"]
                ) if "original_segment_flux_electrons_per_s" in out else float("nan")
            if condition == "original":
                out["original_segment_flux_electrons_per_s"] = flux
        for condition in ["damaged", "unet", "nafnet", "restormer"]:
            flux = out[f"{condition}_segment_flux_electrons_per_s"]
            out[f"{condition}_segment_flux_error_pct"] = safe_relative_error(
                flux, out["original_segment_flux_electrons_per_s"]
            )
        group_rows.append(out)

    group_csv = output_dir / "group_photometry_pilot.csv"
    write_csv(group_csv, group_rows)

    model_rows: list[dict[str, Any]] = []
    for model in ["unet", "nafnet", "restormer"]:
        for measure in ["segment_flux", "kron_flux"]:
            stats = summarize_flux_errors(
                measurement_by_condition["original"][measure],
                measurement_by_condition[model][measure],
            )
            row = {"model": model, "measurement": measure, **stats}
            model_rows.append(row)
    model_csv = output_dir / "model_photometry_summary.csv"
    write_csv(model_csv, model_rows)

    # Cache the reference background model as a reproducible FITS artifact.
    background_path = output_dir / "reference_background_model.fits"
    if background_path.exists() and not args.force:
        raise FileExistsError(f"Refusing to overwrite {background_path}; use --force")
    background_hdul = fits.HDUList([
        fits.PrimaryHDU(),
        fits.ImageHDU(background, name="BACKGROUND"),
        fits.ImageHDU(background_rms, name="BACKGROUND_RMS"),
    ])
    background_hdul.writeto(background_path, overwrite=True, checksum=True)

    # Diagnostic plots.
    print("\n[6/6] Creating diagnostic plots and run manifest...")
    fig, ax = plt.subplots(figsize=(10, 6))
    plot_models = ["unet", "nafnet", "restormer"]
    x = np.arange(len(plot_models))
    width = 0.34
    seg_medians = [
        summarize_flux_errors(ref_seg, measurement_by_condition[m]["segment_flux"])["median_absolute_error_pct"]
        for m in plot_models
    ]
    kron_medians = [
        summarize_flux_errors(ref_kron, measurement_by_condition[m]["kron_flux"])["median_absolute_error_pct"]
        for m in plot_models
    ]
    ax.bar(x - width / 2, seg_medians, width, label="Segmentation footprint")
    ax.bar(x + width / 2, kron_medians, width, label="Fixed Kron aperture")
    ax.set_xticks(x, [m.upper() for m in plot_models])
    ax.set_ylabel("Median absolute flux error (%)")
    ax.set_title("Stage B pilot: source-flux recovery error")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "model_flux_error_comparison.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    for model in plot_models:
        error = np.abs(np.asarray([
            row[f"{model}_segment_flux_error_pct"] for row in source_rows
        ], dtype=np.float64))
        coverage = source_coverage * 100.0
        good = np.isfinite(error) & np.isfinite(coverage)
        ax.scatter(coverage[good], error[good], s=10, alpha=0.35, label=model.upper())
    ax.set_xlabel("Received coverage of source segmentation (%)")
    ax.set_ylabel("Absolute recovered segment-flux error (%)")
    ax.set_title("Source-flux error versus received source coverage")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "coverage_vs_flux_error.png", dpi=180)
    plt.close(fig)

    manifest = {
        "observation": f"{stem}.fits",
        "science_unit": bunit,
        "image_shape_yx": list(original_sci.shape),
        "valid_pixel_rule": "finite(SCI) & finite(WHT) & (WHT > 0)",
        "valid_pixel_count": int(valid.sum()),
        "source_count": int(len(catalogue)),
        "segmentation_positive_labels": int(len(positive_labels)),
        "segmentation_assigned_pixels": int(np.count_nonzero(segmentation > 0)),
        "reference_background": {
            "estimator": "Background2D + MedianBackground",
            "box_size_yx": list(BACKGROUND_BOX),
            "filter_size_yx": list(BACKGROUND_FILTER),
            "exclude_percentile": BACKGROUND_EXCLUDE_PERCENTILE,
            "sigma_clip_sigma": SIGMA_CLIP,
            "sigma_clip_maxiters": SIGMA_CLIP_MAXITERS,
            "median_electrons_per_s_per_pixel": observed_median_bkg,
            "median_rms_electrons_per_s_per_pixel": observed_median_rms,
            "metadata_median_background_match": bool(np.isclose(observed_median_bkg, expected_median_bkg, rtol=1e-5, atol=1e-7)),
            "metadata_median_rms_match": bool(np.isclose(observed_median_rms, expected_median_rms, rtol=1e-5, atol=1e-7)),
        },
        "fixed_reference_geometry": {
            "segmentation": str(segmentation_path.relative_to(ROOT)),
            "centroids_and_morphology_source": str(catalogue_path.relative_to(ROOT)),
            "source_catalog_kron_params": list(KRON_PARAMS),
            "aperture_mask_method": "correct",
            "same_detection_catalog_used_for_all_conditions": True,
        },
        "catalogue_reproduction": {
            "segment_flux_matches_saved_catalogue": bool(segment_match),
            "kron_flux_matches_saved_catalogue": bool(kron_match),
            "kron_match_warning_if_false": "Inspect original convolution and SourceCatalog settings before freezing Kron results.",
        },
        "conditions": ["original", "damaged", "unet", "nafnet", "restormer"],
        "damaged_flux_policy": "Raw partial flux on received pixels only; never divide by coverage.",
        "coverage_policy": "Report valid segmentation-pixel coverage and fractional Kron-aperture geometric coverage separately.",
        "uncertainty_policy": "No photometric uncertainty reported; no validated error map supplied and WHT semantics not assumed.",
        "flux_interpretation": "Background-subtracted segment and fixed-reference Kron aperture sums in ELECTRONS/S; not aperture-corrected total astrophysical flux or calibrated magnitude.",
        "outputs": {
            "source_csv": source_csv.name,
            "group_csv": group_csv.name,
            "model_summary_csv": model_csv.name,
            "background_fits": background_path.name,
            "model_flux_error_plot": "model_flux_error_comparison.png",
            "coverage_plot": "coverage_vs_flux_error.png",
        },
    }
    (output_dir / "photometry_run_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    print("\n========== PILOT PHOTOMETRY COMPLETE ==========")
    print("Sources:", len(source_rows))
    print("Group summaries:", len(group_rows))
    print("Segment flux reproduces ECSV:", segment_match)
    print("Kron flux reproduces ECSV:", kron_match)
    print("Outputs:")
    for path in sorted(output_dir.iterdir()):
        print(f"  {path.name} ({path.stat().st_size:,} bytes)")
    print("\nReview model_photometry_summary.csv before interpreting model rankings.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
