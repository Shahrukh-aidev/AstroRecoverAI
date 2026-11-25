#!/usr/bin/env python
"""Build validation-only, model-disagreement uncertainty maps for AstroRecoverAI Stage C.

The uncertainty proxy is the population standard deviation (ddof=0) across the
U-Net, NAFNet and Restormer predictions in asinh-normalized SCI space. It is
compared with (1) absolute error of the three-model mean and (2) mean absolute
error of the individual models. Correlations and ranking metrics are computed
on a deterministic random sample per observation; uncertainty-decile summaries
use all evaluated pixels.

No model is trained or modified. No Stage A FITS product or frozen test data is
modified or read.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits
from scipy.stats import spearmanr, rankdata


ROOT = Path(__file__).resolve().parents[1]
MODELS = ("unet", "nafnet", "restormer")
DEFAULT_SPLIT = ROOT / "data" / "splits" / "val.txt"
DEFAULT_IMAGE_DIR = ROOT / "data" / "raw" / "HAGS" / "images"
DEFAULT_VALIDATION_DIR = ROOT / "outputs" / "stage_c_validation"
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "stage_c_uncertainty"
DEFAULT_REPORT_DIR = ROOT / "reports" / "stage_c_uncertainty"
EXPECTED_ASINH_SCALE = 0.01584292672164738


def read_names(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(f"Split file not found: {path}")
    names = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if not names:
        raise ValueError(f"Split file is empty: {path}")
    if len(names) != len(set(names)):
        raise ValueError(f"Split contains duplicate filenames: {path}")
    return names


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def json_number(value: float | int | np.number | None) -> float | int | None:
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def binary_auc(scores: np.ndarray, labels: np.ndarray) -> float | None:
    """ROC-AUC via the Mann-Whitney rank statistic; returns None if one class is absent."""
    labels = np.asarray(labels, dtype=bool)
    positives = int(labels.sum())
    negatives = int(labels.size - positives)
    if positives == 0 or negatives == 0:
        return None
    ranks = rankdata(np.asarray(scores, dtype=np.float64), method="average")
    auc = (float(ranks[labels].sum()) - positives * (positives + 1) / 2.0) / (positives * negatives)
    return float(auc)


def average_precision(scores: np.ndarray, labels: np.ndarray) -> float | None:
    """Average precision for a binary target, with higher scores ranked first."""
    labels = np.asarray(labels, dtype=bool)
    positives = int(labels.sum())
    if positives == 0 or positives == labels.size:
        return None
    order = np.argsort(np.asarray(scores), kind="mergesort")[::-1]
    ranked = labels[order].astype(np.float64)
    precision = np.cumsum(ranked) / (np.arange(ranked.size, dtype=np.float64) + 1.0)
    return float(precision[ranked.astype(bool)].mean())


def safe_spearman(x: np.ndarray, y: np.ndarray) -> tuple[float | None, float | None]:
    if x.size < 3 or np.all(x == x[0]) or np.all(y == y[0]):
        return None, None
    result = spearmanr(x, y)
    return json_number(result.statistic), json_number(result.pvalue)


def load_one_model_product(
    path: Path,
    *,
    expected_shape: tuple[int, int],
    expected_mask: np.ndarray | None,
    expected_received: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with fits.open(path, memmap=True, lazy_load_hdus=True) as hdul:
        needed = {"SCI", "SCI_RECOVERED", "CHUNK_RECEIVED", "RECOVERY_MASK"}
        available = {str(hdu.name).upper() for hdu in hdul}
        absent = needed - available
        if absent:
            raise ValueError(f"{path}: missing HDUs {sorted(absent)}")

        original_in_product = np.asarray(hdul["SCI"].data)
        recovered_hdu = hdul["SCI_RECOVERED"]
        recovered_shape = tuple(recovered_hdu.data.shape)
        if recovered_shape != expected_shape:
            raise ValueError(f"{path}: shape {recovered_shape} != original {expected_shape}")

        mask = np.asarray(hdul["RECOVERY_MASK"].data, dtype=bool).copy()
        received = np.asarray(hdul["CHUNK_RECEIVED"].data, dtype=bool).copy()
        if expected_mask is not None and not np.array_equal(mask, expected_mask):
            raise ValueError(f"{path}: RECOVERY_MASK differs across models")
        if expected_received is not None and not np.array_equal(received, expected_received):
            raise ValueError(f"{path}: CHUNK_RECEIVED differs across models")

        if not np.isfinite(np.asarray(recovered_hdu.data)[mask]).all():
            raise FloatingPointError(f"{path}: non-finite reconstructed SCI values")
        recovered_values = np.asarray(recovered_hdu.data[mask], dtype=np.float64).copy()
        scale = float(recovered_hdu.header.get("ARCSCALE", np.nan))

        # SCI in each output must still be the untouched original SCI plane.
        # The caller compares to the source file after it is loaded.
        original_copy = np.asarray(original_in_product, dtype=np.float32).copy()

    return recovered_values, mask, received, scale, original_copy


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--image-dir", type=Path, default=DEFAULT_IMAGE_DIR)
    parser.add_argument("--validation-dir", type=Path, default=DEFAULT_VALIDATION_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--sample-size", type=int, default=50000,
                        help="Maximum pixels per observation for rank/correlation metrics")
    parser.add_argument("--seed", type=int, default=20261124)
    args = parser.parse_args()

    if args.sample_size < 1000:
        raise ValueError("sample-size must be at least 1000")
    names = read_names(args.split)
    if len(names) != 24:
        raise ValueError(f"Expected the frozen 24-observation validation split, found {len(names)}")

    maps_dir = args.output_dir / "maps"
    maps_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)

    observation_rows: list[dict[str, Any]] = []
    decile_rows: list[dict[str, Any]] = []

    print("=" * 78)
    print("ASTRORECOVERAI STAGE C2: VALIDATION UNCERTAINTY ANALYSIS")
    print("=" * 78)
    print(f"Observations: {len(names)}")
    print(f"Models: {', '.join(MODELS)}")
    print("Uncertainty: population standard deviation across 3 model predictions")
    print("Space: asinh(SCI / scale)")
    print(f"Sample per observation for correlations/ranking metrics: {args.sample_size:,}")
    print("Decile summaries: all reconstructed valid pixels")

    for obs_index, filename in enumerate(names, start=1):
        stem = Path(filename).stem
        source_path = args.image_dir / filename
        if not source_path.is_file():
            raise FileNotFoundError(source_path)

        with fits.open(source_path, memmap=True) as source:
            if "SCI" not in source or "WHT" not in source:
                raise ValueError(f"{source_path}: SCI/WHT extensions are required")
            original = np.asarray(source["SCI"].data, dtype=np.float32).copy()
            weight = np.asarray(source["WHT"].data, dtype=np.float32).copy()
            source_bunit = str(source["SCI"].header.get("BUNIT", "")).strip().upper()

        shape = tuple(original.shape)
        valid = np.isfinite(original) & np.isfinite(weight) & (weight > 0)
        predictions: list[np.ndarray] = []
        shared_mask: np.ndarray | None = None
        shared_received: np.ndarray | None = None
        scales: list[float] = []

        for model in MODELS:
            product = (
                args.validation_dir / model / stem /
                f"{stem}_{model}_recovered.fits"
            )
            summary_path = product.parent / "summary.json"
            if not summary_path.is_file():
                raise FileNotFoundError(summary_path)
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            summary_scale = float(summary["normalization"]["scale"])

            values_sci, mask, received, header_scale, product_original = load_one_model_product(
                product,
                expected_shape=shape,
                expected_mask=shared_mask,
                expected_received=shared_received,
            )
            if not np.array_equal(product_original, original, equal_nan=True):
                raise AssertionError(f"{product}: SCI extension differs from source SCI")
            if shared_mask is None:
                shared_mask = mask.copy()
                shared_received = received.copy()
            if not np.any(mask):
                raise ValueError(f"{product}: empty recovery mask")
            if np.any(mask & ~valid):
                raise AssertionError(f"{product}: recovery mask includes invalid SCI/WHT pixels")
            if not np.isfinite(values_sci).all():
                raise FloatingPointError(f"{product}: reconstructed SCI values are non-finite")
            if not math.isfinite(header_scale) or header_scale <= 0:
                header_scale = summary_scale
            if not math.isclose(header_scale, summary_scale, rel_tol=1e-12, abs_tol=0.0):
                raise ValueError(f"{product}: ARCSCALE differs from summary normalization scale")
            scales.append(header_scale)
            prediction_norm = np.arcsinh(values_sci / header_scale).astype(np.float32)
            if not np.isfinite(prediction_norm).all():
                raise FloatingPointError(f"{product}: normalized reconstructed values are non-finite")
            predictions.append(prediction_norm)
            del values_sci, prediction_norm, product_original, mask, received

        assert shared_mask is not None
        assert shared_received is not None
        if not np.allclose(scales, EXPECTED_ASINH_SCALE, rtol=1e-12, atol=0.0):
            raise ValueError(f"{stem}: unexpected normalization scale(s): {scales}")
        scale = scales[0]
        target_norm = np.arcsinh(original[shared_mask].astype(np.float64) / scale).astype(np.float32)
        if not np.isfinite(target_norm).all():
            raise FloatingPointError(f"{stem}: target normalization produced non-finite values")
        if target_norm.size != predictions[0].size:
            raise AssertionError(f"{stem}: target/prediction vector lengths differ")

        pred_stack = np.stack(predictions, axis=0).astype(np.float32, copy=False)
        ensemble_mean = np.mean(pred_stack, axis=0, dtype=np.float32)
        uncertainty = np.std(pred_stack, axis=0, ddof=0, dtype=np.float32)
        ensemble_abs_error = np.abs(ensemble_mean - target_norm)
        member_abs_error = np.mean(np.abs(pred_stack - target_norm[None, :]), axis=0, dtype=np.float32)

        if not (np.isfinite(uncertainty).all() and np.isfinite(ensemble_abs_error).all()
                and np.isfinite(member_abs_error).all()):
            raise FloatingPointError(f"{stem}: non-finite uncertainty/error statistics")

        n_pixels = int(uncertainty.size)
        rng = np.random.default_rng(np.random.SeedSequence([args.seed, obs_index]))
        sample_n = min(args.sample_size, n_pixels)
        sample_idx = rng.choice(n_pixels, size=sample_n, replace=False)
        sample_u = uncertainty[sample_idx].astype(np.float64)
        sample_ensemble_error = ensemble_abs_error[sample_idx].astype(np.float64)
        sample_member_error = member_abs_error[sample_idx].astype(np.float64)

        rho_ensemble, p_ensemble = safe_spearman(sample_u, sample_ensemble_error)
        rho_member, p_member = safe_spearman(sample_u, sample_member_error)

        high_error_threshold = float(np.quantile(ensemble_abs_error, 0.90))
        sample_high_error = sample_ensemble_error >= high_error_threshold
        auc = binary_auc(sample_u, sample_high_error)
        ap = average_precision(sample_u, sample_high_error)
        top_n = max(1, int(math.ceil(0.10 * sample_n)))
        top_uncertainty_indices = np.argpartition(sample_u, sample_n - top_n)[-top_n:]
        precision_top10 = float(sample_high_error[top_uncertainty_indices].mean())

        # Per-observation uncertainty deciles. All pixels contribute; quantile
        # thresholds are estimated separately within each validation observation.
        edges = np.quantile(uncertainty, np.linspace(0.0, 1.0, 11))
        bin_ids = np.searchsorted(edges[1:-1], uncertainty, side="right")
        for decile in range(10):
            selected = bin_ids == decile
            count = int(selected.sum())
            if count == 0:
                decile_rows.append({
                    "observation": filename, "uncertainty_decile": decile + 1,
                    "pixel_count": 0, "mean_uncertainty": None,
                    "median_uncertainty": None, "mean_ensemble_abs_error": None,
                    "median_ensemble_abs_error": None,
                    "mean_member_abs_error": None,
                    "high_error_fraction": None,
                })
                continue
            decile_rows.append({
                "observation": filename,
                "uncertainty_decile": decile + 1,
                "pixel_count": count,
                "mean_uncertainty": float(np.mean(uncertainty[selected], dtype=np.float64)),
                "median_uncertainty": float(np.median(uncertainty[selected])),
                "mean_ensemble_abs_error": float(np.mean(ensemble_abs_error[selected], dtype=np.float64)),
                "median_ensemble_abs_error": float(np.median(ensemble_abs_error[selected])),
                "mean_member_abs_error": float(np.mean(member_abs_error[selected], dtype=np.float64)),
                "high_error_fraction": float(np.mean(ensemble_abs_error[selected] >= high_error_threshold)),
            })

        map_path = maps_dir / f"{stem}_uncertainty.npz"
        if map_path.exists():
            raise FileExistsError(f"Refusing to overwrite an existing uncertainty map: {map_path}")
        packed_mask = np.packbits(shared_mask.ravel(order="C"), bitorder="little")
        np.savez_compressed(
            map_path,
            uncertainty_std_asinh=uncertainty.astype(np.float32, copy=False),
            recovery_mask_packed=packed_mask,
            shape=np.asarray(shape, dtype=np.int32),
            flatten_order=np.asarray("C"),
            uncertainty_definition=np.asarray("population standard deviation across unet, nafnet, restormer"),
        )

        row = {
            "observation": filename,
            "height": shape[0],
            "width": shape[1],
            "reconstructed_valid_pixels": n_pixels,
            "spearman_uncertainty_vs_ensemble_mean_abs_error": rho_ensemble,
            "spearman_pvalue_ensemble_mean_abs_error": p_ensemble,
            "spearman_uncertainty_vs_mean_member_abs_error": rho_member,
            "spearman_pvalue_mean_member_abs_error": p_member,
            "roc_auc_top10pct_ensemble_error": auc,
            "average_precision_top10pct_ensemble_error": ap,
            "precision_high_error_in_top10pct_uncertainty": precision_top10,
            "sample_high_error_prevalence": float(sample_high_error.mean()),
            "uncertainty_median": float(np.median(uncertainty)),
            "uncertainty_p90": float(np.quantile(uncertainty, 0.90)),
            "uncertainty_p99": float(np.quantile(uncertainty, 0.99)),
            "ensemble_mean_abs_error_mean": float(np.mean(ensemble_abs_error, dtype=np.float64)),
            "ensemble_mean_abs_error_p90": float(np.quantile(ensemble_abs_error, 0.90)),
            "mean_member_abs_error_mean": float(np.mean(member_abs_error, dtype=np.float64)),
            "high_error_threshold_p90": high_error_threshold,
            "correlation_sample_size": sample_n,
            "uncertainty_map": str(map_path),
            "sci_bunit": source_bunit,
        }
        observation_rows.append(row)

        print(
            f"[{obs_index:02d}/{len(names)}] {stem}: "
            f"pixels={n_pixels:,}; rho={rho_ensemble}; AUC={auc}; "
            f"top10%-unc precision={precision_top10:.3f}"
        )

        del original, weight, valid, predictions, pred_stack, target_norm
        del ensemble_mean, uncertainty, ensemble_abs_error, member_abs_error
        del sample_idx, sample_u, sample_ensemble_error, sample_member_error
        del sample_high_error, bin_ids, packed_mask
        gc.collect()

    write_csv(args.report_dir / "observation_uncertainty_metrics.csv", observation_rows)
    write_csv(args.report_dir / "uncertainty_deciles_by_observation.csv", decile_rows)

    metric_keys = [
        "spearman_uncertainty_vs_ensemble_mean_abs_error",
        "spearman_uncertainty_vs_mean_member_abs_error",
        "roc_auc_top10pct_ensemble_error",
        "average_precision_top10pct_ensemble_error",
        "precision_high_error_in_top10pct_uncertainty",
    ]
    aggregate: dict[str, Any] = {
        "stage": "C2 validation-only uncertainty analysis",
        "observations": len(names),
        "models": list(MODELS),
        "uncertainty_definition": "Population standard deviation (ddof=0) across the three deterministic model predictions in asinh(SCI/scale) space.",
        "primary_error_target": "Absolute error of the arithmetic mean of the three model predictions against the known original SCI target, in asinh-normalized space.",
        "secondary_error_target": "Mean absolute error of the three individual model predictions against the same target.",
        "correlation_and_ranking_metrics": f"Deterministic random sample of up to {args.sample_size} reconstructed pixels per observation.",
        "uncertainty_deciles": "Computed from all reconstructed valid pixels separately within each observation.",
        "test_split_used": False,
        "metrics_macro_across_observations": {},
        "observations_with_positive_spearman_primary": sum(
            row["spearman_uncertainty_vs_ensemble_mean_abs_error"] is not None
            and row["spearman_uncertainty_vs_ensemble_mean_abs_error"] > 0
            for row in observation_rows
        ),
        "observations_with_auc_above_chance": sum(
            row["roc_auc_top10pct_ensemble_error"] is not None
            and row["roc_auc_top10pct_ensemble_error"] > 0.5
            for row in observation_rows
        ),
        "caution": "Three-model disagreement is an empirical uncertainty proxy, not a calibrated probability of pixel error or a pure epistemic-uncertainty estimate. Validation results must not be presented as test performance.",
    }
    for key in metric_keys:
        values = np.asarray([
            float(row[key]) for row in observation_rows if row[key] is not None
        ], dtype=np.float64)
        aggregate["metrics_macro_across_observations"][key] = {
            "n_observations": int(values.size),
            "mean": json_number(values.mean()) if values.size else None,
            "median": json_number(np.median(values)) if values.size else None,
            "min": json_number(values.min()) if values.size else None,
            "max": json_number(values.max()) if values.size else None,
        }

    aggregate_path = args.report_dir / "uncertainty_validation_summary.json"
    aggregate_path.write_text(json.dumps(aggregate, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    # Macro decile profile: average each per-observation decile metric, avoiding
    # a handful of large images dominating the validation summary.
    macro_deciles: list[dict[str, Any]] = []
    for decile in range(1, 11):
        rows = [row for row in decile_rows if row["uncertainty_decile"] == decile and row["pixel_count"] > 0]
        profile: dict[str, Any] = {"uncertainty_decile": decile, "observations": len(rows)}
        for key in [
            "mean_uncertainty", "median_uncertainty", "mean_ensemble_abs_error",
            "median_ensemble_abs_error", "mean_member_abs_error", "high_error_fraction",
        ]:
            values = np.asarray([float(row[key]) for row in rows if row[key] is not None], dtype=np.float64)
            profile[f"macro_{key}"] = json_number(values.mean()) if values.size else None
        macro_deciles.append(profile)
    write_csv(args.report_dir / "uncertainty_decile_macro_profile.csv", macro_deciles)

    protocol = {
        "split": str(args.split),
        "validation_output_dir": str(args.validation_dir),
        "map_storage": "One compressed NPZ per observation. uncertainty_std_asinh stores values in C-order at RECOVERY_MASK==1; recovery_mask_packed and shape reconstruct the 2D map.",
        "normalization": {"transform": "asinh(SCI / scale)", "scale": EXPECTED_ASINH_SCALE, "unit": "dimensionless normalized space"},
        "mask_policy": "Only originally-valid pixels in simulated missing chunks (RECOVERY_MASK==1) are scored.",
        "models": list(MODELS),
        "sample_size": args.sample_size,
        "sample_seed": args.seed,
        "outputs": [
            "outputs/stage_c_uncertainty/maps/*_uncertainty.npz",
            "reports/stage_c_uncertainty/observation_uncertainty_metrics.csv",
            "reports/stage_c_uncertainty/uncertainty_deciles_by_observation.csv",
            "reports/stage_c_uncertainty/uncertainty_decile_macro_profile.csv",
            "reports/stage_c_uncertainty/uncertainty_validation_summary.json",
        ],
    }
    (args.report_dir / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")

    print("\n" + "=" * 78)
    print("STAGE C2 COMPLETE")
    print("=" * 78)
    print(f"Uncertainty maps: {len(observation_rows)}/{len(names)}")
    print(f"Metrics: {args.report_dir / 'observation_uncertainty_metrics.csv'}")
    print(f"Deciles: {args.report_dir / 'uncertainty_deciles_by_observation.csv'}")
    print(f"Summary: {aggregate_path}")
    print("\nMacro validation metrics:")
    for key, stats in aggregate["metrics_macro_across_observations"].items():
        print(f"  {key}: mean={stats['mean']}; median={stats['median']}")
    print(
        "\nPositive primary Spearman observations: "
        f"{aggregate['observations_with_positive_spearman_primary']}/{len(names)}"
    )
    print(
        "AUC above chance observations: "
        f"{aggregate['observations_with_auc_above_chance']}/{len(names)}"
    )
    print("\nNOTE: Validation-only diagnostic. Do not use these values as test-set results.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
