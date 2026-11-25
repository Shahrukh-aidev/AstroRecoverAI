#!/usr/bin/env python
"""Evaluate Stage C chunk disagreement against each model's validation error."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import numpy as np
from astropy.io import fits
from scipy.stats import rankdata, spearmanr


ROOT = Path(__file__).resolve().parents[1]

MODELS = ("unet", "nafnet", "restormer")
TARGETS = (*MODELS, "ensemble")

CHUNK_SIZE = 32
ASINH_SCALE = 0.01584292672164738
MIN_PIXELS_PER_CHUNK = 128
BUDGETS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30)

DEFAULT_SPLIT = ROOT / "data" / "splits" / "val.txt"
DEFAULT_IMAGE_DIR = ROOT / "data" / "raw" / "HAGS" / "images"
DEFAULT_VALIDATION_DIR = ROOT / "outputs" / "stage_c_validation"
DEFAULT_MAP_DIR = ROOT / "outputs" / "stage_c_uncertainty" / "maps"

DEFAULT_REPORT_DIR = (
    ROOT / "reports" / "stage_c_uncertainty" /
    "model_specific_chunk_analysis_v1"
)


def read_names(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(path)

    names = [
        line.strip()
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]

    if len(names) != 24 or len(names) != len(set(names)):
        raise ValueError(
            f"Expected 24 unique validation observations; found {len(names)}"
        )

    return names


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty CSV: {path}")

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_uncertainty_map(
    path: Path,
    expected_shape: tuple[int, int],
    expected_mask: np.ndarray,
) -> np.ndarray:

    if not path.is_file():
        raise FileNotFoundError(path)

    with np.load(path, allow_pickle=False) as archive:
        stored_shape = tuple(int(v) for v in archive["shape"].tolist())
        flatten_order = str(archive["flatten_order"].item())

        if stored_shape != expected_shape:
            raise ValueError(f"{path}: image shape mismatch")

        if flatten_order != "C":
            raise ValueError(f"{path}: unexpected flatten order")

        packed = archive["recovery_mask_packed"].copy()
        uncertainty = archive["uncertainty_std_asinh"].astype(
            np.float32, copy=True
        )

    total_pixels = expected_shape[0] * expected_shape[1]

    unpacked = np.unpackbits(
        packed,
        count=total_pixels,
        bitorder="little",
    )

    stored_mask = unpacked.reshape(expected_shape).astype(bool)

    if not np.array_equal(stored_mask, expected_mask):
        raise ValueError(f"{path}: uncertainty map mask mismatch")

    if uncertainty.size != int(expected_mask.sum()):
        raise ValueError(f"{path}: uncertainty vector length mismatch")

    if not np.isfinite(uncertainty).all():
        raise FloatingPointError(f"{path}: non-finite uncertainty")

    return uncertainty


def make_chunk_p90(
    uncertainty: np.ndarray,
    inverse: np.ndarray,
    chunk_count: int,
) -> np.ndarray:

    order = np.argsort(inverse, kind="stable")
    sorted_ids = inverse[order]

    boundaries = np.r_[
        0,
        np.flatnonzero(np.diff(sorted_ids)) + 1,
        len(order),
    ]

    result = np.empty(chunk_count, dtype=np.float64)

    for i, (start, end) in enumerate(
        zip(boundaries[:-1], boundaries[1:])
    ):
        values = uncertainty[order[start:end]]
        result[i] = np.quantile(values, 0.90)

    return result


def ranking_metrics(
    score: np.ndarray,
    error: np.ndarray,
) -> dict:

    if score.size != error.size or score.size < 20:
        raise ValueError("Invalid chunk-level metric arrays")

    if not (
        np.isfinite(score).all() and
        np.isfinite(error).all()
    ):
        raise FloatingPointError("Non-finite metric values")

    threshold = float(np.quantile(error, 0.90))
    labels = error >= threshold

    positives = int(labels.sum())
    negatives = int(labels.size - positives)

    if positives == 0 or negatives == 0:
        raise ValueError("High-error target has only one class")

    auc_ranks = rankdata(score, method="average")

    auc = (
        float(auc_ranks[labels].sum()) -
        positives * (positives + 1) / 2.0
    ) / (positives * negatives)

    order = np.argsort(-score, kind="mergesort")
    ranked_labels = labels[order].astype(np.float64)

    precision_curve = (
        np.cumsum(ranked_labels) /
        np.arange(1, score.size + 1, dtype=np.float64)
    )

    average_precision = float(
        precision_curve[ranked_labels.astype(bool)].mean()
    )

    top_count = max(1, math.ceil(0.10 * score.size))
    top_labels = ranked_labels[:top_count]

    precision_at_top10 = float(top_labels.mean())
    recall_at_top10 = float(top_labels.sum() / positives)

    rho = float(spearmanr(score, error).statistic)

    return {
        "high_error_threshold_p90": threshold,
        "high_error_prevalence": float(labels.mean()),
        "spearman": rho if math.isfinite(rho) else None,
        "roc_auc": float(auc),
        "average_precision": average_precision,
        "precision_at_top10": precision_at_top10,
        "recall_at_top10": recall_at_top10,
    }


def budget_metrics(
    score: np.ndarray,
    error: np.ndarray,
    budget: float,
) -> dict:

    threshold = float(np.quantile(error, 0.90))
    labels = error >= threshold

    ordered_indices = np.argsort(-score, kind="mergesort")

    total_chunks = score.size
    selected_count = max(1, math.ceil(total_chunks * budget))

    selected_indices = ordered_indices[:selected_count]
    selected_labels = labels[selected_indices]

    total_positive = int(labels.sum())
    selected_positive = int(selected_labels.sum())

    prevalence = float(labels.mean())
    precision = float(selected_labels.mean())
    recall = float(selected_positive / total_positive)

    overall_mean_error = float(error.mean())
    selected_mean_error = float(error[selected_indices].mean())

    error_ratio = (
        selected_mean_error / overall_mean_error
        if overall_mean_error != 0 else None
    )

    return {
        "selection_budget": budget,
        "eligible_chunks": int(total_chunks),
        "selected_chunks": int(selected_count),
        "high_error_prevalence": prevalence,
        "precision": precision,
        "recall": recall,
        "precision_lift_over_random": (
            precision / prevalence if prevalence > 0 else None
        ),
        "recall_lift_over_random": recall / budget,
        "mean_error_selected": selected_mean_error,
        "mean_error_all_chunks": overall_mean_error,
        "selected_to_overall_error_ratio": error_ratio,
    }


def macro_summary(
    rows: list[dict],
    group_keys: tuple[str, ...],
    metric_keys: tuple[str, ...],
) -> list[dict]:

    groups = defaultdict(list)

    for row in rows:
        key = tuple(row[k] for k in group_keys)
        groups[key].append(row)

    output = []

    for key, group in sorted(groups.items(), key=lambda item: str(item[0])):

        result = {
            name: value
            for name, value in zip(group_keys, key)
        }

        result["observations"] = len(group)

        for metric in metric_keys:
            values = [
                float(row[metric])
                for row in group
                if row.get(metric) is not None
            ]

            result[f"macro_mean_{metric}"] = (
                mean(values) if values else None
            )

            result[f"macro_median_{metric}"] = (
                median(values) if values else None
            )

            result[f"macro_min_{metric}"] = (
                min(values) if values else None
            )

            result[f"macro_max_{metric}"] = (
                max(values) if values else None
            )

        output.append(result)

    return output


def main() -> int:

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--image-dir", type=Path, default=DEFAULT_IMAGE_DIR)
    parser.add_argument(
        "--validation-dir", type=Path, default=DEFAULT_VALIDATION_DIR
    )
    parser.add_argument("--map-dir", type=Path, default=DEFAULT_MAP_DIR)
    parser.add_argument(
        "--report-dir", type=Path, default=DEFAULT_REPORT_DIR
    )

    args = parser.parse_args()

    if args.report_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing report directory: "
            f"{args.report_dir}"
        )

    names = read_names(args.split)
    args.report_dir.mkdir(parents=True)

    ranking_rows = []
    budget_rows = []
    chunk_rows = []

    print("=" * 78)
    print("STAGE C: MODEL-SPECIFIC CHUNK ERROR ANALYSIS")
    print("=" * 78)
    print(f"Validation observations: {len(names)}")
    print(f"Models: {', '.join(MODELS)}")
    print(f"Targets: {', '.join(TARGETS)}")
    print(f"Transmission chunk: {CHUNK_SIZE}x{CHUNK_SIZE}")
    print(f"Minimum reconstructed valid pixels/chunk: {MIN_PIXELS_PER_CHUNK}")
    print("Test split: NOT USED")

    for obs_index, filename in enumerate(names, start=1):

        stem = Path(filename).stem
        source_path = args.image_dir / filename

        if not source_path.is_file():
            raise FileNotFoundError(source_path)

        with fits.open(source_path, memmap=True) as source:
            if "SCI" not in source or "WHT" not in source:
                raise ValueError(f"{source_path}: SCI/WHT missing")

            original = np.asarray(
                source["SCI"].data, dtype=np.float32
            ).copy()

            weight = np.asarray(
                source["WHT"].data, dtype=np.float32
            ).copy()

        shape = tuple(original.shape)
        height, width = shape

        valid = (
            np.isfinite(original) &
            np.isfinite(weight) &
            (weight > 0)
        )

        shared_mask = None
        predictions = {}

        for model in MODELS:

            product = (
                args.validation_dir / model / stem /
                f"{stem}_{model}_recovered.fits"
            )

            if not product.is_file():
                raise FileNotFoundError(product)

            with fits.open(
                product, memmap=True, lazy_load_hdus=True
            ) as hdul:

                required = {"SCI_RECOVERED", "RECOVERY_MASK"}

                available = {
                    str(hdu.name).upper() for hdu in hdul
                }

                missing = required - available

                if missing:
                    raise ValueError(
                        f"{product}: missing HDUs {sorted(missing)}"
                    )

                recovered = hdul["SCI_RECOVERED"]
                mask = np.asarray(
                    hdul["RECOVERY_MASK"].data,
                    dtype=bool,
                ).copy()

                if tuple(recovered.data.shape) != shape:
                    raise ValueError(
                        f"{product}: recovered image shape mismatch"
                    )

                if np.any(mask & ~valid):
                    raise ValueError(
                        f"{product}: recovery mask includes invalid pixels"
                    )

                if shared_mask is None:
                    shared_mask = mask.copy()
                elif not np.array_equal(mask, shared_mask):
                    raise ValueError(
                        f"{stem}: recovery masks differ across models"
                    )

                scale = float(
                    recovered.header.get("ARCSCALE", np.nan)
                )

                if not math.isfinite(scale) or scale <= 0:
                    raise ValueError(
                        f"{product}: invalid ARCSCALE"
                    )

                if not math.isclose(
                    scale,
                    ASINH_SCALE,
                    rel_tol=1e-12,
                    abs_tol=0.0,
                ):
                    raise ValueError(
                        f"{product}: unexpected normalization scale"
                    )

                values = np.asarray(
                    recovered.data[mask],
                    dtype=np.float64,
                )

                if not np.isfinite(values).all():
                    raise FloatingPointError(
                        f"{product}: non-finite reconstructed SCI"
                    )

                predictions[model] = np.arcsinh(
                    values / scale
                ).astype(np.float32)

        assert shared_mask is not None

        if not np.any(shared_mask):
            raise ValueError(f"{stem}: empty recovery mask")

        uncertainty = load_uncertainty_map(
            args.map_dir / f"{stem}_uncertainty.npz",
            shape,
            shared_mask,
        )

        target = np.arcsinh(
            original[shared_mask].astype(np.float64) / ASINH_SCALE
        ).astype(np.float32)

        for model in MODELS:
            if predictions[model].size != target.size:
                raise ValueError(
                    f"{stem}: target/prediction length mismatch for {model}"
                )

        # The ensemble is the arithmetic mean of the three predictions
        # in the same asinh-normalized space.
        ensemble = np.mean(
            np.stack([predictions[m] for m in MODELS], axis=0),
            axis=0,
            dtype=np.float32,
        )

        error_vectors = {
            model: np.abs(predictions[model] - target)
            for model in MODELS
        }

        error_vectors["ensemble"] = np.abs(ensemble - target)

        yy, xx = np.nonzero(shared_mask)

        chunk_columns = (width + CHUNK_SIZE - 1) // CHUNK_SIZE

        pixel_chunk_ids = (
            (yy // CHUNK_SIZE) * chunk_columns +
            (xx // CHUNK_SIZE)
        )

        unique_chunks, inverse = np.unique(
            pixel_chunk_ids,
            return_inverse=True,
        )

        counts = np.bincount(inverse)

        mean_uncertainty = (
            np.bincount(inverse, weights=uncertainty) / counts
        )

        p90_uncertainty = make_chunk_p90(
            uncertainty,
            inverse,
            unique_chunks.size,
        )

        eligible = counts >= MIN_PIXELS_PER_CHUNK

        if int(eligible.sum()) < 20:
            raise ValueError(
                f"{stem}: insufficient eligible transmission chunks"
            )

        # Keep only chunks with adequate reconstructed valid-pixel coverage.
        chunk_ids = unique_chunks[eligible]
        chunk_counts = counts[eligible]

        mean_u = mean_uncertainty[eligible]
        p90_u = p90_uncertainty[eligible]

        model_chunk_errors = {}

        for target_name, pixel_error in error_vectors.items():

            chunk_error = (
                np.bincount(inverse, weights=pixel_error) / counts
            )

            model_chunk_errors[target_name] = chunk_error[eligible]

        # Preserve one row per eligible chunk for independent inspection.
        for i, chunk_id in enumerate(chunk_ids):

            record = {
                "observation": filename,
                "chunk_row": int(chunk_id // chunk_columns),
                "chunk_column": int(chunk_id % chunk_columns),
                "valid_reconstructed_pixels": int(chunk_counts[i]),
                "mean_uncertainty": float(mean_u[i]),
                "p90_uncertainty": float(p90_u[i]),
            }

            for target_name in TARGETS:
                record[f"{target_name}_mean_abs_error"] = float(
                    model_chunk_errors[target_name][i]
                )

            chunk_rows.append(record)

        # Compare both disagreement summaries against every error target.
        for target_name in TARGETS:

            errors = model_chunk_errors[target_name]

            for score_name, scores in (
                ("mean_uncertainty", mean_u),
                ("p90_uncertainty", p90_u),
            ):

                metrics = ranking_metrics(scores, errors)

                ranking_rows.append({
                    "observation": filename,
                    "target": target_name,
                    "score": score_name,
                    "eligible_chunks": int(eligible.sum()),
                    **metrics,
                })

                for budget in BUDGETS:

                    budget_result = budget_metrics(
                        scores,
                        errors,
                        budget,
                    )

                    budget_rows.append({
                        "observation": filename,
                        "target": target_name,
                        "score": score_name,
                        **budget_result,
                    })

        print(
            f"[{obs_index:02d}/{len(names)}] {stem}: "
            f"eligible_chunks={int(eligible.sum()):,}; "
            f"ensemble_mean_U_AUC="
            f"{ranking_rows[-2]['roc_auc']:.4f}; "
            f"ensemble_p90_U_AUC="
            f"{ranking_rows[-1]['roc_auc']:.4f}"
        )

        del (
            original, weight, valid, predictions, target,
            ensemble, error_vectors, uncertainty,
            yy, xx, pixel_chunk_ids, inverse,
        )

    ranking_macro = macro_summary(
        ranking_rows,
        ("target", "score"),
        (
            "spearman",
            "roc_auc",
            "average_precision",
            "precision_at_top10",
            "recall_at_top10",
            "high_error_prevalence",
        ),
    )

    budget_macro = macro_summary(
        budget_rows,
        ("target", "score", "selection_budget"),
        (
            "precision",
            "recall",
            "precision_lift_over_random",
            "recall_lift_over_random",
            "selected_to_overall_error_ratio",
        ),
    )

    write_csv(
        args.report_dir / "model_specific_ranking_by_observation.csv",
        ranking_rows,
    )

    write_csv(
        args.report_dir / "model_specific_ranking_macro.csv",
        ranking_macro,
    )

    write_csv(
        args.report_dir / "model_specific_budget_by_observation.csv",
        budget_rows,
    )

    write_csv(
        args.report_dir / "model_specific_budget_macro.csv",
        budget_macro,
    )

    write_csv(
        args.report_dir / "model_specific_chunk_values.csv",
        chunk_rows,
    )

    summary = {
        "stage": "Stage C model-specific chunk error analysis",
        "observations": len(names),
        "models": list(MODELS),
        "error_targets": list(TARGETS),
        "uncertainty_scores": [
            "mean_uncertainty",
            "p90_uncertainty",
        ],
        "chunk_size_pixels": CHUNK_SIZE,
        "minimum_pixels_per_chunk": MIN_PIXELS_PER_CHUNK,
        "normalization": {
            "transform": "asinh(SCI / scale)",
            "scale": ASINH_SCALE,
        },
        "ensemble_definition": (
            "Arithmetic mean of U-Net, NAFNet and Restormer predictions "
            "in asinh-normalized SCI space."
        ),
        "error_definition": (
            "Chunk mean absolute error against original validation SCI."
        ),
        "high_error_definition": (
            "Observation-specific top 10 percent of eligible chunks "
            "by the relevant model's mean absolute error."
        ),
        "macro_aggregation": (
            "Equal-weight macro-average across validation observations."
        ),
        "test_split_used": False,
        "ranking_macro": ranking_macro,
        "budget_macro": budget_macro,
        "caution": (
            "Validation-only diagnostic. Chunk ranking does not establish "
            "calibrated uncertainty or prove that a second reconstruction "
            "pass will improve scientific fidelity."
        ),
    }

    (args.report_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    print("\n" + "=" * 78)
    print("MODEL-SPECIFIC CHUNK ANALYSIS COMPLETE")
    print("=" * 78)
    print(f"Ranking rows: {len(ranking_rows)}")
    print(f"Budget rows: {len(budget_rows)}")
    print(f"Chunk rows: {len(chunk_rows):,}")
    print(f"Reports: {args.report_dir}")

    print("\nMacro ranking metrics:")
    for row in ranking_macro:
        print(
            f"{row['target']:10s} | {row['score']:17s} | "
            f"AUC={row['macro_mean_roc_auc']:.4f} | "
            f"AP={row['macro_mean_average_precision']:.4f} | "
            f"Spearman={row['macro_mean_spearman']:.4f}"
        )

    print("\nValidation only. No test data accessed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
