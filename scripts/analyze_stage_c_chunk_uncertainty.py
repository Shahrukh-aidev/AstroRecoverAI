#!/usr/bin/env python
"""Evaluate Stage C disagreement at the 32x32 transmission-chunk level."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[1]

MODELS = ("unet", "nafnet", "restormer")
CHUNK_SIZE = 32
ASINH_SCALE = 0.01584292672164738

DEFAULT_SPLIT = ROOT / "data" / "splits" / "val.txt"
DEFAULT_IMAGE_DIR = ROOT / "data" / "raw" / "HAGS" / "images"
DEFAULT_VALIDATION_DIR = ROOT / "outputs" / "stage_c_validation"
DEFAULT_MAP_DIR = ROOT / "outputs" / "stage_c_uncertainty" / "maps"
DEFAULT_REPORT_DIR = (
    ROOT / "reports" / "stage_c_uncertainty" /
    "chunk_diagnostics_32px_v1"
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


def safe_spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    if x.size < 3 or np.all(x == x[0]) or np.all(y == y[0]):
        return None

    value = float(spearmanr(x, y).statistic)
    return value if math.isfinite(value) else None


def binary_auc(scores: np.ndarray, labels: np.ndarray) -> float | None:
    labels = np.asarray(labels, dtype=bool)
    positives = int(labels.sum())
    negatives = int(labels.size - positives)

    if positives == 0 or negatives == 0:
        return None

    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]

    ranks = np.empty(scores.size, dtype=np.float64)
    i = 0

    while i < scores.size:
        j = i + 1
        while j < scores.size and sorted_scores[j] == sorted_scores[i]:
            j += 1

        average_rank = (i + 1 + j) / 2.0
        ranks[order[i:j]] = average_rank
        i = j

    auc = (
        ranks[labels].sum() -
        positives * (positives + 1) / 2.0
    ) / (positives * negatives)

    return float(auc)


def average_precision(
    scores: np.ndarray,
    labels: np.ndarray
) -> float | None:
    labels = np.asarray(labels, dtype=bool)
    positives = int(labels.sum())

    if positives == 0 or positives == labels.size:
        return None

    order = np.argsort(-scores, kind="mergesort")
    ranked = labels[order].astype(np.float64)

    precision = (
        np.cumsum(ranked) /
        np.arange(1, ranked.size + 1, dtype=np.float64)
    )

    return float(precision[ranked.astype(bool)].mean())


def evaluate_score(
    score: np.ndarray,
    error: np.ndarray,
    prefix: str,
) -> dict[str, Any]:

    rho = safe_spearman(score, error)

    threshold = float(np.quantile(error, 0.90))
    high_error = error >= threshold

    auc = binary_auc(score, high_error)
    ap = average_precision(score, high_error)

    top_n = max(1, int(math.ceil(0.10 * score.size)))
    top_indices = np.argpartition(score, score.size - top_n)[-top_n:]

    precision = float(high_error[top_indices].mean())

    return {
        f"{prefix}_spearman": rho,
        f"{prefix}_roc_auc": auc,
        f"{prefix}_average_precision": ap,
        f"{prefix}_precision_at_top10": precision,
        f"{prefix}_high_error_prevalence": float(high_error.mean()),
        f"{prefix}_high_error_threshold": threshold,
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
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
            raise ValueError(f"{path}: stored image shape mismatch")

        if flatten_order != "C":
            raise ValueError(f"{path}: unexpected flatten order")

        packed = archive["recovery_mask_packed"].copy()
        uncertainty = archive["uncertainty_std_asinh"].astype(
            np.float32, copy=True
        )

    mask_size = expected_shape[0] * expected_shape[1]

    unpacked = np.unpackbits(
        packed,
        count=mask_size,
        bitorder="little",
    )

    stored_mask = unpacked.reshape(expected_shape).astype(bool)

    if not np.array_equal(stored_mask, expected_mask):
        raise ValueError(f"{path}: map mask differs from FITS recovery mask")

    if uncertainty.size != int(expected_mask.sum()):
        raise ValueError(f"{path}: uncertainty vector length mismatch")

    if not np.isfinite(uncertainty).all():
        raise FloatingPointError(f"{path}: non-finite uncertainty values")

    return uncertainty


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
    parser.add_argument("--min-pixels-per-chunk", type=int, default=128)

    args = parser.parse_args()

    if args.min_pixels_per_chunk < 1:
        raise ValueError("min-pixels-per-chunk must be positive")

    if args.report_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing diagnostic directory: "
            f"{args.report_dir}"
        )

    names = read_names(args.split)
    args.report_dir.mkdir(parents=True)

    observation_rows: list[dict[str, Any]] = []
    chunk_rows: list[dict[str, Any]] = []
    decile_rows: list[dict[str, Any]] = []

    print("=" * 75)
    print("STAGE C: 32x32 TRANSMISSION-CHUNK UNCERTAINTY DIAGNOSTIC")
    print("=" * 75)
    print(f"Validation observations: {len(names)}")
    print(f"Models: {', '.join(MODELS)}")
    print(f"Chunk dimensions: {CHUNK_SIZE} x {CHUNK_SIZE}")
    print(f"Minimum valid reconstructed pixels per chunk: "
          f"{args.min_pixels_per_chunk}")
    print("No training, checkpoint changes, or test-set access.")

    for obs_index, filename in enumerate(names, start=1):
        stem = Path(filename).stem

        source_path = args.image_dir / filename

        with fits.open(source_path, memmap=True) as source:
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
        predictions: list[np.ndarray] = []

        for model in MODELS:
            product = (
                args.validation_dir / model / stem /
                f"{stem}_{model}_recovered.fits"
            )

            with fits.open(
                product, memmap=True, lazy_load_hdus=True
            ) as hdul:

                if "SCI_RECOVERED" not in hdul or "RECOVERY_MASK" not in hdul:
                    raise ValueError(f"{product}: required HDUs missing")

                recovered_hdu = hdul["SCI_RECOVERED"]

                if tuple(recovered_hdu.data.shape) != shape:
                    raise ValueError(f"{product}: image shape mismatch")

                mask = np.asarray(
                    hdul["RECOVERY_MASK"].data, dtype=bool
                ).copy()

                scale = float(
                    recovered_hdu.header.get("ARCSCALE", np.nan)
                )

                if not math.isfinite(scale) or scale <= 0:
                    raise ValueError(f"{product}: invalid ARCSCALE")

                if not math.isclose(
                    scale, ASINH_SCALE, rel_tol=1e-12, abs_tol=0
                ):
                    raise ValueError(f"{product}: unexpected normalization scale")

                if np.any(mask & ~valid):
                    raise ValueError(f"{product}: mask includes invalid pixels")

                if shared_mask is None:
                    shared_mask = mask.copy()
                elif not np.array_equal(mask, shared_mask):
                    raise ValueError(
                        f"{stem}: recovery masks differ across models"
                    )

                values = np.asarray(
                    recovered_hdu.data[mask], dtype=np.float64
                )

                if not np.isfinite(values).all():
                    raise FloatingPointError(
                        f"{product}: non-finite recovered values"
                    )

                predictions.append(
                    np.arcsinh(values / scale).astype(np.float32)
                )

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

        prediction_stack = np.stack(predictions, axis=0)

        ensemble_mean = np.mean(
            prediction_stack, axis=0, dtype=np.float32
        )

        ensemble_error = np.abs(ensemble_mean - target)

        member_error = np.mean(
            np.abs(prediction_stack - target[None, :]),
            axis=0,
            dtype=np.float32,
        )

        if not (
            np.isfinite(ensemble_error).all() and
            np.isfinite(member_error).all()
        ):
            raise FloatingPointError(f"{stem}: non-finite error values")

        # Assign every reconstructed pixel to its original 32x32
        # row-major transmission chunk.
        yy, xx = np.nonzero(shared_mask)

        chunk_columns = (width + CHUNK_SIZE - 1) // CHUNK_SIZE

        chunk_ids = (
            (yy // CHUNK_SIZE) * chunk_columns +
            (xx // CHUNK_SIZE)
        )

        unique_chunks, inverse = np.unique(
            chunk_ids, return_inverse=True
        )

        counts = np.bincount(inverse)

        mean_uncertainty = (
            np.bincount(inverse, weights=uncertainty) / counts
        )

        mean_ensemble_error = (
            np.bincount(inverse, weights=ensemble_error) / counts
        )

        mean_member_error = (
            np.bincount(inverse, weights=member_error) / counts
        )

        # Calculate the 90th-percentile disagreement inside each chunk.
        order = np.argsort(inverse, kind="stable")
        sorted_ids = inverse[order]

        boundaries = np.r_[
            0,
            np.flatnonzero(np.diff(sorted_ids)) + 1,
            len(order),
        ]

        p90_uncertainty = np.empty(
            unique_chunks.size, dtype=np.float64
        )

        for i, (start, end) in enumerate(
            zip(boundaries[:-1], boundaries[1:])
        ):
            selected_indices = order[start:end]
            p90_uncertainty[i] = np.quantile(
                uncertainty[selected_indices], 0.90
            )

        eligible = counts >= args.min_pixels_per_chunk

        if int(eligible.sum()) < 20:
            raise ValueError(
                f"{stem}: fewer than 20 eligible transmission chunks"
            )

        chunk_ids_eval = unique_chunks[eligible]
        counts_eval = counts[eligible]

        mean_u = mean_uncertainty[eligible]
        p90_u = p90_uncertainty[eligible]

        error_ensemble = mean_ensemble_error[eligible]
        error_members = mean_member_error[eligible]

        metrics = {}

        for score_name, score in [
            ("mean_uncertainty", mean_u),
            ("p90_uncertainty", p90_u),
        ]:
            metrics.update(
                evaluate_score(
                    score, error_ensemble,
                    f"{score_name}_vs_ensemble_error",
                )
            )

            metrics.update(
                evaluate_score(
                    score, error_members,
                    f"{score_name}_vs_mean_member_error",
                )
            )

        observation_rows.append({
            "observation": filename,
            "total_chunks_with_reconstructed_pixels": int(unique_chunks.size),
            "eligible_chunks": int(eligible.sum()),
            "excluded_chunks": int((~eligible).sum()),
            "median_pixels_per_eligible_chunk": float(
                np.median(counts_eval)
            ),
            **metrics,
        })

        # Flag high-error chunks using the observation-specific 90th
        # percentile of chunk mean reconstruction error.
        ensemble_threshold = float(np.quantile(error_ensemble, 0.90))
        member_threshold = float(np.quantile(error_members, 0.90))

        high_ensemble = error_ensemble >= ensemble_threshold
        high_members = error_members >= member_threshold

        for i, chunk_id in enumerate(chunk_ids_eval):
            chunk_rows.append({
                "observation": filename,
                "chunk_row": int(chunk_id // chunk_columns),
                "chunk_column": int(chunk_id % chunk_columns),
                "valid_reconstructed_pixels": int(counts_eval[i]),
                "mean_uncertainty": float(mean_u[i]),
                "p90_uncertainty": float(p90_u[i]),
                "mean_ensemble_abs_error": float(error_ensemble[i]),
                "mean_member_abs_error": float(error_members[i]),
                "high_error_ensemble_chunk": bool(high_ensemble[i]),
                "high_error_member_chunk": bool(high_members[i]),
            })

        # Compare error across deciles of mean chunk-level disagreement.
        edges = np.quantile(mean_u, np.linspace(0, 1, 11))
        bin_ids = np.searchsorted(edges[1:-1], mean_u, side="right")

        for decile in range(10):
            selected = bin_ids == decile
            count = int(selected.sum())

            if count == 0:
                continue

            decile_rows.append({
                "observation": filename,
                "uncertainty_decile": decile + 1,
                "chunk_count": count,
                "mean_uncertainty": float(mean_u[selected].mean()),
                "mean_ensemble_abs_error": float(
                    error_ensemble[selected].mean()
                ),
                "mean_member_abs_error": float(
                    error_members[selected].mean()
                ),
                "high_error_ensemble_fraction": float(
                    high_ensemble[selected].mean()
                ),
                "high_error_member_fraction": float(
                    high_members[selected].mean()
                ),
            })

        rho = metrics["mean_uncertainty_vs_ensemble_error_spearman"]
        auc = metrics["mean_uncertainty_vs_ensemble_error_roc_auc"]

        print(
            f"[{obs_index:02d}/{len(names)}] {stem}: "
            f"eligible_chunks={int(eligible.sum()):,}; "
            f"Spearman={rho}; AUC={auc}"
        )

        del (
            original, weight, valid, predictions, prediction_stack,
            target, ensemble_mean, ensemble_error, member_error,
            uncertainty, yy, xx, chunk_ids, inverse,
        )

    write_csv(
        args.report_dir / "chunk_level_observations.csv",
        observation_rows,
    )

    write_csv(
        args.report_dir / "chunk_level_values.csv",
        chunk_rows,
    )

    write_csv(
        args.report_dir / "chunk_uncertainty_deciles.csv",
        decile_rows,
    )

    metric_keys = [
        key for key in observation_rows[0]
        if key.endswith(("_spearman", "_roc_auc",
                         "_average_precision", "_precision_at_top10"))
    ]

    macro = {}

    for key in metric_keys:
        values = np.asarray(
            [
                float(row[key])
                for row in observation_rows
                if row[key] is not None
            ],
            dtype=np.float64,
        )

        macro[key] = {
            "n_observations": int(values.size),
            "mean": float(values.mean()) if values.size else None,
            "median": float(np.median(values)) if values.size else None,
            "min": float(values.min()) if values.size else None,
            "max": float(values.max()) if values.size else None,
        }

    summary = {
        "stage": "Stage C chunk-level uncertainty diagnostic",
        "observations": len(names),
        "models": list(MODELS),
        "chunk_size_pixels": CHUNK_SIZE,
        "minimum_pixels_per_chunk": args.min_pixels_per_chunk,
        "evaluation_unit": "Original 32x32 transmission chunks",
        "uncertainty_definition": (
            "Mean or 90th-percentile of pixel-level three-model "
            "population standard deviation within each chunk."
        ),
        "error_targets": {
            "ensemble": (
                "Mean absolute error of the arithmetic mean of the "
                "three predictions within each chunk."
            ),
            "individual_models": (
                "Mean of the three individual-model absolute errors "
                "within each chunk."
            ),
        },
        "test_split_used": False,
        "macro_metrics_across_observations": macro,
        "caution": (
            "This is a validation-only ranking diagnostic. A useful "
            "chunk-level association would not automatically establish "
            "calibrated uncertainty or justify second-pass refinement."
        ),
    }

    (args.report_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    protocol = {
        "validation_split": str(args.split),
        "validation_products": str(args.validation_dir),
        "uncertainty_maps": str(args.map_dir),
        "chunk_size": CHUNK_SIZE,
        "minimum_pixels_per_chunk": args.min_pixels_per_chunk,
        "outputs": [
            "chunk_level_observations.csv",
            "chunk_level_values.csv",
            "chunk_uncertainty_deciles.csv",
            "summary.json",
        ],
    }

    (args.report_dir / "protocol.json").write_text(
        json.dumps(protocol, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\n" + "=" * 75)
    print("CHUNK-LEVEL DIAGNOSTIC COMPLETE")
    print("=" * 75)

    for key in [
        "mean_uncertainty_vs_ensemble_error_spearman",
        "mean_uncertainty_vs_ensemble_error_roc_auc",
        "mean_uncertainty_vs_mean_member_error_spearman",
        "mean_uncertainty_vs_mean_member_error_roc_auc",
    ]:
        print(f"{key}: {macro.get(key)}")

    print(f"\nReports saved to: {args.report_dir}")
    print("Validation diagnostic only. Test split was not used.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
