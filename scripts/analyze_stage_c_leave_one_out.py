#!/usr/bin/env python
"""Stage C: leave-one-model-out disagreement analysis."""

from __future__ import annotations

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
MIN_PIXELS_PER_CHUNK = 128
SCALE = 0.01584292672164738

SPLIT = ROOT / "data" / "splits" / "val.txt"
IMAGE_DIR = ROOT / "data" / "raw" / "HAGS" / "images"
VALIDATION_DIR = ROOT / "outputs" / "stage_c_validation"

REPORT_DIR = (
    ROOT / "reports" / "stage_c_uncertainty" /
    "leave_one_out_diagnostics_v1"
)


def read_names() -> list[str]:
    names = [
        line.strip()
        for line in SPLIT.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]

    if len(names) != 24 or len(names) != len(set(names)):
        raise ValueError("Expected 24 unique validation observations.")

    return names


def chunk_means(
    values: np.ndarray,
    inverse: np.ndarray,
    counts: np.ndarray,
) -> np.ndarray:
    return np.bincount(
        inverse,
        weights=values,
    ) / counts


def calculate_metrics(
    score: np.ndarray,
    error: np.ndarray,
) -> dict:

    if score.size < 20:
        raise ValueError("Insufficient eligible chunks.")

    if not (
        np.isfinite(score).all() and
        np.isfinite(error).all()
    ):
        raise FloatingPointError("Non-finite score or error.")

    rho = float(spearmanr(score, error).statistic)

    threshold = float(np.quantile(error, 0.90))
    labels = error >= threshold

    positives = int(labels.sum())
    negatives = int(labels.size - positives)

    if positives == 0 or negatives == 0:
        raise ValueError("High-error target has only one class.")

    ranks = rankdata(score, method="average")

    auc = (
        float(ranks[labels].sum()) -
        positives * (positives + 1) / 2
    ) / (positives * negatives)

    order = np.argsort(-score, kind="mergesort")
    ranked_labels = labels[order].astype(np.float64)

    precision_curve = (
        np.cumsum(ranked_labels) /
        np.arange(1, score.size + 1)
    )

    ap = float(
        precision_curve[ranked_labels.astype(bool)].mean()
    )

    top_count = max(1, math.ceil(0.10 * score.size))
    selected = order[:top_count]

    precision = float(labels[selected].mean())
    recall = float(labels[selected].sum() / positives)

    return {
        "spearman": rho if math.isfinite(rho) else None,
        "roc_auc": float(auc),
        "average_precision": ap,
        "precision_at_top10": precision,
        "recall_at_top10": recall,
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def macro_summary(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)

    for row in rows:
        groups[(row["score"], row["target"])].append(row)

    output = []

    for (score, target), group in sorted(groups.items()):

        result = {
            "score": score,
            "target": target,
            "observations": len(group),
        }

        for metric in (
            "spearman",
            "roc_auc",
            "average_precision",
            "precision_at_top10",
            "recall_at_top10",
        ):

            values = [
                float(row[metric])
                for row in group
                if row[metric] is not None
            ]

            result[f"macro_mean_{metric}"] = mean(values)
            result[f"macro_median_{metric}"] = median(values)
            result[f"macro_min_{metric}"] = min(values)
            result[f"macro_max_{metric}"] = max(values)

            if metric == "roc_auc":
                result["observations_auc_above_chance"] = sum(
                    value > 0.5 for value in values
                )

        output.append(result)

    return output


def main() -> int:

    if REPORT_DIR.exists():
        raise FileExistsError(
            f"Refusing to overwrite: {REPORT_DIR}"
        )

    names = read_names()
    REPORT_DIR.mkdir(parents=True)

    ranking_rows = []

    print("=" * 78)
    print("STAGE C: LEAVE-ONE-MODEL-OUT DISAGREEMENT ANALYSIS")
    print("=" * 78)
    print(f"Validation observations: {len(names)}")
    print(f"Models: {', '.join(MODELS)}")
    print(f"Chunk dimensions: {CHUNK_SIZE}x{CHUNK_SIZE}")
    print("Test set: NOT USED")

    for obs_index, filename in enumerate(names, start=1):

        stem = Path(filename).stem
        source_path = IMAGE_DIR / filename

        with fits.open(source_path, memmap=True) as source:

            original = np.asarray(
                source["SCI"].data,
                dtype=np.float32,
            ).copy()

            weight = np.asarray(
                source["WHT"].data,
                dtype=np.float32,
            ).copy()

        shape = tuple(original.shape)
        height, width = shape

        valid = (
            np.isfinite(original) &
            np.isfinite(weight) &
            (weight > 0)
        )

        predictions = {}
        shared_mask = None

        for model in MODELS:

            product = (
                VALIDATION_DIR / model / stem /
                f"{stem}_{model}_recovered.fits"
            )

            with fits.open(
                product,
                memmap=True,
                lazy_load_hdus=True,
            ) as hdul:

                recovered = hdul["SCI_RECOVERED"]
                mask = np.asarray(
                    hdul["RECOVERY_MASK"].data,
                    dtype=bool,
                ).copy()

                if tuple(recovered.data.shape) != shape:
                    raise ValueError(f"{product}: image shape mismatch")

                if shared_mask is None:
                    shared_mask = mask.copy()
                elif not np.array_equal(mask, shared_mask):
                    raise ValueError(
                        f"{stem}: masks differ across models"
                    )

                if np.any(mask & ~valid):
                    raise ValueError(
                        f"{product}: mask includes invalid pixels"
                    )

                scale = float(
                    recovered.header.get("ARCSCALE", np.nan)
                )

                if not math.isfinite(scale) or not math.isclose(
                    scale, SCALE, rel_tol=1e-12, abs_tol=0
                ):
                    raise ValueError(f"{product}: invalid ARCSCALE")

                values = np.asarray(
                    recovered.data[mask],
                    dtype=np.float64,
                )

                if not np.isfinite(values).all():
                    raise FloatingPointError(
                        f"{product}: non-finite prediction"
                    )

                predictions[model] = np.arcsinh(
                    values / scale
                ).astype(np.float32)

        assert shared_mask is not None

        if not np.any(shared_mask):
            raise ValueError(f"{stem}: empty recovery mask")

        target = np.arcsinh(
            original[shared_mask].astype(np.float64) / SCALE
        ).astype(np.float32)

        ensemble = np.mean(
            np.stack([predictions[m] for m in MODELS], axis=0),
            axis=0,
            dtype=np.float32,
        )

        errors = {
            model: np.abs(predictions[model] - target)
            for model in MODELS
        }

        errors["ensemble"] = np.abs(ensemble - target)

        # Pixel-level candidate signals.
        scores = {
            "full_three_model_std": np.std(
                np.stack([predictions[m] for m in MODELS], axis=0),
                axis=0,
                ddof=0,
            ),
        }

        for excluded in MODELS:

            peers = [
                model for model in MODELS
                if model != excluded
            ]

            peer_mean = (
                predictions[peers[0]] + predictions[peers[1]]
            ) / 2.0

            # Model-specific deviation from peer consensus.
            scores[f"{excluded}_to_peer_mean_gap"] = np.abs(
                predictions[excluded] - peer_mean
            )

            # Peer-only disagreement, excluding the target model entirely.
            scores[f"peer_gap_without_{excluded}"] = np.abs(
                predictions[peers[0]] - predictions[peers[1]]
            )

        yy, xx = np.nonzero(shared_mask)

        n_chunk_columns = (
            width + CHUNK_SIZE - 1
        ) // CHUNK_SIZE

        pixel_chunk_ids = (
            (yy // CHUNK_SIZE) * n_chunk_columns +
            (xx // CHUNK_SIZE)
        )

        unique_chunks, inverse = np.unique(
            pixel_chunk_ids,
            return_inverse=True,
        )

        counts = np.bincount(inverse)
        eligible = counts >= MIN_PIXELS_PER_CHUNK

        if int(eligible.sum()) < 20:
            raise ValueError(f"{stem}: insufficient eligible chunks")

        chunk_errors = {
            target_name: chunk_means(
                error, inverse, counts
            )[eligible]
            for target_name, error in errors.items()
        }

        chunk_scores = {
            score_name: chunk_means(
                score, inverse, counts
            )[eligible]
            for score_name, score in scores.items()
        }

        # Evaluate each score against every error target.
        for score_name, score_values in chunk_scores.items():

            for target_name, error_values in chunk_errors.items():

                metrics = calculate_metrics(
                    score_values,
                    error_values,
                )

                ranking_rows.append({
                    "observation": filename,
                    "score": score_name,
                    "target": target_name,
                    "eligible_chunks": int(eligible.sum()),
                    **metrics,
                })

        print(
            f"[{obs_index:02d}/{len(names)}] {stem}: "
            f"eligible chunks={int(eligible.sum()):,}"
        )

        del (
            original, weight, valid, predictions, target,
            ensemble, errors, scores, yy, xx,
            pixel_chunk_ids, inverse,
        )

    macro = macro_summary(ranking_rows)

    write_csv(
        REPORT_DIR / "leave_one_out_ranking_by_observation.csv",
        ranking_rows,
    )

    write_csv(
        REPORT_DIR / "leave_one_out_ranking_macro.csv",
        macro,
    )

    summary = {
        "stage": "Stage C leave-one-model-out disagreement analysis",
        "observations": len(names),
        "models": list(MODELS),
        "chunk_size_pixels": CHUNK_SIZE,
        "minimum_pixels_per_chunk": MIN_PIXELS_PER_CHUNK,
        "normalization": {
            "transform": "asinh(SCI / scale)",
            "scale": SCALE,
        },
        "signals": {
            "full_three_model_std": (
                "Population standard deviation across all three predictions."
            ),
            "model_to_peer_mean_gap": (
                "Absolute difference between a model prediction and "
                "the mean of the other two model predictions."
            ),
            "peer_only_gap": (
                "Absolute difference between the two predictions excluding "
                "the model whose error is being evaluated."
            ),
        },
        "error_targets": list(TARGETS),
        "aggregation": (
            "Per-pixel signals and errors averaged within eligible "
            "32x32 transmission chunks."
        ),
        "macro_aggregation": (
            "Equal-weight average across 24 validation observations."
        ),
        "test_split_used": False,
        "macro_metrics": macro,
        "caution": (
            "Model-to-peer deviation is a model-specific disagreement "
            "diagnostic, not calibrated uncertainty. Peer-only disagreement "
            "is evaluated separately to reduce self-inclusion."
        ),
    }

    (REPORT_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    print("\n" + "=" * 78)
    print("LEAVE-ONE-MODEL-OUT ANALYSIS COMPLETE")
    print("=" * 78)

    for row in macro:
        if row["score"] == "full_three_model_std" or (
            row["score"].startswith("peer_gap_without_") and
            row["target"] == row["score"].replace(
                "peer_gap_without_", ""
            )
        ):
            print(
                f"{row['score']:28s} -> {row['target']:10s} "
                f"AUC={row['macro_mean_roc_auc']:.4f}; "
                f"AP={row['macro_mean_average_precision']:.4f}; "
                f"Spearman={row['macro_mean_spearman']:.4f}"
            )

    print(f"\nReports: {REPORT_DIR}")
    print("Validation only. No test data accessed.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
