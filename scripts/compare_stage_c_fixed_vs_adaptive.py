#!/usr/bin/env python
"""Compare adaptive reconstruction against fixed-model validation baselines."""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from statistics import mean, median
from pathlib import Path

import numpy as np
from astropy.io import fits


ROOT = Path(__file__).resolve().parents[1]

MODELS = ("unet", "nafnet", "restormer")
BUDGETS = (0.10, 0.20, 0.25)
CHUNK_SIZE = 32
MIN_PIXELS_PER_CHUNK = 128
SCALE = 0.01584292672164738

SPLIT = ROOT / "data" / "splits" / "val.txt"
IMAGE_DIR = ROOT / "data" / "raw" / "HAGS" / "images"
VALIDATION_DIR = ROOT / "outputs" / "stage_c_validation"

REPORT_DIR = (
    ROOT / "reports" / "stage_c_uncertainty" /
    "fixed_baseline_comparison_v2"
)

SELECTION_SCORES = (
    "full_three_model_std",
    "unet_to_peer_mean_gap",
    "peer_gap_without_unet",
)

REPLACEMENTS = (
    "nafnet",
    "restormer",
    "peer_mean",
    "ensemble",
)


def read_names() -> list[str]:
    if not SPLIT.is_file():
        raise FileNotFoundError(SPLIT)

    names = [
        line.strip()
        for line in SPLIT.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]

    if len(names) != 24 or len(names) != len(set(names)):
        raise ValueError(
            f"Expected 24 unique validation observations, found {len(names)}"
        )

    return names


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")

    # Fixed and adaptive rows can contain different fields.
    # Preserve the order of first appearance across all records.
    fieldnames = list(dict.fromkeys(
        key for row in rows for key in row.keys()
    ))

    temporary_path = path.with_name(path.name + ".tmp")

    with temporary_path.open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
            extrasaction="raise",
        )
        writer.writeheader()
        writer.writerows(rows)

    temporary_path.replace(path)


def chunk_means(
    values: np.ndarray,
    inverse: np.ndarray,
    counts: np.ndarray,
) -> np.ndarray:
    return np.bincount(inverse, weights=values) / counts


def summarize(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)

    for row in rows:
        groups[(row["evaluation_space"], row["strategy"])].append(row)

    output = []

    for (space, strategy), group in sorted(groups.items()):
        result = {
            "evaluation_space": space,
            "strategy": strategy,
            "observations": len(group),
        }

        for metric in (
            "mae",
            "mae_reduction_vs_unet_pct",
            "mae_reduction_vs_fixed_restormer_pct",
            "evaluated_pixel_coverage",
        ):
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

        result["observations_beating_fixed_restormer"] = sum(
            row["beats_fixed_restormer"] == "True"
            for row in group
        )

        output.append(result)

    return output


def make_result_row(
    *,
    observation: str,
    space: str,
    strategy: str,
    strategy_type: str,
    selection_score: str,
    replacement: str,
    budget: float | None,
    error: np.ndarray,
    unet_error: np.ndarray,
    restormer_error: np.ndarray,
    evaluated_pixels: int,
    recovery_pixels: int,
) -> dict:

    mae = float(np.mean(error, dtype=np.float64))
    unet_mae = float(np.mean(unet_error, dtype=np.float64))
    restormer_mae = float(np.mean(restormer_error, dtype=np.float64))

    reduction_unet = (
        (unet_mae - mae) / unet_mae * 100.0
        if unet_mae > 0 else None
    )

    reduction_restormer = (
        (restormer_mae - mae) / restormer_mae * 100.0
        if restormer_mae > 0 else None
    )

    return {
        "observation": observation,
        "evaluation_space": space,
        "strategy": strategy,
        "strategy_type": strategy_type,
        "selection_score": selection_score,
        "replacement": replacement,
        "selection_budget": budget,
        "evaluated_pixels": evaluated_pixels,
        "recovery_mask_pixels": recovery_pixels,
        "evaluated_pixel_coverage": evaluated_pixels / recovery_pixels,
        "mae": mae,
        "mae_reduction_vs_unet_pct": reduction_unet,
        "mae_reduction_vs_fixed_restormer_pct": reduction_restormer,
        "beats_fixed_restormer": bool(
            reduction_restormer is not None and reduction_restormer > 0
        ),
    }


def main() -> int:
    if REPORT_DIR.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing directory: {REPORT_DIR}"
        )

    names = read_names()
    REPORT_DIR.mkdir(parents=True)

    rows = []

    print("=" * 78)
    print("STAGE C: ADAPTIVE ROUTING VS FIXED-MODEL BASELINES")
    print("=" * 78)
    print(f"Validation observations: {len(names)}")
    print(f"Chunk size: {CHUNK_SIZE}x{CHUNK_SIZE}")
    print(f"Minimum valid reconstructed pixels/chunk: {MIN_PIXELS_PER_CHUNK}")
    print(f"Selection budgets: {BUDGETS}")
    print("Evaluation: asinh-normalized and original SCI")
    print("Test split: NOT USED")
    print("Model training: NONE")

    for obs_index, filename in enumerate(names, start=1):
        stem = Path(filename).stem
        source_path = IMAGE_DIR / filename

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
            np.isfinite(original)
            & np.isfinite(weight)
            & (weight > 0)
        )

        shared_mask = None
        prediction_sci = {}

        for model in MODELS:
            product = (
                VALIDATION_DIR / model / stem /
                f"{stem}_{model}_recovered.fits"
            )

            if not product.is_file():
                raise FileNotFoundError(product)

            with fits.open(
                product, memmap=True, lazy_load_hdus=True
            ) as hdul:
                recovered = hdul["SCI_RECOVERED"]

                mask = np.asarray(
                    hdul["RECOVERY_MASK"].data, dtype=bool
                ).copy()

                if tuple(recovered.data.shape) != shape:
                    raise ValueError(f"{product}: shape mismatch")

                if shared_mask is None:
                    shared_mask = mask.copy()
                elif not np.array_equal(mask, shared_mask):
                    raise ValueError(f"{stem}: model masks differ")

                if np.any(mask & ~valid):
                    raise ValueError(
                        f"{product}: mask includes invalid pixels"
                    )

                scale = float(
                    recovered.header.get("ARCSCALE", np.nan)
                )

                if not math.isfinite(scale) or not math.isclose(
                    scale, SCALE, rel_tol=1e-12, abs_tol=0.0
                ):
                    raise ValueError(f"{product}: invalid ARCSCALE")

                values = np.asarray(
                    recovered.data[mask], dtype=np.float64
                ).copy()

                if not np.isfinite(values).all():
                    raise FloatingPointError(
                        f"{product}: non-finite recovered values"
                    )

                prediction_sci[model] = values.astype(np.float32)

        assert shared_mask is not None

        if not np.any(shared_mask):
            raise ValueError(f"{stem}: empty recovery mask")

        recovery_pixels = int(shared_mask.sum())

        target_sci = original[shared_mask].astype(np.float32)
        target_asinh = np.arcsinh(
            target_sci.astype(np.float64) / SCALE
        ).astype(np.float32)

        prediction_asinh = {
            model: np.arcsinh(
                prediction_sci[model].astype(np.float64) / SCALE
            ).astype(np.float32)
            for model in MODELS
        }

        # Ensemble and peer mean are formed in normalized space.
        ensemble_asinh = np.mean(
            np.stack(
                [prediction_asinh[m] for m in MODELS],
                axis=0,
            ),
            axis=0,
            dtype=np.float32,
        )

        peer_mean_asinh = (
            prediction_asinh["nafnet"]
            + prediction_asinh["restormer"]
        ) / 2.0

        candidates_asinh = {
            "unet": prediction_asinh["unet"],
            "nafnet": prediction_asinh["nafnet"],
            "restormer": prediction_asinh["restormer"],
            "peer_mean": peer_mean_asinh,
            "ensemble": ensemble_asinh,
        }

        candidates_sci = {
            "unet": prediction_sci["unet"],
            "nafnet": prediction_sci["nafnet"],
            "restormer": prediction_sci["restormer"],
            "peer_mean": (
                SCALE * np.sinh(peer_mean_asinh.astype(np.float64))
            ).astype(np.float32),
            "ensemble": (
                SCALE * np.sinh(ensemble_asinh.astype(np.float64))
            ).astype(np.float32),
        }

        # Build chunk IDs for all originally valid reconstructed pixels.
        yy, xx = np.nonzero(shared_mask)

        chunk_columns = (
            width + CHUNK_SIZE - 1
        ) // CHUNK_SIZE

        pixel_chunk_ids = (
            (yy // CHUNK_SIZE) * chunk_columns
            + (xx // CHUNK_SIZE)
        )

        unique_chunks, inverse = np.unique(
            pixel_chunk_ids,
            return_inverse=True,
        )

        counts_all = np.bincount(inverse)
        eligible = counts_all >= MIN_PIXELS_PER_CHUNK

        eligible_chunk_indices = np.flatnonzero(eligible)

        if eligible_chunk_indices.size < 20:
            raise ValueError(f"{stem}: insufficient eligible chunks")

        eligible_pixel_indices = np.flatnonzero(eligible[inverse])

        evaluated_pixels = int(eligible_pixel_indices.size)
        counts = counts_all[eligible]

        # Map each evaluated pixel to its index among eligible chunks.
        chunk_to_eligible = np.full(
            unique_chunks.size, -1, dtype=np.int32
        )
        chunk_to_eligible[eligible_chunk_indices] = np.arange(
            eligible_chunk_indices.size
        )

        pixel_eligible_chunk = chunk_to_eligible[
            inverse[eligible_pixel_indices]
        ]

        coverage = evaluated_pixels / recovery_pixels

        # All fixed strategies are evaluated on the same eligible pixels.
        fixed_maes = {}

        for space, predictions, target in (
            ("asinh", candidates_asinh, target_asinh),
            ("sci", candidates_sci, target_sci),
        ):
            unet_error = np.abs(
                predictions["unet"][eligible_pixel_indices]
                - target[eligible_pixel_indices]
            )

            restormer_error = np.abs(
                predictions["restormer"][eligible_pixel_indices]
                - target[eligible_pixel_indices]
            )

            for strategy in (
                "unet", "nafnet", "restormer", "peer_mean", "ensemble"
            ):
                error = np.abs(
                    predictions[strategy][eligible_pixel_indices]
                    - target[eligible_pixel_indices]
                )

                mae = float(np.mean(error, dtype=np.float64))
                fixed_maes[(space, strategy)] = mae

                rows.append(
                    make_result_row(
                        observation=filename,
                        space=space,
                        strategy=f"fixed_{strategy}",
                        strategy_type="fixed_model",
                        selection_score="none",
                        replacement=strategy,
                        budget=None,
                        error=error,
                        unet_error=unet_error,
                        restormer_error=restormer_error,
                        evaluated_pixels=evaluated_pixels,
                        recovery_pixels=recovery_pixels,
                    )
                )

        # Three prediction-only selection scores.
        score_vectors = {
            "full_three_model_std": np.std(
                np.stack(
                    [prediction_asinh[m] for m in MODELS],
                    axis=0,
                ),
                axis=0,
                ddof=0,
                dtype=np.float32,
            ),
            "unet_to_peer_mean_gap": np.abs(
                prediction_asinh["unet"] - peer_mean_asinh
            ),
            "peer_gap_without_unet": np.abs(
                prediction_asinh["nafnet"]
                - prediction_asinh["restormer"]
            ),
        }

        score_chunks = {
            name: chunk_means(score, inverse, counts_all)[eligible]
            for name, score in score_vectors.items()
        }

        for score_name, chunk_score in score_chunks.items():
            order = np.argsort(-chunk_score, kind="mergesort")

            for budget in BUDGETS:
                selected_count = max(
                    1,
                    math.ceil(chunk_score.size * budget),
                )

                selected_eligible_chunks = np.zeros(
                    chunk_score.size, dtype=bool
                )

                selected_eligible_chunks[
                    order[:selected_count]
                ] = True

                selected_pixels = selected_eligible_chunks[
                    pixel_eligible_chunk
                ]

                selected_pixel_fraction = float(
                    selected_pixels.mean()
                )

                for replacement in REPLACEMENTS:
                    for space, predictions, target in (
                        ("asinh", candidates_asinh, target_asinh),
                        ("sci", candidates_sci, target_sci),
                    ):
                        baseline_values = predictions[
                            "unet"
                        ][eligible_pixel_indices]

                        replacement_values = predictions[
                            replacement
                        ][eligible_pixel_indices]

                        routed_values = baseline_values.copy()
                        routed_values[selected_pixels] = (
                            replacement_values[selected_pixels]
                        )

                        error = np.abs(
                            routed_values - target[eligible_pixel_indices]
                        )

                        unet_error = np.abs(
                            baseline_values - target[eligible_pixel_indices]
                        )

                        restormer_error = np.abs(
                            predictions["restormer"][
                                eligible_pixel_indices
                            ] - target[eligible_pixel_indices]
                        )

                        strategy = (
                            f"adaptive_{score_name}_"
                            f"{replacement}_{int(budget * 100)}pct"
                        )

                        result = make_result_row(
                            observation=filename,
                            space=space,
                            strategy=strategy,
                            strategy_type="adaptive_routing",
                            selection_score=score_name,
                            replacement=replacement,
                            budget=budget,
                            error=error,
                            unet_error=unet_error,
                            restormer_error=restormer_error,
                            evaluated_pixels=evaluated_pixels,
                            recovery_pixels=recovery_pixels,
                        )

                        result["selected_chunk_fraction"] = (
                            selected_count / chunk_score.size
                        )

                        result["selected_pixel_fraction"] = (
                            selected_pixel_fraction
                        )

                        rows.append(result)

        baseline_unet_sci = fixed_maes[("sci", "unet")]
        baseline_rest_sci = fixed_maes[("sci", "restormer")]

        print(
            f"[{obs_index:02d}/{len(names)}] {stem}: "
            f"eligible_chunks={eligible_chunk_indices.size:,}; "
            f"coverage={coverage:.3%}; "
            f"fixed_U-Net_SCI_MAE={baseline_unet_sci:.6f}; "
            f"fixed_Restormer_SCI_MAE={baseline_rest_sci:.6f}"
        )

        del (
            original, weight, valid, prediction_sci,
            prediction_asinh, candidates_asinh, candidates_sci,
            target_sci, target_asinh, ensemble_asinh,
            peer_mean_asinh, yy, xx, pixel_chunk_ids, inverse,
            score_vectors, score_chunks,
        )

    macro = summarize(rows)

    write_csv(
        REPORT_DIR / "fixed_vs_adaptive_by_observation.csv",
        rows,
    )

    write_csv(
        REPORT_DIR / "fixed_vs_adaptive_macro.csv",
        macro,
    )

    summary = {
        "stage": "Stage C fixed baseline versus adaptive routing comparison",
        "observations": len(names),
        "fixed_baselines": [
            "fixed_unet",
            "fixed_nafnet",
            "fixed_restormer",
            "fixed_peer_mean",
            "fixed_ensemble",
        ],
        "adaptive_selection_scores": list(SELECTION_SCORES),
        "adaptive_replacements": list(REPLACEMENTS),
        "selection_budgets": list(BUDGETS),
        "chunk_size_pixels": CHUNK_SIZE,
        "minimum_valid_pixels_per_chunk": MIN_PIXELS_PER_CHUNK,
        "evaluation_population": (
            "Pixels in RECOVERY_MASK chunks containing at least "
            f"{MIN_PIXELS_PER_CHUNK} originally-valid reconstructed pixels."
        ),
        "normalization": {
            "transform": "asinh(SCI / scale)",
            "scale": SCALE,
        },
        "evaluation_spaces": [
            "asinh-normalized",
            "original SCI units",
        ],
        "selection_policy": (
            "Top-scoring eligible chunks selected using prediction-only "
            "disagreement. U-Net predictions are replaced in selected chunks."
        ),
        "test_split_used": False,
        "caution": (
            "This validation experiment reuses existing model predictions. "
            "It is not an independent test evaluation and is not an actual "
            "second inference pass."
        ),
    }

    (REPORT_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\n" + "=" * 78)
    print("FIXED VS ADAPTIVE COMPARISON COMPLETE")
    print("=" * 78)
    print(f"Observation-level rows: {len(rows):,}")
    print(f"Macro summary rows: {len(macro):,}")
    print(f"Reports: {REPORT_DIR}")
    print("No model checkpoints or FITS products were modified.")
    print("No test observations were accessed.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
