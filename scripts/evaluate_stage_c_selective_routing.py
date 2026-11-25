#!/usr/bin/env python
"""Stage C: validation-only selective model-routing feasibility experiment."""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import numpy as np
from astropy.io import fits


ROOT = Path(__file__).resolve().parents[1]

MODELS = ("unet", "nafnet", "restormer")

BUDGETS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30)

RANDOM_REPEATS = 20
RANDOM_SEED = 20261125

CHUNK_SIZE = 32
MIN_PIXELS_PER_CHUNK = 128

SCALE = 0.01584292672164738

SPLIT = ROOT / "data" / "splits" / "val.txt"
IMAGE_DIR = ROOT / "data" / "raw" / "HAGS" / "images"
VALIDATION_DIR = ROOT / "outputs" / "stage_c_validation"
MAP_DIR = ROOT / "outputs" / "stage_c_uncertainty" / "maps"

REPORT_DIR = (
    ROOT / "reports" / "stage_c_uncertainty" /
    "selective_routing_v1"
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
            f"Expected 24 unique validation observations; found {len(names)}"
        )

    return names


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_and_validate_map(
    path: Path,
    shape: tuple[int, int],
    expected_mask: np.ndarray,
    recomputed_uncertainty: np.ndarray,
) -> None:

    if not path.is_file():
        raise FileNotFoundError(path)

    with np.load(path, allow_pickle=False) as archive:

        stored_shape = tuple(
            int(v) for v in archive["shape"].tolist()
        )

        if stored_shape != shape:
            raise ValueError(f"{path}: shape mismatch")

        if str(archive["flatten_order"].item()) != "C":
            raise ValueError(f"{path}: unexpected flatten order")

        packed = archive["recovery_mask_packed"].copy()

        stored_uncertainty = archive[
            "uncertainty_std_asinh"
        ].astype(np.float32, copy=True)

    total = shape[0] * shape[1]

    stored_mask = np.unpackbits(
        packed,
        count=total,
        bitorder="little",
    ).reshape(shape).astype(bool)

    if not np.array_equal(stored_mask, expected_mask):
        raise ValueError(f"{path}: recovery mask mismatch")

    if stored_uncertainty.shape != recomputed_uncertainty.shape:
        raise ValueError(f"{path}: uncertainty vector length mismatch")

    if not np.allclose(
        stored_uncertainty,
        recomputed_uncertainty,
        rtol=1e-5,
        atol=1e-7,
    ):
        raise ValueError(
            f"{path}: stored uncertainty differs from recomputed disagreement"
        )


def aggregate_chunks(
    values: np.ndarray,
    inverse: np.ndarray,
    counts: np.ndarray,
) -> np.ndarray:

    return (
        np.bincount(inverse, weights=values) / counts
    )


def evaluate_selection(
    baseline_chunk_error: np.ndarray,
    replacement_chunk_error: np.ndarray,
    counts: np.ndarray,
    selected_indices: np.ndarray,
) -> dict:

    selected_counts = counts[selected_indices]

    selected_pixels = int(selected_counts.sum())
    total_pixels = int(counts.sum())

    selected_baseline_sum = float(
        np.sum(
            baseline_chunk_error[selected_indices] * selected_counts
        )
    )

    selected_replacement_sum = float(
        np.sum(
            replacement_chunk_error[selected_indices] * selected_counts
        )
    )

    baseline_total_sum = float(
        np.sum(baseline_chunk_error * counts)
    )

    replacement_total_sum = (
        baseline_total_sum
        - selected_baseline_sum
        + selected_replacement_sum
    )

    baseline_overall = baseline_total_sum / total_pixels
    post_routing_overall = replacement_total_sum / total_pixels

    selected_baseline = selected_baseline_sum / selected_pixels
    selected_replacement = selected_replacement_sum / selected_pixels

    selected_error_ratio = (
        selected_replacement / selected_baseline
        if selected_baseline > 0 else None
    )

    selected_reduction_pct = (
        (selected_baseline - selected_replacement)
        / selected_baseline * 100.0
        if selected_baseline > 0 else None
    )

    global_reduction_pct = (
        (baseline_overall - post_routing_overall)
        / baseline_overall * 100.0
        if baseline_overall > 0 else None
    )

    improved_chunks = (
        replacement_chunk_error[selected_indices]
        < baseline_chunk_error[selected_indices]
    )

    return {
        "selected_chunks": int(selected_indices.size),
        "selected_pixel_fraction": selected_pixels / total_pixels,
        "baseline_error_selected": selected_baseline,
        "replacement_error_selected": selected_replacement,
        "selected_error_ratio": selected_error_ratio,
        "selected_error_reduction_pct": selected_reduction_pct,
        "selected_chunk_improvement_fraction": float(
            improved_chunks.mean()
        ),
        "baseline_overall_error": baseline_overall,
        "post_routing_overall_error": post_routing_overall,
        "global_error_reduction_pct": global_reduction_pct,
    }


def macro_summary(rows: list[dict]) -> list[dict]:

    groups = defaultdict(list)

    keys = (
        "evaluation_space",
        "selection_score",
        "replacement",
        "selection_budget",
    )

    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)

    output = []

    metrics = (
        "selected_pixel_fraction",
        "baseline_error_selected",
        "replacement_error_selected",
        "selected_error_ratio",
        "selected_error_reduction_pct",
        "selected_chunk_improvement_fraction",
        "baseline_overall_error",
        "post_routing_overall_error",
        "global_error_reduction_pct",
    )

    for key, group in sorted(
        groups.items(),
        key=lambda item: str(item[0]),
    ):

        result = {
            name: value
            for name, value in zip(keys, key)
        }

        result["observations"] = len(group)

        for metric in metrics:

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

            if metric == "global_error_reduction_pct":
                result["observations_with_global_improvement"] = sum(
                    value > 0 for value in values
                )

        output.append(result)

    return output


def main() -> int:

    if REPORT_DIR.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing directory: {REPORT_DIR}"
        )

    names = read_names()
    REPORT_DIR.mkdir(parents=True)

    rows: list[dict] = []

    replacement_names = (
        "nafnet",
        "restormer",
        "peer_mean",
        "ensemble",
    )

    print("=" * 78)
    print("STAGE C: SELECTIVE MODEL-ROUTING FEASIBILITY")
    print("=" * 78)
    print(f"Validation observations: {len(names)}")
    print(f"Transmission chunk: {CHUNK_SIZE}x{CHUNK_SIZE}")
    print(f"Minimum valid reconstructed pixels/chunk: {MIN_PIXELS_PER_CHUNK}")
    print(f"Selection budgets: {BUDGETS}")
    print(f"Random control repeats: {RANDOM_REPEATS}")
    print("Evaluation spaces: asinh-normalized and original SCI")
    print("Training: NONE")
    print("Test split: NOT USED")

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
                    raise ValueError(
                        f"{product}: image shape mismatch"
                    )

                if shared_mask is None:
                    shared_mask = mask.copy()
                elif not np.array_equal(mask, shared_mask):
                    raise ValueError(
                        f"{stem}: recovery masks differ across models"
                    )

                if np.any(mask & ~valid):
                    raise ValueError(
                        f"{product}: reconstruction mask includes invalid pixels"
                    )

                scale = float(
                    recovered.header.get("ARCSCALE", np.nan)
                )

                if not math.isfinite(scale) or not math.isclose(
                    scale,
                    SCALE,
                    rel_tol=1e-12,
                    abs_tol=0.0,
                ):
                    raise ValueError(
                        f"{product}: invalid or unexpected ARCSCALE"
                    )

                values = np.asarray(
                    recovered.data[mask],
                    dtype=np.float64,
                ).copy()

                if not np.isfinite(values).all():
                    raise FloatingPointError(
                        f"{product}: non-finite predictions"
                    )

                prediction_sci[model] = values.astype(np.float32)

        assert shared_mask is not None

        if not np.any(shared_mask):
            raise ValueError(f"{stem}: empty recovery mask")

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

        # Three-model mean prediction in asinh-normalized space.
        ensemble_asinh = np.mean(
            np.stack(
                [prediction_asinh[m] for m in MODELS],
                axis=0,
            ),
            axis=0,
            dtype=np.float32,
        )

        # Two-peer mean, excluding U-Net.
        peer_mean_asinh = (
            prediction_asinh["nafnet"]
            + prediction_asinh["restormer"]
        ) / 2.0

        # Convert model averages back to original SCI units.
        ensemble_sci = (
            SCALE * np.sinh(ensemble_asinh.astype(np.float64))
        ).astype(np.float32)

        peer_mean_sci = (
            SCALE * np.sinh(peer_mean_asinh.astype(np.float64))
        ).astype(np.float32)

        candidates = {
            "nafnet": {
                "asinh": prediction_asinh["nafnet"],
                "sci": prediction_sci["nafnet"],
            },
            "restormer": {
                "asinh": prediction_asinh["restormer"],
                "sci": prediction_sci["restormer"],
            },
            "peer_mean": {
                "asinh": peer_mean_asinh,
                "sci": peer_mean_sci,
            },
            "ensemble": {
                "asinh": ensemble_asinh,
                "sci": ensemble_sci,
            },
        }

        # Baseline model is U-Net.
        baseline = {
            "asinh": np.abs(
                prediction_asinh["unet"] - target_asinh
            ),
            "sci": np.abs(
                prediction_sci["unet"] - target_sci
            ),
        }

        candidate_errors = {
            space: {
                name: np.abs(
                    candidate[space] -
                    (
                        target_asinh if space == "asinh" else target_sci
                    )
                )
                for name, candidate in candidates.items()
            }
            for space in ("asinh", "sci")
        }

        # Candidate selection signals, all calculated in asinh space.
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

        # Verify that the stored Stage C uncertainty maps match recomputation.
        load_and_validate_map(
            MAP_DIR / f"{stem}_uncertainty.npz",
            shape,
            shared_mask,
            score_vectors["full_three_model_std"],
        )

        # Map every reconstructed valid pixel to its original
        # row-major 32x32 transmission chunk.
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

        if int(eligible.sum()) < 20:
            raise ValueError(
                f"{stem}: insufficient eligible chunks"
            )

        counts = counts_all[eligible]

        score_chunks = {
            name: aggregate_chunks(
                values,
                inverse,
                counts_all,
            )[eligible]
            for name, values in score_vectors.items()
        }

        baseline_chunks = {
            space: aggregate_chunks(
                baseline[space],
                inverse,
                counts_all,
            )[eligible]
            for space in ("asinh", "sci")
        }

        candidate_chunks = {
            space: {
                name: aggregate_chunks(
                    error,
                    inverse,
                    counts_all,
                )[eligible]
                for name, error in errors.items()
            }
            for space, errors in candidate_errors.items()
        }

        total_eligible_pixels = int(counts.sum())

        observation_rows = []

        for score_name, score_values in score_chunks.items():

            order = np.argsort(
                -score_values,
                kind="mergesort",
            )

            for budget_index, budget in enumerate(BUDGETS):

                selected_count = max(
                    1,
                    math.ceil(score_values.size * budget),
                )

                selected = order[:selected_count]

                for space in ("asinh", "sci"):

                    for replacement in replacement_names:

                        metrics = evaluate_selection(
                            baseline_chunks[space],
                            candidate_chunks[space][replacement],
                            counts,
                            selected,
                        )

                        observation_rows.append({
                            "observation": filename,
                            "evaluation_space": space,
                            "selection_score": score_name,
                            "replacement": replacement,
                            "selection_budget": budget,
                            "control_type": "disagreement_ranked",
                            **metrics,
                        })

                # Random-selection control, repeated independently.
                for space in ("asinh", "sci"):

                    for replacement in replacement_names:

                        random_metrics = []

                        for repeat in range(RANDOM_REPEATS):

                            rng = np.random.default_rng(
                                np.random.SeedSequence([
                                    RANDOM_SEED,
                                    obs_index,
                                    budget_index,
                                    repeat,
                                ])
                            )

                            random_selected = rng.choice(
                                score_values.size,
                                size=selected_count,
                                replace=False,
                            )

                            random_metrics.append(
                                evaluate_selection(
                                    baseline_chunks[space],
                                    candidate_chunks[space][replacement],
                                    counts,
                                    random_selected,
                                )
                            )

                        averaged = {
                            key: float(np.mean([
                                item[key] for item in random_metrics
                                if item[key] is not None
                            ]))
                            if any(
                                item[key] is not None
                                for item in random_metrics
                            )
                            else None
                            for key in random_metrics[0]
                            if key != "selected_chunks"
                        }

                        observation_rows.append({
                            "observation": filename,
                            "evaluation_space": space,
                            "selection_score": "random_control",
                            "replacement": replacement,
                            "selection_budget": budget,
                            "control_type": (
                                f"mean_of_{RANDOM_REPEATS}_random_selections"
                            ),
                            "selected_chunks": selected_count,
                            **averaged,
                        })

        rows.extend(observation_rows)

        baseline_global_asinh = float(
            np.average(
                baseline_chunks["asinh"],
                weights=counts,
            )
        )

        baseline_global_sci = float(
            np.average(
                baseline_chunks["sci"],
                weights=counts,
            )
        )

        print(
            f"[{obs_index:02d}/{len(names)}] {stem}: "
            f"eligible_chunks={int(eligible.sum()):,}; "
            f"U-Net baseline MAE(asinh)={baseline_global_asinh:.5f}; "
            f"U-Net baseline MAE(SCI)={baseline_global_sci:.6f}"
        )

        del (
            original, weight, valid, target_sci, target_asinh,
            prediction_sci, prediction_asinh, ensemble_asinh,
            peer_mean_asinh, ensemble_sci, peer_mean_sci,
            candidates, baseline, candidate_errors,
            score_vectors, yy, xx, pixel_chunk_ids, inverse,
        )

    macro = macro_summary(rows)

    write_csv(
        REPORT_DIR / "routing_by_observation.csv",
        rows,
    )

    write_csv(
        REPORT_DIR / "routing_macro_summary.csv",
        macro,
    )

    summary = {
        "stage": "Stage C selective model-routing feasibility",
        "observations": len(names),
        "baseline": "U-Net prediction across all eligible chunks",
        "replacement_candidates": list(replacement_names),
        "selection_scores": [
            "full_three_model_std",
            "unet_to_peer_mean_gap",
            "peer_gap_without_unet",
            "random_control",
        ],
        "budgets": list(BUDGETS),
        "random_control_repeats_per_observation": RANDOM_REPEATS,
        "transmission_chunk_size": CHUNK_SIZE,
        "minimum_reconstructed_valid_pixels_per_chunk": MIN_PIXELS_PER_CHUNK,
        "evaluation_spaces": {
            "asinh": "Absolute error in asinh(SCI / scale) space.",
            "sci": "Absolute error in original SCI units.",
        },
        "scale": SCALE,
        "selection": (
            "Select highest-scoring eligible transmission chunks "
            "independently within each observation."
        ),
        "replacement": (
            "Replace U-Net predictions inside selected chunks using "
            "an already-generated alternative prediction."
        ),
        "test_split_used": False,
        "caution": (
            "This is a validation-only routing control, not a new inference "
            "pass. It reuses existing predictions and does not demonstrate "
            "that additional-context iterative reconstruction will improve "
            "the scientific image."
        ),
    }

    (REPORT_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\n" + "=" * 78)
    print("SELECTIVE ROUTING FEASIBILITY COMPLETE")
    print("=" * 78)
    print(f"Observation-level rows: {len(rows):,}")
    print(f"Macro summary rows: {len(macro):,}")
    print(f"Reports: {REPORT_DIR}")
    print("No models trained or modified.")
    print("No test observations used.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
