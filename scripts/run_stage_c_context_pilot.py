#!/usr/bin/env python
"""Stage C: expanded-context Restormer inference pilot on validation data."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from astropy.io import fits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from astrorecover.inference.checkpoint_loader import (
    load_hags_checkpoint,
    resolve_device,
)
from astrorecover.inference.fits_recovery import load_hags_observation
from astrorecover.inference.tiled_inference import (
    TiledInferenceConfig,
    run_tiled_inference,
)

SCALE = 0.01584292672164738
CHUNK_SIZE = 32

CHECKPOINT = ROOT / "checkpoints" / "hags_v2_restormer_best.pt"
CONFIG = ROOT / "configs" / "hags_v2_restormer.yaml"
SPLIT = ROOT / "data" / "splits" / "val.txt"
IMAGE_DIR = ROOT / "data" / "raw" / "HAGS" / "images"
VALIDITY_MANIFEST = (
    ROOT / "data" / "processed" / "HAGS" /
    "validity_metadata" / "manifest.csv"
)
BASELINE_DIR = ROOT / "outputs" / "stage_c_validation" / "restormer"

OUTPUT_DIR = ROOT / "outputs" / "stage_c_context_pilot_v1"

TILE_CONFIGS = (
    (384, 96),
    (512, 128),
)


def read_validation_names() -> list[str]:
    if not SPLIT.is_file():
        raise FileNotFoundError(SPLIT)

    names = [
        line.strip()
        for line in SPLIT.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]

    if len(names) != 24 or len(names) != len(set(names)):
        raise ValueError("Expected 24 unique frozen validation observations.")

    return names


def calculate_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
) -> dict:
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)

    if prediction.shape != target.shape:
        raise ValueError("Prediction/target shape mismatch.")

    if not (
        np.isfinite(prediction).all()
        and np.isfinite(target).all()
    ):
        raise FloatingPointError("Non-finite metric values.")

    error = prediction - target

    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "signed_bias": float(np.mean(error)),
    }


def relative_reduction(baseline: float, candidate: float) -> float:
    if baseline <= 0:
        return float("nan")

    return float((baseline - candidate) / baseline * 100.0)


def load_baseline_and_masks(
    filename: str,
    valid_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:

    stem = Path(filename).stem

    product = (
        BASELINE_DIR / stem /
        f"{stem}_restormer_recovered.fits"
    )

    if not product.is_file():
        raise FileNotFoundError(product)

    model_masks = {}

    for model in ("unet", "nafnet", "restormer"):
        model_product = (
            ROOT / "outputs" / "stage_c_validation" /
            model / stem / f"{stem}_{model}_recovered.fits"
        )

        if not model_product.is_file():
            raise FileNotFoundError(model_product)

        with fits.open(
            model_product,
            memmap=True,
            lazy_load_hdus=True,
        ) as hdul:

            model_masks[model] = (
                np.asarray(
                    hdul["CHUNK_RECEIVED"].data,
                    dtype=bool,
                ).copy(),
                np.asarray(
                    hdul["RECOVERY_MASK"].data,
                    dtype=bool,
                ).copy(),
            )

    received, recovery_mask = model_masks["restormer"]

    for model, masks in model_masks.items():
        if not np.array_equal(masks[0], received):
            raise AssertionError(
                f"{filename}: CHUNK_RECEIVED differs for {model}"
            )

        if not np.array_equal(masks[1], recovery_mask):
            raise AssertionError(
                f"{filename}: RECOVERY_MASK differs for {model}"
            )

    expected_mask = valid_mask & ~received

    if not np.array_equal(recovery_mask, expected_mask):
        raise AssertionError(
            f"{filename}: recovery mask is not valid & missing"
        )

    with fits.open(
        product,
        memmap=True,
        lazy_load_hdus=True,
    ) as hdul:

        sci_header = hdul["SCI_RECOVERED"].header
        baseline_sci = np.asarray(
            hdul["SCI_RECOVERED"].data[recovery_mask],
            dtype=np.float64,
        ).copy()

        header_values = {
            "seed": int(sci_header["ARCSEED"]),
            "loss_ratio": float(sci_header["ARCLRAT"]),
            "baseline_tile": int(sci_header["ARCTILE"]),
            "baseline_overlap": int(sci_header["ARCOVLP"]),
            "scale": float(sci_header["ARCSCALE"]),
        }

    if header_values["baseline_tile"] != 256:
        raise ValueError(f"{filename}: expected 256-pixel baseline tiles")

    if header_values["baseline_overlap"] != 64:
        raise ValueError(f"{filename}: expected 64-pixel baseline overlap")

    if not math.isclose(
        header_values["scale"], SCALE, rel_tol=1e-12, abs_tol=0
    ):
        raise ValueError(f"{filename}: normalization scale mismatch")

    if not np.isfinite(baseline_sci).all():
        raise FloatingPointError("Baseline recovered SCI contains non-finite values.")

    return received, recovery_mask, baseline_sci, header_values


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--limit",
        type=int,
        default=1,
        help="Number of validation observations to process; default 1 for GPU pilot.",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args()

    if args.limit < 1 or args.limit > 24:
        raise ValueError("--limit must be between 1 and 24")

    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output directory already exists; refusing to overwrite: {OUTPUT_DIR}"
        )

    names = read_validation_names()[:args.limit]

    yaml_config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    expected_bunit = str(
        yaml_config.get("normalization", {}).get("unit", "ELECTRONS/S")
    )

    device = resolve_device(args.device)

    print("=" * 78)
    print("ASTRORECOVERAI STAGE C: EXPANDED-CONTEXT RESTORMER PILOT")
    print("=" * 78)
    print(f"Validation observations: {len(names)}")
    print(f"Device: {device}")
    print(f"Batch size: {args.batch_size}")
    print(f"Baseline: tile=256, overlap=64, stride=192")
    print(f"Candidate configurations: {TILE_CONFIGS}")
    print("Checkpoint: existing frozen Restormer checkpoint")
    print("Training: NONE")
    print("Test split: NOT USED")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")

    model, model_metadata = load_hags_checkpoint(
        CHECKPOINT,
        CONFIG,
        device=device,
    )

    print(f"Model parameters: {model_metadata['parameter_count']:,}")

    rows = []

    for obs_index, filename in enumerate(names, start=1):

        print(f"\n[{obs_index:02d}/{len(names)}] {filename}")

        observation = load_hags_observation(
            IMAGE_DIR / filename,
            validity_manifest=VALIDITY_MANIFEST,
            expected_bunit=expected_bunit,
        )

        shape = observation.original_shape
        valid = observation.valid_mask

        received, recovery_mask, baseline_sci, metadata = (
            load_baseline_and_masks(filename, valid)
        )

        if not np.any(recovery_mask):
            raise ValueError(f"{filename}: empty recovery mask")

        normalized_reference = np.zeros(shape, dtype=np.float32)

        normalized_reference[valid] = np.arcsinh(
            observation.sci_float32[valid] / np.float32(SCALE)
        ).astype(np.float32)

        if not np.isfinite(normalized_reference).all():
            raise FloatingPointError(
                f"{filename}: non-finite normalized reference"
            )

        target_sci = observation.sci_float32[recovery_mask].astype(
            np.float64
        )

        target_norm = normalized_reference[recovery_mask].astype(
            np.float64
        )

        baseline_norm = np.arcsinh(
            baseline_sci / SCALE
        )

        baseline_metrics_sci = calculate_metrics(
            baseline_sci, target_sci
        )

        baseline_metrics_norm = calculate_metrics(
            baseline_norm, target_norm
        )

        print(
            f"  Reconstructed valid pixels: {int(recovery_mask.sum()):,}"
        )
        print(
            f"  Original seed/loss: "
            f"{metadata['seed']} / {metadata['loss_ratio']:.4f}"
        )
        print(
            f"  Baseline SCI MAE: "
            f"{baseline_metrics_sci['mae']:.8f}"
        )

        missing_chunks = ~received

        for tile_size, overlap in TILE_CONFIGS:

            config = TiledInferenceConfig(
                tile_size=tile_size,
                overlap=overlap,
                chunk_size=CHUNK_SIZE,
                batch_size=args.batch_size,
            )
            config.validate()

            # Enforce the same 25% overlap as the baseline.
            if not math.isclose(
                overlap / tile_size, 0.25, abs_tol=1e-12
            ):
                raise AssertionError("Candidate overlap ratio changed.")

            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)

            start_time = time.perf_counter()

            predicted_normalized, tile_count = run_tiled_inference(
                model,
                normalized_reference,
                received,
                valid,
                device=device,
                config=config,
            )

            if device.type == "cuda":
                torch.cuda.synchronize(device)
                peak_memory_gb = (
                    torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                )
            else:
                peak_memory_gb = None

            elapsed = time.perf_counter() - start_time

            prediction_norm = predicted_normalized[
                recovery_mask
            ].astype(np.float64)

            prediction_sci = SCALE * np.sinh(prediction_norm)

            if not (
                np.isfinite(prediction_norm).all()
                and np.isfinite(prediction_sci).all()
            ):
                raise FloatingPointError(
                    f"{filename}: non-finite expanded-context prediction"
                )

            metrics_norm = calculate_metrics(
                prediction_norm, target_norm
            )

            metrics_sci = calculate_metrics(
                prediction_sci, target_sci
            )

            norm_reduction = relative_reduction(
                baseline_metrics_norm["mae"],
                metrics_norm["mae"],
            )

            sci_reduction = relative_reduction(
                baseline_metrics_sci["mae"],
                metrics_sci["mae"],
            )

            label = f"tile{tile_size}_overlap{overlap}"
            output_folder = OUTPUT_DIR / label
            output_folder.mkdir(parents=True, exist_ok=True)

            output_path = output_folder / f"{Path(filename).stem}.npz"

            packed_mask = np.packbits(
                recovery_mask.ravel(order="C"),
                bitorder="little",
            )

            np.savez_compressed(
                output_path,
                prediction_asinh=predicted_normalized[
                    recovery_mask
                ].astype(np.float32),
                recovery_mask_packed=packed_mask,
                shape=np.asarray(shape, dtype=np.int32),
                flatten_order=np.asarray("C"),
                tile_size=np.asarray(tile_size),
                overlap=np.asarray(overlap),
                stride=np.asarray(config.stride),
                scale=np.asarray(SCALE),
                seed=np.asarray(metadata["seed"]),
                loss_ratio=np.asarray(metadata["loss_ratio"]),
            )

            row = {
                "observation": filename,
                "tile_size": tile_size,
                "overlap": overlap,
                "stride": config.stride,
                "batch_size": args.batch_size,
                "tiles_evaluated": tile_count,
                "reconstructed_valid_pixels": int(recovery_mask.sum()),
                "runtime_seconds": elapsed,
                "peak_gpu_memory_gb": peak_memory_gb,
                "baseline_sci_mae": baseline_metrics_sci["mae"],
                "candidate_sci_mae": metrics_sci["mae"],
                "sci_mae_reduction_pct": sci_reduction,
                "baseline_asinh_mae": baseline_metrics_norm["mae"],
                "candidate_asinh_mae": metrics_norm["mae"],
                "asinh_mae_reduction_pct": norm_reduction,
                "candidate_sci_bias": metrics_sci["signed_bias"],
                "output_npz": str(output_path),
            }

            rows.append(row)

            print(
                f"  [{label}] tiles={tile_count}; "
                f"time={elapsed:.1f}s; "
                f"peak_GPU={peak_memory_gb}; "
                f"SCI_MAE={metrics_sci['mae']:.8f}; "
                f"SCI_reduction={sci_reduction:+.3f}%; "
                f"asinh_reduction={norm_reduction:+.3f}%"
            )

            del predicted_normalized, prediction_norm, prediction_sci
            if device.type == "cuda":
                torch.cuda.empty_cache()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with (OUTPUT_DIR / "pilot_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    protocol = {
        "stage": "Stage C expanded-context Restormer inference pilot",
        "observations_processed": len(names),
        "observations": names,
        "baseline": {
            "tile_size": 256,
            "overlap": 64,
            "stride": 192,
        },
        "candidate_configurations": [
            {
                "tile_size": size,
                "overlap": overlap,
                "stride": size - overlap,
            }
            for size, overlap in TILE_CONFIGS
        ],
        "overlap_ratio": 0.25,
        "chunk_size": CHUNK_SIZE,
        "batch_size": args.batch_size,
        "device": str(device),
        "checkpoint": str(CHECKPOINT),
        "checkpoint_metadata": model_metadata,
        "normalization": {
            "transform": "asinh(SCI / scale)",
            "scale": SCALE,
        },
        "mask_source": (
            "Existing Stage C Restormer validation FITS products. "
            "CHUNK_RECEIVED and RECOVERY_MASK are cross-checked "
            "against all three model products."
        ),
        "test_split_used": False,
        "training_performed": False,
        "outputs": [
            "pilot_metrics.csv",
            "tile384_overlap96/*.npz",
            "tile512_overlap128/*.npz",
        ],
        "caution": (
            "This pilot tests inference-context changes only. "
            "It does not establish a refined iterative reconstruction system."
        ),
    }

    (OUTPUT_DIR / "protocol.json").write_text(
        json.dumps(protocol, indent=2, default=str) + "\n",
        encoding="utf-8",
    )

    print("\n" + "=" * 78)
    print("EXPANDED-CONTEXT PILOT COMPLETE")
    print("=" * 78)
    print(f"Results: {OUTPUT_DIR / 'pilot_metrics.csv'}")
    print("Existing Stage A and Stage C FITS products were not modified.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
