#!/usr/bin/env python
"""Run Stage A full-observation recovery on one or all frozen HAGS test observations."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from astrorecover.inference.checkpoint_loader import load_hags_checkpoint, resolve_device
from astrorecover.inference.fits_recovery import (
    build_recovered_sci,
    load_hags_observation,
    make_observation_loss_mask,
    make_summary,
    write_json,
    write_recovered_fits,
)
from astrorecover.inference.tiled_inference import TiledInferenceConfig, run_tiled_inference

MODEL_FILES = {
    "unet": ("checkpoints/hags_v2_unet_best.pt", "configs/hags_v2.yaml"),
    "nafnet": ("checkpoints/hags_v2_nafnet_best.pt", "configs/hags_v2_nafnet.yaml"),
    "restormer": ("checkpoints/hags_v2_restormer_best.pt", "configs/hags_v2_restormer.yaml"),
}
DEFAULT_VALIDITY_MANIFEST = ROOT / "data/processed/HAGS/validity_metadata/manifest.csv"
DEFAULT_TEST_SPLIT = ROOT / "data/splits/test.txt"
DEFAULT_IMAGE_DIR = ROOT / "data/raw/HAGS/images"


def _read_test_names(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(f"Test split file not found: {path}")
    names = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not names:
        raise ValueError(f"Test split is empty: {path}")
    if len(names) != len(set(names)):
        raise ValueError(f"Test split contains duplicate filenames: {path}")
    return names


def run_one(args: argparse.Namespace, filename: str, model_key: str, device: torch.device) -> dict[str, Any]:
    checkpoint_rel, config_rel = MODEL_FILES[model_key]
    config_path = ROOT / config_rel
    checkpoint_path = ROOT / checkpoint_rel
    yaml_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    norm_cfg = dict(yaml_config.get("normalization", {}))
    tx_cfg = dict(yaml_config.get("transmission", {}))
    asinh_scale = float(norm_cfg.get("scale", 0.01584292672164738))
    expected_bunit = str(norm_cfg.get("unit", "ELECTRONS/S"))

    fits_path = args.image_dir / filename
    observation = load_hags_observation(
        fits_path,
        validity_manifest=args.validity_manifest,
        expected_bunit=expected_bunit,
    )
    shape = observation.original_shape

    received, missing_chunks, missing_ids, chunks = make_observation_loss_mask(
        shape,
        chunk_size=args.chunk_size,
        loss_ratio=args.loss_ratio,
        seed=args.seed,
    )
    reconstruction_mask = observation.valid_mask & missing_chunks
    if not reconstruction_mask.any():
        raise RuntimeError(f"No valid missing pixels were generated for {filename}")

    normalized_reference = np.zeros(shape, dtype=np.float32)
    valid_values = observation.sci_float32[observation.valid_mask]
    normalized_reference[observation.valid_mask] = np.arcsinh(
        valid_values / np.float32(asinh_scale)
    ).astype(np.float32, copy=False)
    if not np.isfinite(normalized_reference[observation.valid_mask]).all():
        raise FloatingPointError(f"Normalization produced non-finite values for {filename}")

    model, model_metadata = load_hags_checkpoint(
        checkpoint_path,
        config_path,
        device=device,
    )
    tile_config = TiledInferenceConfig(
        tile_size=args.tile_size,
        overlap=args.overlap,
        chunk_size=args.chunk_size,
        batch_size=args.tile_batch_size,
    )
    predicted_normalized, tile_count = run_tiled_inference(
        model,
        normalized_reference,
        received,
        observation.valid_mask,
        device=device,
        config=tile_config,
    )
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    recovered_sci = build_recovered_sci(
        observation,
        predicted_normalized,
        reconstruction_mask,
        asinh_scale=asinh_scale,
    )
    summary = make_summary(
        observation,
        recovered_sci,
        normalized_reference,
        predicted_normalized,
        received,
        missing_chunks,
        reconstruction_mask,
        missing_chunk_count=len(missing_ids),
        total_chunk_count=len(chunks),
        tile_count=tile_count,
        seed=args.seed,
        loss_ratio=args.loss_ratio,
        chunk_size=args.chunk_size,
        tile_size=args.tile_size,
        overlap=args.overlap,
        asinh_scale=asinh_scale,
        model_metadata=model_metadata,
        device=str(device),
    )

    stem = Path(filename).stem
    output_dir = args.output_dir / model_key / stem
    output_dir.mkdir(parents=True, exist_ok=True)
    fits_output = output_dir / f"{stem}_{model_key}_recovered.fits"
    write_recovered_fits(
        observation,
        fits_output,
        recovered_sci,
        received,
        reconstruction_mask,
        missing_chunk_mask=missing_chunks,
        model_name=model_metadata["model_name"],
        seed=args.seed,
        loss_ratio=args.loss_ratio,
        tile_size=args.tile_size,
        overlap=args.overlap,
        asinh_scale=asinh_scale,
    )
    summary["outputs"] = {"recovered_fits": str(fits_output)}
    summary_path = write_json(output_dir / "summary.json", summary)

    print(f"\n[{model_key.upper()}] {filename}")
    print(f"  Shape: {shape}; tiles: {tile_count}; missing chunks: {len(missing_ids)}/{len(chunks)}")
    print(f"  Missing-valid pixels scored: {int(reconstruction_mask.sum()):,}")
    print(
        "  Asinh MAE/RMSE/PSNR: "
        f"{summary['metrics_on_missing_valid_pixels']['normalized_asinh']['mae']:.6f} / "
        f"{summary['metrics_on_missing_valid_pixels']['normalized_asinh']['rmse']:.6f} / "
        f"{summary['metrics_on_missing_valid_pixels']['normalized_asinh']['psnr_db']}"
    )
    print(f"  FITS: {fits_output}")
    print(f"  Summary: {summary_path}")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--filename", help="One exact FITS filename from data/splits/test.txt")
    parser.add_argument("--all-test", action="store_true", help="Process all frozen test observations")
    parser.add_argument("--model", choices=["unet", "nafnet", "restormer", "all"], default="all")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--loss-ratio", type=float, default=0.30)
    parser.add_argument("--chunk-size", type=int, default=32)
    parser.add_argument("--tile-size", type=int, default=256)
    parser.add_argument("--overlap", type=int, default=64)
    parser.add_argument("--tile-batch-size", type=int, default=2)
    parser.add_argument("--image-dir", type=Path, default=DEFAULT_IMAGE_DIR)
    parser.add_argument("--validity-manifest", type=Path, default=DEFAULT_VALIDITY_MANIFEST)
    parser.add_argument("--test-split", type=Path, default=DEFAULT_TEST_SPLIT)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/stage_a")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.seed < 0:
        raise ValueError("seed must be non-negative")
    if not 0.0 <= args.loss_ratio < 1.0:
        raise ValueError("loss-ratio must be in [0,1)")
    if args.chunk_size < 1:
        raise ValueError("chunk-size must be >=1")
    if args.tile_size % args.chunk_size:
        raise ValueError("tile-size must be divisible by chunk-size")
    if args.overlap < 0 or args.overlap >= args.tile_size:
        raise ValueError("overlap must be in [0,tile-size)")
    if (args.tile_size - args.overlap) % args.chunk_size:
        raise ValueError("tile stride must be divisible by chunk-size")

    test_names = _read_test_names(args.test_split)
    if args.all_test and args.filename:
        raise ValueError("Use either --all-test or --filename, not both")
    if args.all_test:
        filenames = test_names
    elif args.filename:
        if args.filename not in test_names:
            raise ValueError(f"{args.filename!r} is not present in the frozen test split")
        filenames = [args.filename]
    else:
        # Pilot default: first filename in the frozen test split.
        filenames = [test_names[0]]

    model_keys = list(MODEL_FILES) if args.model == "all" else [args.model]
    device = resolve_device(args.device)
    print("========== ASTRORECOVERAI STAGE A: FULL-OBSERVATION RECOVERY ==========")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")
    print(f"Observations: {len(filenames)}")
    print(f"Models: {', '.join(model_keys)}")
    print(f"Global chunk loss: {args.loss_ratio:.1%}; chunk={args.chunk_size}px")
    print(f"Tiles: {args.tile_size}px; overlap={args.overlap}px; batch={args.tile_batch_size}")
    print("Validity packet: required and verified against SCI/WHT")

    for filename in filenames:
        for model_key in model_keys:
            run_one(args, filename, model_key, device)
    print("\nStage A run completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
