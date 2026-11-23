#!/usr/bin/env python
"""Evaluate the best AstroRecoverAI HAGS U-Net checkpoint on the frozen test split.

The current HAGS evaluation dataset yields deterministic 256x256 sampled patches
(two patches per test observation in the current config), not exhaustive full-FITS
inference. All reconstruction errors are scored only at originally-valid pixels
that were simulated as missing (loss_mask = V * (1 - R)).
"""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from skimage.metrics import structural_similarity


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "hags_v2_validity_sidechannel.yaml"
DEFAULT_CHECKPOINT = ROOT / "checkpoints" / "hags_v2_unet_best.pt"
DEFAULT_OUTPUT = ROOT / "outputs" / "evaluation" / "hags_v2_unet_test"


def _json_number(value: float | int | np.number | None) -> float | int | None:
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _masked_regression(reference: np.ndarray, prediction: np.ndarray) -> dict[str, float | None]:
    """Metrics over flattened, already-selected missing-valid pixels."""
    ref = np.asarray(reference, dtype=np.float64).reshape(-1)
    pred = np.asarray(prediction, dtype=np.float64).reshape(-1)
    if ref.shape != pred.shape or ref.size == 0:
        raise ValueError("Metric inputs must be non-empty vectors with matching shapes")
    if not np.isfinite(ref).all() or not np.isfinite(pred).all():
        raise ValueError("Non-finite values found in metric inputs")
    error = pred - ref
    mae = float(np.mean(np.abs(error)))
    rmse = float(np.sqrt(np.mean(np.square(error))))
    return {
        "mae": mae,
        "rmse": rmse,
        "bias_prediction_minus_target": float(np.mean(error)),
    }


def _psnr(reference: np.ndarray, prediction: np.ndarray, data_range: float) -> float | None:
    ref = np.asarray(reference, dtype=np.float64).reshape(-1)
    pred = np.asarray(prediction, dtype=np.float64).reshape(-1)
    mse = float(np.mean(np.square(pred - ref)))
    if mse == 0.0:
        return None  # JSON null represents perfect/infinite PSNR.
    return float(10.0 * np.log10((data_range * data_range) / mse))


def _resolve_unet() -> type:
    """Resolve the repository's UNet class without assuming one package layout."""
    src_root = ROOT / "src"
    if str(src_root) not in sys.path:
        sys.path.insert(0, str(src_root))

    candidates: list[str] = [
        "astrorecover.models.unet",
        "astrorecover.model.unet",
        "astrorecover.networks.unet",
        "astrorecover.unet",
    ]
    package_root = src_root / "astrorecover"
    if package_root.exists():
        for path in sorted(package_root.rglob("*unet*.py")):
            if path.name == "__init__.py":
                continue
            relative = path.relative_to(src_root).with_suffix("")
            module_name = ".".join(relative.parts)
            if module_name not in candidates:
                candidates.append(module_name)

    errors: list[str] = []
    for module_name in candidates:
        try:
            module = importlib.import_module(module_name)
        except Exception as exc:  # keep trying other likely module paths
            errors.append(f"{module_name}: {type(exc).__name__}: {exc}")
            continue
        model_class = getattr(module, "UNet", None)
        if model_class is not None:
            return model_class

    detail = "\n  ".join(errors) if errors else "No candidate module exposed a class named UNet."
    raise ImportError(
        "Could not import the project's UNet class. Checked likely modules under src/astrorecover.\n  "
        + detail
    )


def _ssim_at_mask(reference: np.ndarray, prediction: np.ndarray,
                  mask: np.ndarray, data_range: float) -> tuple[float, np.ndarray]:
    """Return mean SSIM-map value at missing-valid pixel centers and the map."""
    _, ssim_map = structural_similarity(
        reference.astype(np.float64, copy=False),
        prediction.astype(np.float64, copy=False),
        data_range=float(data_range),
        full=True,
    )
    selected = np.asarray(mask, dtype=bool)
    values = np.asarray(ssim_map)[selected]
    if values.size == 0:
        raise ValueError("SSIM mask contains no scored pixels")
    return float(np.mean(values)), np.asarray(ssim_map, dtype=np.float32)


def evaluate(args: argparse.Namespace) -> int:
    config_path = args.config.resolve()
    checkpoint_path = args.checkpoint.resolve()
    output_dir = args.output_dir.resolve()

    if not config_path.is_file():
        raise FileNotFoundError(f"Config not found: {config_path}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise TypeError(f"Expected a YAML mapping in {config_path}")

    # This is our own trusted training checkpoint. Explicit weights_only=False
    # supports the metadata/RNG objects stored by the project's resumable trainer.
    try:
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )
    except TypeError:  # compatibility with PyTorch releases lacking this argument
        checkpoint = torch.load(checkpoint_path, map_location="cpu")

    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError("Checkpoint does not contain model_state_dict")
    if checkpoint.get("model_name", "UNet").lower() != "unet":
        raise ValueError(f"Expected a U-Net checkpoint, got {checkpoint.get('model_name')!r}")

    if args.device == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False")
    if device.type == "cuda" and device.index is not None and device.index >= torch.cuda.device_count():
        raise RuntimeError(
            f"Requested {device}, but only {torch.cuda.device_count()} CUDA device(s) are visible"
        )

    # Ensure imports work when this script is run directly from the repository.
    src_root = ROOT / "src"
    if str(src_root) not in sys.path:
        sys.path.insert(0, str(src_root))
    from astrorecover.data.hags_dataset import build_hags_dataloaders

    loaders, datasets = build_hags_dataloaders(config, project_root=ROOT)
    if "test" not in loaders or "test" not in datasets:
        raise KeyError("build_hags_dataloaders did not return a test loader/dataset")
    test_loader = loaders["test"]
    test_dataset = datasets["test"]

    UNet = _resolve_unet()
    model = UNet(
        in_channels=int(checkpoint.get("in_channels", 3)),
        out_channels=int(checkpoint.get("out_channels", 1)),
        base_channels=int(checkpoint.get("base_channels", 8)),
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device)
    model.eval()

    normalization_cfg = dict(config.get("normalization", {}))
    asinh_scale = float(normalization_cfg.get("scale", 0.01584292672164738))
    if not math.isfinite(asinh_scale) or asinh_scale <= 0:
        raise ValueError(f"Invalid asinh normalization scale: {asinh_scale}")

    # Collect patch arrays so PSNR uses one consistent data range over the test set.
    records: list[dict[str, Any]] = []
    target_valid_values: list[np.ndarray] = []
    model_missing_values: list[np.ndarray] = []
    target_missing_values: list[np.ndarray] = []
    baseline_missing_values: list[np.ndarray] = []
    model_missing_sci_values: list[np.ndarray] = []
    target_missing_sci_values: list[np.ndarray] = []
    preservation_checks = 0
    invalid_zero_checks = 0
    total_valid_pixels = 0
    total_missing_pixels = 0

    print("========== HAGS U-NET TEST EVALUATION ==========")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Checkpoint best epoch: {checkpoint.get('best_epoch', 'unknown')}")
    print(f"Checkpoint best validation missing L1: {checkpoint.get('best_validation_missing_l1', 'unknown')}")
    print(f"Test observations in dataset: {len(test_dataset.records)}")
    print(f"Test patches configured: {len(test_dataset)}")
    print(f"Asinh scale: {asinh_scale:.14g}")

    with torch.inference_mode():
        for batch_index, batch in enumerate(test_loader):
            inputs = batch["input"].to(device, non_blocking=(device.type == "cuda"))
            targets = batch["target"].to(device, non_blocking=(device.type == "cuda"))
            valid_masks = batch["valid_mask"].to(device, non_blocking=(device.type == "cuda"))
            received_masks = batch["received_mask"].to(device, non_blocking=(device.type == "cuda"))
            loss_masks = batch["loss_mask"].to(device, non_blocking=(device.type == "cuda"))

            predictions = model(inputs)
            if predictions.shape != targets.shape:
                raise RuntimeError(
                    f"Model output shape {tuple(predictions.shape)} does not match target "
                    f"shape {tuple(targets.shape)}"
                )
            if not torch.isfinite(predictions).all():
                raise FloatingPointError(f"Non-finite model output in test batch {batch_index}")

            # Receiver assembly: preserve every received value and only insert
            # predictions where a chunk was missing. Original-invalid pixels stay zero.
            assembled = torch.where(received_masks > 0.5, inputs[:, 0:1], predictions)
            assembled = torch.where(valid_masks > 0.5, assembled, torch.zeros_like(assembled))

            batch_size = int(inputs.shape[0])
            for item_index in range(batch_size):
                target = targets[item_index, 0].detach().cpu().numpy().astype(np.float32, copy=True)
                prediction = predictions[item_index, 0].detach().cpu().numpy().astype(np.float32, copy=True)
                observed = inputs[item_index, 0].detach().cpu().numpy().astype(np.float32, copy=True)
                valid = valid_masks[item_index, 0].detach().cpu().numpy() > 0.5
                received = received_masks[item_index, 0].detach().cpu().numpy() > 0.5
                missing_valid = loss_masks[item_index, 0].detach().cpu().numpy() > 0.5
                assembled_np = assembled[item_index, 0].detach().cpu().numpy().astype(np.float32, copy=True)

                if not np.array_equal(missing_valid, valid & (~received)):
                    raise AssertionError("loss_mask is inconsistent with valid_mask and received_mask")
                if not missing_valid.any():
                    raise ValueError("A test patch contains no originally-valid missing pixels")
                if not np.isfinite(target[valid]).all() or not np.isfinite(prediction[missing_valid]).all():
                    raise FloatingPointError("Non-finite target/prediction in scored pixels")

                # The output assembly must leave all received pixels bit-identical.
                if not np.array_equal(assembled_np[received], observed[received]):
                    raise AssertionError("Receiver assembly modified one or more received pixels")
                preservation_checks += int(received.sum())
                if np.any(assembled_np[~valid] != 0.0):
                    raise AssertionError("Originally-invalid pixels were not kept zero in assembled output")
                invalid_zero_checks += int((~valid).sum())

                target_missing = target[missing_valid].astype(np.float64)
                pred_missing = prediction[missing_valid].astype(np.float64)
                baseline_missing = np.zeros_like(target_missing)
                target_sci = asinh_scale * np.sinh(target_missing)
                pred_sci = asinh_scale * np.sinh(pred_missing)
                if not np.isfinite(target_sci).all() or not np.isfinite(pred_sci).all():
                    raise FloatingPointError("Inverse-asinh conversion produced non-finite SCI values")

                target_missing_values.append(target_missing)
                model_missing_values.append(pred_missing)
                baseline_missing_values.append(baseline_missing)
                target_valid_values.append(target[valid].astype(np.float64))
                target_missing_sci_values.append(target_sci)
                model_missing_sci_values.append(pred_sci)
                total_valid_pixels += int(valid.sum())
                total_missing_pixels += int(missing_valid.sum())

                filename_value = batch["filename"][item_index]
                target_name_value = batch["target_name"][item_index]
                origin = batch["origin_yx"][item_index].detach().cpu().numpy().tolist()
                sample_index = int(batch["sample_index"][item_index].item())
                records.append({
                    "filename": str(filename_value),
                    "target_name": str(target_name_value),
                    "origin_y": int(origin[0]),
                    "origin_x": int(origin[1]),
                    "sample_index": sample_index,
                    "target": target,
                    "prediction": prediction,
                    "observed": observed,
                    "assembled": assembled_np,
                    "valid": valid.astype(np.uint8),
                    "received": received.astype(np.uint8),
                    "missing_valid": missing_valid.astype(np.uint8),
                    "target_missing": target_missing,
                    "prediction_missing": pred_missing,
                    "target_sci_missing": target_sci,
                    "prediction_sci_missing": pred_sci,
                })

    if not records:
        raise RuntimeError("The test loader yielded no samples")

    target_norm_all = np.concatenate(target_missing_values)
    prediction_norm_all = np.concatenate(model_missing_values)
    baseline_norm_all = np.concatenate(baseline_missing_values)
    target_sci_all = np.concatenate(target_missing_sci_values)
    prediction_sci_all = np.concatenate(model_missing_sci_values)
    all_valid_targets = np.concatenate(target_valid_values)
    data_range = float(np.max(all_valid_targets) - np.min(all_valid_targets))
    if not math.isfinite(data_range) or data_range <= 0:
        raise ValueError(f"Invalid global normalized test data range: {data_range}")

    # Global errors are pixel-weighted across all scored missing-valid test pixels.
    model_norm_metrics = _masked_regression(target_norm_all, prediction_norm_all)
    baseline_norm_metrics = _masked_regression(target_norm_all, baseline_norm_all)
    model_norm_metrics["psnr_db"] = _psnr(target_norm_all, prediction_norm_all, data_range)
    baseline_norm_metrics["psnr_db"] = _psnr(target_norm_all, baseline_norm_all, data_range)

    model_sci_metrics = _masked_regression(target_sci_all, prediction_sci_all)
    baseline_sci_metrics = _masked_regression(target_sci_all, np.zeros_like(target_sci_all))
    target_sci_sum = float(np.sum(target_sci_all, dtype=np.float64))
    model_sci_sum = float(np.sum(prediction_sci_all, dtype=np.float64))
    baseline_sci_sum = 0.0
    model_sci_metrics["target_missing_region_sci_sum"] = target_sci_sum
    model_sci_metrics["prediction_missing_region_sci_sum"] = model_sci_sum
    model_sci_metrics["relative_missing_region_sci_sum_error_percent"] = (
        float(abs(model_sci_sum - target_sci_sum) / abs(target_sci_sum) * 100.0)
        if abs(target_sci_sum) > 1e-12 else None
    )
    baseline_sci_metrics["target_missing_region_sci_sum"] = target_sci_sum
    baseline_sci_metrics["prediction_missing_region_sci_sum"] = baseline_sci_sum
    baseline_sci_metrics["relative_missing_region_sci_sum_error_percent"] = (
        100.0 if abs(target_sci_sum) > 1e-12 else None
    )

    # SSIM map values are averaged only at centers belonging to the missing-valid mask.
    model_ssim_values: list[np.ndarray] = []
    baseline_ssim_values: list[np.ndarray] = []
    sample_rows: list[dict[str, Any]] = []
    for record in records:
        mask = record["missing_valid"].astype(bool)
        # SSIM is computed on the assembled receiver image, so known received
        # pixels are identical in the reference, U-Net reconstruction and baseline.
        model_ssim, _ = _ssim_at_mask(record["target"], record["assembled"], mask, data_range)
        baseline_image = np.where(record["received"].astype(bool), record["observed"], 0.0)
        baseline_image = np.where(record["valid"].astype(bool), baseline_image, 0.0).astype(np.float32)
        baseline_ssim, _ = _ssim_at_mask(record["target"], baseline_image, mask, data_range)
        model_ssim_values.append(np.full(int(mask.sum()), model_ssim, dtype=np.float64))
        baseline_ssim_values.append(np.full(int(mask.sum()), baseline_ssim, dtype=np.float64))

        patch_target = record["target_missing"]
        patch_prediction = record["prediction_missing"]
        patch_baseline = np.zeros_like(patch_target)
        patch_target_sci = record["target_sci_missing"]
        patch_prediction_sci = record["prediction_sci_missing"]
        sample_rows.append({
            "filename": record["filename"],
            "target_name": record["target_name"],
            "origin_y": record["origin_y"],
            "origin_x": record["origin_x"],
            "sample_index": record["sample_index"],
            "valid_pixels": int(record["valid"].sum()),
            "missing_valid_pixels": int(mask.sum()),
            "model_asinh_mae": _masked_regression(patch_target, patch_prediction)["mae"],
            "model_asinh_rmse": _masked_regression(patch_target, patch_prediction)["rmse"],
            "baseline_asinh_mae": _masked_regression(patch_target, patch_baseline)["mae"],
            "baseline_asinh_rmse": _masked_regression(patch_target, patch_baseline)["rmse"],
            "model_asinh_ssim_at_missing_centers": model_ssim,
            "baseline_asinh_ssim_at_missing_centers": baseline_ssim,
            "model_sci_mae": _masked_regression(patch_target_sci, patch_prediction_sci)["mae"],
            "model_sci_rmse": _masked_regression(patch_target_sci, patch_prediction_sci)["rmse"],
        })

    model_ssim_flat = np.concatenate(model_ssim_values)
    baseline_ssim_flat = np.concatenate(baseline_ssim_values)
    model_norm_metrics["ssim_mean_at_missing_pixel_centers"] = float(np.mean(model_ssim_flat))
    baseline_norm_metrics["ssim_mean_at_missing_pixel_centers"] = float(np.mean(baseline_ssim_flat))

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "sample_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(sample_rows[0].keys()))
        writer.writeheader()
        writer.writerows(sample_rows)

    if not args.no_save_arrays:
        arrays_path = output_dir / "test_predictions.npz"
        np.savez_compressed(
            arrays_path,
            target_normalized=np.stack([r["target"] for r in records]).astype(np.float32),
            prediction_normalized=np.stack([r["prediction"] for r in records]).astype(np.float32),
            observed_normalized=np.stack([r["observed"] for r in records]).astype(np.float32),
            assembled_normalized=np.stack([r["assembled"] for r in records]).astype(np.float32),
            valid_mask=np.stack([r["valid"] for r in records]).astype(np.uint8),
            received_mask=np.stack([r["received"] for r in records]).astype(np.uint8),
            missing_valid_mask=np.stack([r["missing_valid"] for r in records]).astype(np.uint8),
            filenames=np.asarray([r["filename"] for r in records]),
            target_names=np.asarray([r["target_name"] for r in records]),
            origins_yx=np.asarray([[r["origin_y"], r["origin_x"]] for r in records], dtype=np.int32),
            sample_indices=np.asarray([r["sample_index"] for r in records], dtype=np.int32),
        )

    unique_observations = sorted({r["filename"] for r in records})
    summary: dict[str, Any] = {
        "evaluation": {
            "scope": "deterministic sampled-patch evaluation; not exhaustive full-observation evaluation",
            "observation_count": len(unique_observations),
            "patch_count": len(records),
            "configured_patches_per_observation": int(config.get("patch", {}).get("evaluation_samples_per_image", 2)),
            "patch_size": int(config.get("patch", {}).get("size", 256)),
            "scored_missing_valid_pixels": total_missing_pixels,
            "valid_pixels_seen_in_patches": total_valid_pixels,
            "test_observation_filenames": unique_observations,
            "test_split_file": str((ROOT / "data" / "splits" / "test.txt").relative_to(ROOT)),
            "metric_aggregation": "pixel-weighted across all missing-valid pixels, except SSIM which averages SSIM-map values at missing-valid pixel centers",
        },
        "checkpoint": {
            "path": str(checkpoint_path),
            "model_name": checkpoint.get("model_name", "UNet"),
            "best_epoch": checkpoint.get("best_epoch"),
            "completed_epoch": checkpoint.get("completed_epoch", checkpoint.get("epoch")),
            "best_validation_missing_l1": _json_number(checkpoint.get("best_validation_missing_l1")),
            "train_missing_l1_at_best": _json_number(checkpoint.get("train_missing_l1")),
            "base_channels": int(checkpoint.get("base_channels", 8)),
            "in_channels": int(checkpoint.get("in_channels", 3)),
            "out_channels": int(checkpoint.get("out_channels", 1)),
        },
        "normalization": {
            "transform": "asinh(SCI / scale)",
            "inverse": "scale * sinh(normalized_value)",
            "scale": asinh_scale,
            "normalized_psnr_ssim_data_range": data_range,
            "data_range_definition": "max minus min of originally-valid normalized target pixels across evaluated test patches",
        },
        "metrics_on_missing_valid_pixels": {
            "unet_normalized_asinh": model_norm_metrics,
            "zero_filled_baseline_normalized_asinh": baseline_norm_metrics,
            "unet_original_sci_units": model_sci_metrics,
            "zero_filled_baseline_original_sci_units": baseline_sci_metrics,
        },
        "receiver_integrity": {
            "received_pixel_values_preserved_exactly": True,
            "received_pixel_values_checked": preservation_checks,
            "originally_invalid_pixels_kept_zero": True,
            "originally_invalid_pixels_checked": invalid_zero_checks,
            "note": "Invalid pixels remain excluded/zero-filled in this normalized patch artifact; no attempt is made to infer invalid sky data.",
        },
        "outputs": {
            "sample_metrics_csv": str(csv_path),
            "prediction_arrays": None if args.no_save_arrays else str(output_dir / "test_predictions.npz"),
        },
        "device": str(device),
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")

    print("\n========== RESULTS: U-NET VS ZERO-FILLED BASELINE ==========")
    print(f"Unique test observations: {len(unique_observations)}")
    print(f"Evaluated patches: {len(records)}")
    print(f"Missing-valid pixels scored: {total_missing_pixels:,}")
    print(f"Normalized asinh data range: {data_range:.6f}")
    print("\nNormalized asinh-space metrics (missing-valid pixels only):")
    for label, metrics in (("U-Net", model_norm_metrics), ("Zero-filled", baseline_norm_metrics)):
        print(
            f"{label:12s} MAE={metrics['mae']:.6f}  RMSE={metrics['rmse']:.6f}  "
            f"PSNR={metrics['psnr_db'] if metrics['psnr_db'] is not None else 'infinite'}  "
            f"SSIM={metrics['ssim_mean_at_missing_pixel_centers']:.6f}"
        )
    print("\nOriginal SCI-unit metrics (missing-valid pixels only):")
    for label, metrics in (("U-Net", model_sci_metrics), ("Zero-filled", baseline_sci_metrics)):
        print(
            f"{label:12s} MAE={metrics['mae']:.8g}  RMSE={metrics['rmse']:.8g}  "
            f"Bias={metrics['bias_prediction_minus_target']:.8g}"
        )
    print("\nReceiver integrity:")
    print(f"Received pixel values checked and preserved: {preservation_checks:,}")
    print(f"Originally-invalid pixels checked and kept zero: {invalid_zero_checks:,}")
    print("\nSaved:")
    print(f"  {summary_path}")
    print(f"  {csv_path}")
    if not args.no_save_arrays:
        print(f"  {output_dir / 'test_predictions.npz'}")
    print("\nNOTE: Results describe the configured deterministic test patches, not complete FITS images.")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N (default: auto)")
    parser.add_argument("--no-save-arrays", action="store_true", help="Save metrics only; skip the NPZ prediction archive")
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(evaluate(parse_args()))
