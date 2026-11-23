#!/usr/bin/env python3
"""Train AstroRecoverAI U-Net on one real HAGS training patch for demonstration.

This is an intentionally overfit, single-patch demonstration. It is NOT the
primary experiment and must not be reported as validation/test performance.
The primary YAML file is loaded but never modified on disk.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from astrorecover.data.hags_dataset import build_hags_dataloaders
from astrorecover.models.unet import UNet
from astrorecover.training.train_hags_unet import masked_missing_l1


PROJECT_ROOT = Path.cwd().resolve()
if not (PROJECT_ROOT / "configs/hags_v2_validity_sidechannel.yaml").is_file():
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs/hags_v2_validity_sidechannel.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--patch-size", type=int, default=128)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--cpu", action="store_true", help="Force CPU even if CUDA is available")
    return parser.parse_args()


def masked_mae(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> float:
    with torch.no_grad():
        weights = mask.to(dtype=prediction.dtype)
        denom = weights.sum()
        if denom.item() <= 0:
            raise ValueError("Selected demo patch contains no missing valid pixels")
        return float(((prediction - target).abs() * weights).sum().div(denom).item())


def assembled_image(y: np.ndarray, received: np.ndarray, valid: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    """Preserve received valid values; fill only missing valid positions."""
    output = np.full(y.shape, np.nan, dtype=np.float32)
    keep = (valid > 0.5) & (received > 0.5)
    fill = (valid > 0.5) & (received <= 0.5)
    output[keep] = y[keep]
    output[fill] = prediction[fill]
    return output


def main() -> None:
    args = parse_args()
    if args.patch_size < 32 or args.patch_size % 32 != 0:
        raise ValueError("For this chunking demo, --patch-size must be >=32 and divisible by 32")
    if args.steps < 1:
        raise ValueError("--steps must be >= 1")
    if args.learning_rate <= 0:
        raise ValueError("--learning-rate must be positive")

    config_path = args.config.expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Config not found: {config_path}")
    config: dict[str, Any] = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}

    # Demo-only in-memory overrides. The committed primary YAML is not edited.
    config.setdefault("patch", {})["size"] = args.patch_size
    config["patch"]["samples_per_image_per_epoch"] = 1
    config["patch"]["evaluation_samples_per_image"] = 1

    seed = int(config.get("project", {}).get("seed", 42))
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(min(torch.get_num_threads(), 4))

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    # Build the normal frozen-split datasets; use ONLY one training sample.
    _, datasets = build_hags_dataloaders(config, project_root=PROJECT_ROOT)
    train_dataset = datasets["train"]
    if args.sample_index < 0 or args.sample_index >= len(train_dataset):
        raise IndexError(f"sample index {args.sample_index} outside training dataset of length {len(train_dataset)}")
    train_dataset.set_epoch(0)
    sample = train_dataset[args.sample_index]

    x = sample["input"].unsqueeze(0).to(device=device, dtype=torch.float32)
    target = sample["target"].unsqueeze(0).to(device=device, dtype=torch.float32)
    loss_mask = sample["loss_mask"].unsqueeze(0).to(device=device, dtype=torch.float32)

    if x.shape[1] != 3 or target.shape[1] != 1:
        raise ValueError(f"Expected [Y,R,V] -> X, got input {tuple(x.shape)}, target {tuple(target.shape)}")
    if int(loss_mask.sum().item()) <= 0:
        raise ValueError("Selected patch has no missing valid pixels; choose another --sample-index")

    model_cfg = config.get("model", {})
    model = UNet(
        in_channels=int(model_cfg.get("in_channels", 3)),
        out_channels=int(model_cfg.get("out_channels", 1)),
        base_channels=int(model_cfg.get("base_channels", 8)),
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    model.eval()
    with torch.no_grad():
        initial_prediction = model(x)
        initial_mae = masked_mae(initial_prediction, target, loss_mask)

    losses: list[float] = []
    start = time.perf_counter()
    model.train()
    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        prediction = model(x)
        loss = masked_missing_l1(prediction, target, loss_mask)
        if not torch.isfinite(loss).item():
            raise FloatingPointError(f"Non-finite demo loss at step {step}")
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().item()))
        if step == 1 or step % 25 == 0 or step == args.steps:
            print(f"Step {step:04d}/{args.steps} | missing-region L1={losses[-1]:.6f}", flush=True)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start

    model.eval()
    with torch.no_grad():
        final_prediction = model(x)
        final_mae = masked_mae(final_prediction, target, loss_mask)

    # Convert tensors to 2-D arrays for plots.
    input_np = x[0].detach().cpu().numpy()
    target_np = target[0, 0].detach().cpu().numpy()
    loss_mask_np = loss_mask[0, 0].detach().cpu().numpy()
    initial_np = initial_prediction[0, 0].detach().cpu().numpy()
    final_np = final_prediction[0, 0].detach().cpu().numpy()
    y_np, received_np, valid_np = input_np[0], input_np[1], input_np[2]

    reference_display = np.where(valid_np > 0.5, target_np, np.nan)
    received_display = np.where((valid_np > 0.5) & (received_np > 0.5), y_np, np.nan)
    before_assembled = assembled_image(y_np, received_np, valid_np, initial_np)
    after_assembled = assembled_image(y_np, received_np, valid_np, final_np)
    missing_error = np.where(loss_mask_np > 0.5, np.abs(final_np - target_np), np.nan)

    valid_values = target_np[valid_np > 0.5]
    if valid_values.size == 0:
        raise ValueError("Selected patch has no originally valid pixels")
    vmin, vmax = np.percentile(valid_values, [1, 99])
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin == vmax:
        vmin, vmax = float(np.nanmin(valid_values)), float(np.nanmax(valid_values) + 1e-6)

    output_dir = PROJECT_ROOT / "reports" / "demo"
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 4, figsize=(19, 9))
    panels = [
        (reference_display, "1. Reference SCI (ground truth)", "gray", vmin, vmax),
        (received_display, "2. Received SCI Y (missing hidden)", "gray", vmin, vmax),
        (received_np, "3. Received mask R (white=received)", "gray", 0, 1),
        (valid_np, "4. Validity mask V (white=valid)", "gray", 0, 1),
        (loss_mask_np, "5. Loss mask M=V(1-R)", "gray", 0, 1),
        (before_assembled, "6. Assembled before training", "gray", vmin, vmax),
        (after_assembled, "7. Assembled after demo training", "gray", vmin, vmax),
        (missing_error, "8. Absolute error on missing valid pixels", "magma", 0, None),
    ]
    for ax, (image, title, cmap, lo, hi) in zip(axes.flat, panels):
        shown = ax.imshow(image, cmap=cmap, origin="lower", vmin=lo, vmax=hi)
        ax.set_title(title, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(shown, ax=ax, fraction=0.046, pad=0.03)
    fig.suptitle(
        f"AstroRecoverAI single-patch demonstration | {args.patch_size}×{args.patch_size} | {args.steps} updates\n"
        "DEMONSTRATION ONLY: repeated training on one training patch; not generalization evidence",
        fontsize=13,
    )
    fig.tight_layout()
    figure_path = output_dir / "single_patch_before_after.png"
    fig.savefig(figure_path, dpi=170, bbox_inches="tight")
    plt.close(fig)

    curve_path = output_dir / "single_patch_loss_curve.png"
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(np.arange(1, len(losses) + 1), losses)
    ax.set_xlabel("Optimizer update")
    ax.set_ylabel("Missing-region L1 loss")
    ax.set_title("Single-patch demonstration training loss")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(curve_path, dpi=170, bbox_inches="tight")
    plt.close(fig)

    history_path = output_dir / "single_patch_loss_history.csv"
    with history_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["step", "missing_region_l1"])
        writer.writerows(enumerate(losses, start=1))

    checkpoint_path = output_dir / "single_patch_demo_unet.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_name": "UNet",
            "in_channels": 3,
            "out_channels": 1,
            "base_channels": int(model_cfg.get("base_channels", 8)),
            "patch_size": args.patch_size,
            "demo_only": True,
            "training_steps": args.steps,
            "learning_rate": args.learning_rate,
            "initial_missing_region_l1": initial_mae,
            "final_missing_region_l1": final_mae,
            "warning": "Single-patch overfit demonstration; not a research baseline or generalization result.",
        },
        checkpoint_path,
    )

    valid_count = int((valid_np > 0.5).sum())
    missing_valid_count = int((loss_mask_np > 0.5).sum())
    received_valid_count = int(((valid_np > 0.5) & (received_np > 0.5)).sum())
    reduction = (1.0 - final_mae / initial_mae) * 100 if initial_mae > 0 else float("nan")

    summary = {
        "device": str(device),
        "patch_shape": [args.patch_size, args.patch_size],
        "input_shape": list(x.shape),
        "target_shape": list(target.shape),
        "valid_pixels": valid_count,
        "received_valid_pixels": received_valid_count,
        "missing_valid_pixels": missing_valid_count,
        "training_steps": args.steps,
        "learning_rate_demo_only": args.learning_rate,
        "initial_missing_region_l1": initial_mae,
        "final_missing_region_l1": final_mae,
        "same_patch_loss_reduction_percent": reduction,
        "training_seconds": elapsed,
        "figure": str(figure_path),
        "loss_curve": str(curve_path),
        "checkpoint": str(checkpoint_path),
        "caveat": "Overfit demonstration on one training patch; do not report as validation/test performance.",
    }
    summary_path = output_dir / "single_patch_demo_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n===== SINGLE-PATCH DEMO SUMMARY =====")
    print(json.dumps(summary, indent=2))
    print("\nDEMO COMPLETE")


if __name__ == "__main__":
    main()
