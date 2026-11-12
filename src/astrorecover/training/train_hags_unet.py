"""Train the U-Net baseline on real HAGS FITS patches (not the RGB demo dataset)."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch import nn

from astrorecover.data.hags_dataset import build_hags_dataloaders
from astrorecover.models.unet import UNet

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def masked_missing_l1(prediction: torch.Tensor, target: torch.Tensor,
                      loss_mask: torch.Tensor) -> torch.Tensor:
    """L1 only on originally valid pixels whose chunks were not received."""
    if prediction.shape != target.shape or prediction.shape != loss_mask.shape:
        raise ValueError(
            f"prediction, target and loss_mask shapes must match; got "
            f"{prediction.shape}, {target.shape}, {loss_mask.shape}"
        )
    weights = loss_mask.to(dtype=prediction.dtype)
    denominator = weights.sum()
    if denominator.detach().item() <= 0:
        raise ValueError("Batch has no valid missing pixels; cannot compute missing-region loss")
    return (torch.abs(prediction - target) * weights).sum() / denominator


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_config(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError("Config root must be a YAML mapping")
    return data


def _run_epoch(model: nn.Module, loader: Any, device: torch.device,
               optimizer: torch.optim.Optimizer | None = None,
               dataset: Any | None = None, epoch: int = 0) -> float:
    training = optimizer is not None
    if training:
        model.train()
        if dataset is not None:
            dataset.set_epoch(epoch)
    else:
        model.eval()
    total_loss = 0.0
    total_batches = 0
    for batch in loader:
        x = batch["input"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)
        loss_mask = batch["loss_mask"].to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
            prediction = model(x)
            loss = masked_missing_l1(prediction, target, loss_mask)
            loss.backward()
            optimizer.step()
        else:
            with torch.no_grad():
                prediction = model(x)
                loss = masked_missing_l1(prediction, target, loss_mask)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite loss encountered")
        total_loss += float(loss.detach())
        total_batches += 1
    if total_batches == 0:
        raise RuntimeError("DataLoader produced no batches")
    return total_loss / total_batches


def train(config_path: Path, *, cpu: bool = False) -> Path:
    config = _load_config(config_path)
    seed = int(config.get("project", {}).get("seed", 42))
    _seed_everything(seed)
    loaders, datasets = build_hags_dataloaders(config, project_root=PROJECT_ROOT)

    model_cfg = dict(config.get("model", {}))
    training_cfg = dict(config.get("training", {}))
    model = UNet(
        in_channels=3,
        out_channels=1,
        base_channels=int(model_cfg.get("base_channels", 16)),
    )
    device = torch.device("cuda" if torch.cuda.is_available() and not cpu else "cpu")
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(training_cfg.get("learning_rate", 1e-4)))
    epochs = int(training_cfg.get("epochs", 20))
    if epochs < 1:
        raise ValueError("training.epochs must be >= 1")

    output_value = Path(training_cfg.get("checkpoint", "checkpoints/hags_v2_unet_best.pt"))
    output_path = output_value if output_value.is_absolute() else PROJECT_ROOT / output_value
    output_path.parent.mkdir(parents=True, exist_ok=True)
    split_metadata_path = PROJECT_ROOT / "data/splits/split_metadata.json"
    split_metadata = json.loads(split_metadata_path.read_text()) if split_metadata_path.exists() else {}

    print(f"Device: {device}")
    print(f"HAGS train images: {len(datasets['train'].records)} | patches/epoch: {len(datasets['train'])}")
    print(f"Validation images: {len(datasets['val'].records)} | test images reserved: {len(datasets['test'].records)}")
    print(f"Model: U-Net | input channels=3 | output channels=1")
    best_val = float("inf")
    for epoch in range(1, epochs + 1):
        train_loss = _run_epoch(
            model, loaders["train"], device, optimizer,
            dataset=datasets["train"], epoch=epoch - 1,
        )
        val_loss = _run_epoch(model, loaders["val"], device)
        print(f"Epoch {epoch:03d}/{epochs} | missing-region train L1={train_loss:.6f} "
              f"| val L1={val_loss:.6f}")
        if val_loss < best_val:
            best_val = val_loss
            torch.save({
                "model_state_dict": model.state_dict(),
                "model_name": "UNet",
                "in_channels": 3,
                "out_channels": 1,
                "base_channels": int(model_cfg.get("base_channels", 16)),
                "patch_size": int(config.get("patch", {}).get("size", 256)),
                "normalization": config.get("normalization", {}),
                "transmission": config.get("transmission", {}),
                "dataset_version": "HAGS-v2-164",
                "split_metadata": split_metadata,
                "seed": seed,
                "epoch": epoch,
                "train_missing_l1": train_loss,
                "validation_missing_l1": val_loss,
                "optimizer_state_dict": optimizer.state_dict(),
            }, output_path)
            print(f"  Saved best checkpoint: {output_path}")
    print(f"Best validation missing-region L1: {best_val:.6f}")
    print("Test split was not used for model selection.")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/hags_v2.yaml")
    parser.add_argument("--cpu", action="store_true", help="force CPU")
    args = parser.parse_args()
    config_path = args.config if args.config.is_absolute() else PROJECT_ROOT / args.config
    train(config_path, cpu=args.cpu)


if __name__ == "__main__":
    main()
