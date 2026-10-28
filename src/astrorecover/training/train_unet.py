"""Train the starter U-Net on clean images with synthetic degradations.

Example:
python -m astrorecover.training.train_unet \
  --train-dir data/processed/train/clean \
  --val-dir data/processed/validation/clean \
  --epochs 20 --patch-size 128
"""
from __future__ import annotations

import argparse
from pathlib import Path
import random
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from astrorecover.data.paired_dataset import SyntheticRestorationDataset, list_images
from astrorecover.models.unet import UNet


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_training(args: argparse.Namespace) -> Path:
    seed_everything(args.seed)
    train_paths = list_images(args.train_dir)
    val_paths = list_images(args.val_dir)
    if not train_paths:
        raise ValueError(f"No supported images found under training directory: {args.train_dir}")
    if not val_paths:
        raise ValueError(f"No supported images found under validation directory: {args.val_dir}")

    train_data = SyntheticRestorationDataset(train_paths, args.patch_size,
                                             args.samples_per_image, args.seed)
    val_data = SyntheticRestorationDataset(val_paths, args.patch_size,
                                           max(1, args.val_samples_per_image), args.seed + 100_000)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=torch.cuda.is_available())
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, pin_memory=torch.cuda.is_available())

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model = UNet(base_channels=args.base_channels).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    criterion = nn.L1Loss()
    best_val_loss = float("inf")
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Device: {device}")
    print(f"Training images: {len(train_paths)} | validation images: {len(val_paths)}")
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_items = 0
        for degraded, clean in train_loader:
            degraded, clean = degraded.to(device), clean.to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(degraded)
            loss = criterion(prediction, clean)
            loss.backward()
            optimizer.step()
            train_loss_sum += float(loss.detach()) * degraded.size(0)
            train_items += degraded.size(0)

        model.eval()
        val_loss_sum = 0.0
        val_items = 0
        with torch.no_grad():
            for degraded, clean in val_loader:
                degraded, clean = degraded.to(device), clean.to(device)
                prediction = model(degraded)
                loss = criterion(prediction, clean)
                val_loss_sum += float(loss) * degraded.size(0)
                val_items += degraded.size(0)

        train_loss = train_loss_sum / max(train_items, 1)
        val_loss = val_loss_sum / max(val_items, 1)
        print(f"Epoch {epoch:03d}/{args.epochs} | train L1={train_loss:.6f} | val L1={val_loss:.6f}")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                "model_state_dict": model.state_dict(),
                "model": "UNet",
                "base_channels": args.base_channels,
                "in_channels": 3,
                "out_channels": 3,
                "patch_size": args.patch_size,
                "seed": args.seed,
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": val_loss,
                "training_images": [str(p) for p in train_paths],
                "validation_images": [str(p) for p in val_paths],
            }, output_path)
            print(f"  Saved best checkpoint: {output_path}")

    print(f"Best validation L1: {best_val_loss:.6f}")
    return output_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the AstroRecover AI starter U-Net")
    parser.add_argument("--train-dir", required=True, help="directory of clean training images")
    parser.add_argument("--val-dir", required=True, help="directory of clean validation images")
    parser.add_argument("--output", default="checkpoints/unet_baseline.pt")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--patch-size", type=int, default=128)
    parser.add_argument("--samples-per-image", type=int, default=8)
    parser.add_argument("--val-samples-per-image", type=int, default=2)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--cpu", action="store_true", help="force CPU even if CUDA is available")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0:
        raise SystemExit("epochs and batch-size must be positive; learning-rate must be > 0")
    run_training(args)


if __name__ == "__main__":
    main()
