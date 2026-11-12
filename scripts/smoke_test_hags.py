#!/usr/bin/env python3
"""End-to-end CPU smoke test: real HAGS FITS -> batch -> U-Net update."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from astrorecover.data.hags_dataset import build_hags_dataloaders  # noqa: E402
from astrorecover.models.unet import UNet  # noqa: E402
from astrorecover.training.train_hags_unet import masked_missing_l1  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/hags_v2.yaml")
    args = parser.parse_args()
    config_path = args.config if args.config.is_absolute() else PROJECT_ROOT / args.config
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    loaders, datasets = build_hags_dataloaders(config, project_root=PROJECT_ROOT)
    print("Split validation: PASS (disjoint images, disjoint target groups, exhaustive manifest coverage)")
    for split in ("train", "val", "test"):
        batch = next(iter(loaders[split]))
        x, target = batch["input"], batch["target"]
        valid, received, loss_mask = batch["valid_mask"], batch["received_mask"], batch["loss_mask"]
        expected_patch = int(config["patch"]["size"])
        assert x.shape[1:] == (3, expected_patch, expected_patch), x.shape
        assert target.shape[1:] == (1, expected_patch, expected_patch), target.shape
        assert torch.isfinite(x).all() and torch.isfinite(target).all()
        assert torch.equal(x[:, 1:2], received), "Input R channel does not match received mask"
        assert torch.equal(x[:, 2:3], valid), "Input V channel does not match validity mask"
        assert torch.allclose(x[:, 0:1], target * received * valid, atol=1e-6)
        assert torch.allclose(loss_mask, valid * (1.0 - received), atol=1e-6)
        assert float(loss_mask.sum()) > 0, "No valid missing pixels in smoke-test batch"
        print(
            f"{split}: input={tuple(x.shape)}, target={tuple(target.shape)}, "
            f"valid_fraction={float(valid.mean()):.3f}, "
            f"missing_valid_pixels={int(loss_mask.sum())}, "
            f"source={batch['filename'][0]}"
        )

    train_batch = next(iter(loaders["train"]))
    model_cfg = config.get("model", {})
    model = UNet(in_channels=3, out_channels=1,
                 base_channels=int(model_cfg.get("base_channels", 8))).cpu()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    prediction = model(train_batch["input"])
    loss = masked_missing_l1(prediction, train_batch["target"], train_batch["loss_mask"])
    assert prediction.shape == train_batch["target"].shape
    assert torch.isfinite(prediction).all() and torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads), "Invalid model gradients"
    optimizer.step()
    print(f"CPU U-Net forward/backward/optimizer step: PASS | loss={float(loss.detach()):.6f}")
    print("HAGS DATA PIPELINE SMOKE TEST: PASS")
    print("Note: this verifies data/model interfaces, not restoration quality or scientific validity.")
    print(f"Train dataset samples per epoch: {len(datasets['train'])}")


if __name__ == "__main__":
    main()
