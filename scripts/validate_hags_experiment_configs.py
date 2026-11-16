#!/usr/bin/env python3
"""Validate primary and no-V HAGS configs end-to-end on CPU without training epochs."""
from __future__ import annotations

from pathlib import Path

import torch
import yaml

from astrorecover.data.hags_dataset import build_hags_dataloaders
from astrorecover.models.unet import UNet

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIGS = (
    "configs/hags_v2_validity_sidechannel.yaml",
    "configs/hags_v2_unet_no_v_ablation.yaml",
)


def main() -> None:
    for relative in CONFIGS:
        config_path = PROJECT_ROOT / relative
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        model_cfg = config.get("model", {})
        include_v = bool(model_cfg.get("include_validity_channel", True))
        expected_channels = 3 if include_v else 2
        if int(model_cfg.get("in_channels", -1)) != expected_channels:
            raise ValueError(
                f"{relative}: in_channels does not match include_validity_channel"
            )
        metadata_cfg = config.get("transmission", {}).get(
            "validity_metadata", {}
        )
        if not metadata_cfg.get("enabled", False):
            raise ValueError(
                f"{relative}: full-observation validity side-channel is not enabled"
            )

        loaders, datasets = build_hags_dataloaders(
            config,
            project_root=PROJECT_ROOT,
        )
        train_sample = datasets["train"][0]
        if train_sample["input"].shape[0] != expected_channels:
            raise AssertionError(
                f"{relative}: expected {expected_channels} channels, "
                f"got {tuple(train_sample['input'].shape)}"
            )
        if train_sample["target"].shape[0] != 1:
            raise AssertionError(f"{relative}: target must have one channel")
        if train_sample["valid_mask"].shape != train_sample["loss_mask"].shape:
            raise AssertionError(
                f"{relative}: validity/loss mask shape mismatch"
            )
        if train_sample["loss_mask"].sum().item() <= 0:
            raise AssertionError(
                f"{relative}: no valid missing pixels in train sample"
            )

        # Evaluation datasets must return identical tensors for a repeated index.
        val_a = datasets["val"][0]
        val_b = datasets["val"][0]
        for key in (
            "input", "target", "valid_mask", "received_mask",
            "missing_mask", "loss_mask",
        ):
            if not torch.equal(val_a[key], val_b[key]):
                raise AssertionError(
                    f"{relative}: validation sample is not deterministic ({key})"
                )

        model = UNet(
            in_channels=expected_channels,
            out_channels=int(model_cfg.get("out_channels", 1)),
            base_channels=int(model_cfg.get("base_channels", 8)),
        ).cpu()
        batch = next(iter(loaders["train"]))
        prediction = model(batch["input"])
        loss_mask = batch["loss_mask"]
        denominator = loss_mask.sum()
        if denominator.item() <= 0:
            raise AssertionError(
                f"{relative}: empty loss mask in loader batch"
            )
        loss = (
            torch.abs(prediction - batch["target"]) * loss_mask
        ).sum() / denominator
        if not torch.isfinite(loss).item():
            raise FloatingPointError(
                f"{relative}: non-finite CPU pilot loss"
            )

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=float(config["training"]["learning_rate"]),
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        for name, parameter in model.named_parameters():
            if (
                parameter.grad is not None
                and not torch.isfinite(parameter.grad).all().item()
            ):
                raise FloatingPointError(
                    f"{relative}: non-finite gradient: {name}"
                )
        optimizer.step()
        for name, parameter in model.named_parameters():
            if not torch.isfinite(parameter).all().item():
                raise FloatingPointError(
                    f"{relative}: non-finite parameter: {name}"
                )

        print(
            f"PASS {relative} | input_channels={expected_channels} "
            f"| train={tuple(train_sample['input'].shape)} "
            f"| target={tuple(train_sample['target'].shape)} "
            f"| CPU pilot loss={loss.item():.6f}"
        )

    print("PRIMARY + ABLATION CONFIG INTEGRATION: PASS")
    print("No full training epochs were run.")


if __name__ == "__main__":
    main()
