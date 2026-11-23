"""Strict loader for the existing HAGS-v2 restoration checkpoints."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import yaml
from torch import nn


def resolve_device(device_name: str = "auto") -> torch.device:
    """Resolve and validate an inference device."""
    if device_name == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    device = torch.device(device_name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False")
        index = 0 if device.index is None else device.index
        if index >= torch.cuda.device_count():
            raise RuntimeError(
                f"Requested {device}, but only {torch.cuda.device_count()} CUDA device(s) are visible"
            )
    return device


def load_hags_checkpoint(
    checkpoint_path: str | Path,
    config_path: str | Path,
    *,
    device: torch.device,
) -> tuple[nn.Module, dict[str, Any]]:
    """Build a model using checkpoint metadata, falling back to its YAML config.

    The U-Net checkpoint currently stores ``model_config=None``. Its matching
    YAML config therefore supplies ``base_channels=8``. NAFNet and Restormer
    carry their architecture settings in the checkpoint itself.
    """
    checkpoint_path = Path(checkpoint_path).resolve()
    config_path = Path(config_path).resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if not config_path.is_file():
        raise FileNotFoundError(f"Model config not found: {config_path}")

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise TypeError(f"Expected a YAML mapping in {config_path}")

    # These are project-owned checkpoints. Training metadata includes Python
    # and RNG objects, so weights_only=False is required for this format.
    try:
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )
    except TypeError:  # Older supported PyTorch versions
        checkpoint = torch.load(checkpoint_path, map_location="cpu")

    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(f"Invalid restoration checkpoint: {checkpoint_path}")

    model_name = str(checkpoint.get("model_name", "")).strip()
    if not model_name:
        raise ValueError(f"Checkpoint has no model_name: {checkpoint_path}")

    checkpoint_model_config = checkpoint.get("model_config")
    model_config = (
        checkpoint_model_config
        if isinstance(checkpoint_model_config, dict)
        else config.get("model", {})
    )
    if not isinstance(model_config, dict):
        raise TypeError(f"Model configuration must be a mapping: {config_path}")

    # Import here so the package can be imported by utility-only tests without
    # initializing model classes before the repository's src path is present.
    from astrorecover.models.factory import build_restoration_model

    in_channels = int(checkpoint.get("in_channels", model_config.get("in_channels", 3)))
    out_channels = int(checkpoint.get("out_channels", model_config.get("out_channels", 1)))
    if in_channels != 3 or out_channels != 1:
        raise ValueError(
            f"Stage A expects [Y,R,V] -> one SCI channel, but checkpoint declares "
            f"{in_channels} input and {out_channels} output channels"
        )

    model = build_restoration_model(
        model_name,
        in_channels=in_channels,
        out_channels=out_channels,
        model_config=model_config,
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device)
    model.eval()

    metadata = {
        "model_name": model_name,
        "checkpoint_path": str(checkpoint_path),
        "config_path": str(config_path),
        "best_epoch": checkpoint.get("best_epoch"),
        "completed_epoch": checkpoint.get("completed_epoch", checkpoint.get("epoch")),
        "model_config": model_config,
        "in_channels": in_channels,
        "out_channels": out_channels,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
    }
    return model, metadata
