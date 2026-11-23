"""Run one real-HAGS Restormer forward/backward step without saving checkpoints."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from astrorecover.data.hags_dataset import build_hags_dataloaders  # noqa: E402
from astrorecover.models.factory import build_restoration_model  # noqa: E402


def main() -> None:
    config_path = PROJECT_ROOT / "configs/hags_v2_restormer.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    model_cfg = dict(config["model"])

    loaders, _datasets = build_hags_dataloaders(config, project_root=PROJECT_ROOT)
    batch = next(iter(loaders["train"]))
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    model = build_restoration_model(
        model_cfg["name"],
        in_channels=int(model_cfg["in_channels"]),
        out_channels=int(model_cfg["out_channels"]),
        model_config=model_cfg,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config["training"]["learning_rate"]))

    inputs = batch["input"].to(device)
    targets = batch["target"].to(device)
    loss_mask = batch["loss_mask"].to(device)

    optimizer.zero_grad(set_to_none=True)
    predictions = model(inputs)
    if predictions.shape != targets.shape:
        raise RuntimeError(
            f"Output shape {tuple(predictions.shape)} does not match target {tuple(targets.shape)}"
        )
    weights = loss_mask.to(predictions.dtype)
    denominator = weights.sum()
    if denominator.item() <= 0:
        raise RuntimeError("Smoke-test batch has no valid missing pixels")
    loss = (torch.abs(predictions - targets) * weights).sum() / denominator
    if not torch.isfinite(loss).item():
        raise FloatingPointError("Restormer smoke-test loss is not finite")
    loss.backward()

    grad_count = 0
    for name, parameter in model.named_parameters():
        if parameter.grad is not None:
            grad_count += 1
            if not torch.isfinite(parameter.grad).all().item():
                raise FloatingPointError(f"Non-finite gradient in {name}")
    optimizer.step()

    print("========== HAGS RESTORMER SMOKE TEST ==========")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")
    print(f"Input shape: {tuple(inputs.shape)}")
    print(f"Output shape: {tuple(predictions.shape)}")
    print(f"Target shape: {tuple(targets.shape)}")
    print(f"Missing-valid pixels: {int(denominator.item())}")
    print(f"Masked L1 before update: {loss.item():.6f}")
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print(f"Parameters with finite gradients: {grad_count}")
    if device.type == "cuda":
        print(f"Peak CUDA allocated: {torch.cuda.max_memory_allocated(device) / (1024**3):.3f} GiB")
    print("RESTORMER SMOKE TEST: PASS")
    print("No checkpoint was written; full training has not started.")


if __name__ == "__main__":
    main()
