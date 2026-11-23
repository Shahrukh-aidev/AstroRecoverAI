"""Train compact Restormer on the AstroRecoverAI HAGS-v2 restoration task.

Example:
    python scripts/train_hags_restormer.py --config configs/hags_v2_restormer.yaml
    python scripts/train_hags_restormer.py --config configs/hags_v2_restormer.yaml --resume
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from astrorecover.data.hags_dataset import build_hags_dataloaders  # noqa: E402
from astrorecover.models.factory import build_restoration_model  # noqa: E402


def _sha256_file(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Cannot fingerprint missing file: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _load_config(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(config, dict):
        raise ValueError("Configuration root must be a YAML mapping")
    return config


def _resolved(root: Path, value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def _git_state(root: Path) -> dict[str, Any]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        return {"commit": commit, "working_tree_clean": not bool(status.strip())}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "working_tree_clean": False}


def _build_experiment_identity(config_path: Path, config: dict[str, Any]) -> dict[str, Any]:
    dataset_cfg = dict(config.get("dataset", {}))
    tx_cfg = dict(config.get("transmission", {}))
    validity_cfg = dict(tx_cfg.get("validity_metadata", {}))
    split_dir = _resolved(PROJECT_ROOT, dataset_cfg.get("split_dir", "data/splits"))

    data_files = {
        "manifest": _resolved(
            PROJECT_ROOT,
            dataset_cfg.get("manifest", "data/processed/HAGS/hags_usable_manifest.csv"),
        ),
        "train_split": split_dir / "train.txt",
        "val_split": split_dir / "val.txt",
        "test_split": split_dir / "test.txt",
    }
    if bool(validity_cfg.get("enabled", False)):
        manifest_value = validity_cfg.get("manifest")
        if not manifest_value:
            raise ValueError("Validity metadata is enabled but its manifest path is missing")
        data_files["validity_metadata_manifest"] = _resolved(PROJECT_ROOT, manifest_value)

    data_hashes = {name: _sha256_file(path) for name, path in data_files.items()}
    source_files = {
        "trainer": Path(__file__).resolve(),
        "model": PROJECT_ROOT / "src/astrorecover/models/restormer.py",
        "factory": PROJECT_ROOT / "src/astrorecover/models/factory.py",
        "dataset_loader": PROJECT_ROOT / "src/astrorecover/data/hags_dataset.py",
    }
    source_hashes = {name: _sha256_file(path) for name, path in source_files.items()}
    git = _git_state(PROJECT_ROOT)
    return {
        "config_sha256": _sha256_file(config_path),
        "git_commit": git["commit"],
        "data_sha256": data_hashes,
        "source_sha256": source_hashes,
        "model_name": str(config.get("model", {}).get("name", "Restormer")),
    }


def _masked_missing_l1(
    prediction: torch.Tensor,
    target: torch.Tensor,
    loss_mask: torch.Tensor,
) -> torch.Tensor:
    if prediction.shape != target.shape or prediction.shape != loss_mask.shape:
        raise ValueError(
            "prediction, target and loss_mask shapes must match; "
            f"got {tuple(prediction.shape)}, {tuple(target.shape)}, {tuple(loss_mask.shape)}"
        )
    weights = loss_mask.to(dtype=prediction.dtype)
    denominator = weights.sum()
    if denominator.detach().item() <= 0:
        raise ValueError("Batch contains no originally valid missing pixels")
    return (torch.abs(prediction - target) * weights).sum() / denominator


def _run_epoch(
    model: nn.Module,
    loader: Any,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    dataset: Any | None = None,
    epoch: int = 0,
) -> float:
    training = optimizer is not None
    model.train(training)
    if training and dataset is not None:
        dataset.set_epoch(epoch)

    total_abs_error = 0.0
    total_missing_pixels = 0.0
    total_batches = 0

    for batch in loader:
        inputs = batch["input"].to(device, non_blocking=True)
        targets = batch["target"].to(device, non_blocking=True)
        loss_mask = batch["loss_mask"].to(device, non_blocking=True)

        if training:
            optimizer.zero_grad(set_to_none=True)
            predictions = model(inputs)
        else:
            with torch.no_grad():
                predictions = model(inputs)

        loss = _masked_missing_l1(predictions, targets, loss_mask)
        if not torch.isfinite(loss).item():
            raise FloatingPointError("Non-finite loss encountered")

        if training:
            loss.backward()
            for name, parameter in model.named_parameters():
                if parameter.grad is not None and not torch.isfinite(parameter.grad).all().item():
                    raise FloatingPointError(f"Non-finite gradient in parameter {name}")
            optimizer.step()
            for name, parameter in model.named_parameters():
                if not torch.isfinite(parameter).all().item():
                    raise FloatingPointError(f"Non-finite parameter after update: {name}")

        weights = loss_mask.to(dtype=predictions.dtype)
        batch_error = (torch.abs(predictions.detach() - targets) * weights).sum()
        batch_pixels = weights.sum()
        if not torch.isfinite(batch_error).item():
            raise FloatingPointError("Non-finite epoch error encountered")
        total_abs_error += float(batch_error.item())
        total_missing_pixels += float(batch_pixels.item())
        total_batches += 1

    if total_batches == 0 or total_missing_pixels <= 0:
        raise RuntimeError("Epoch produced no scored missing-valid pixels")
    return total_abs_error / total_missing_pixels


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("wb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _load_checkpoint(path: Path) -> dict[str, Any]:
    try:
        result = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # Compatibility with older PyTorch releases.
        result = torch.load(path, map_location="cpu")
    if not isinstance(result, dict):
        raise ValueError(f"Invalid checkpoint payload: {path}")
    return result


def _write_history(path: Path, history: list[dict[str, float | int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    fields = ["epoch", "train_missing_l1", "validation_missing_l1", "epoch_seconds"]
    try:
        with temporary.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(history)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _cpu_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}


def train(config_path: Path, *, cpu: bool = False, resume: bool = False) -> Path:
    config_path = config_path.expanduser()
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    config_path = config_path.resolve()
    config = _load_config(config_path)

    project_cfg = dict(config.get("project", {}))
    model_cfg = dict(config.get("model", {}))
    training_cfg = dict(config.get("training", {}))
    seed = int(project_cfg.get("seed", 42))
    _seed_everything(seed)

    model_name = str(model_cfg.get("name", "Restormer"))
    if model_name.strip().lower() != "restormer":
        raise ValueError("train_hags_restormer.py only trains model.name: Restormer")

    include_validity = bool(model_cfg.get("include_validity_channel", True))
    expected_channels = 3 if include_validity else 2
    in_channels = int(model_cfg.get("in_channels", expected_channels))
    out_channels = int(model_cfg.get("out_channels", 1))
    if in_channels != expected_channels or out_channels != 1:
        contract = "[Y,R,V] -> X" if include_validity else "[Y,R] -> X"
        raise ValueError(
            f"HAGS Restormer requires in_channels={expected_channels}, out_channels=1 ({contract})"
        )

    loaders, datasets = build_hags_dataloaders(config, project_root=PROJECT_ROOT)
    model = build_restoration_model(
        model_name,
        in_channels=in_channels,
        out_channels=out_channels,
        model_config=model_cfg,
    )

    device = torch.device("cuda:0" if torch.cuda.is_available() and not cpu else "cpu")
    model.to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())

    learning_rate = float(training_cfg.get("learning_rate", 1e-4))
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("training.learning_rate must be finite and positive")
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    epochs = int(training_cfg.get("epochs", 20))
    if epochs < 1:
        raise ValueError("training.epochs must be at least 1")

    checkpoint_value = Path(
        training_cfg.get("checkpoint", "checkpoints/hags_v2_restormer_best.pt")
    ).expanduser()
    checkpoint_path = (
        checkpoint_value.resolve()
        if checkpoint_value.is_absolute()
        else (PROJECT_ROOT / checkpoint_value).resolve()
    )
    latest_path = checkpoint_path.with_name(f"{checkpoint_path.stem}_latest{checkpoint_path.suffix}")
    history_path = checkpoint_path.with_name(f"{checkpoint_path.stem}_history.csv")
    artifact_paths = (checkpoint_path, latest_path, history_path)

    train_generator = loaders["train"].generator
    if train_generator is None:
        raise RuntimeError("Training DataLoader must expose its dedicated random generator")

    experiment_identity = _build_experiment_identity(config_path, config)
    best_validation = float("inf")
    best_epoch = 0
    completed_epoch = 0
    start_epoch = 1
    history: list[dict[str, float | int]] = []
    best_state: dict[str, torch.Tensor] | None = None

    if resume:
        if not latest_path.is_file():
            raise FileNotFoundError(f"Cannot resume; latest checkpoint not found: {latest_path}")
        saved = _load_checkpoint(latest_path)
        if saved.get("checkpoint_schema_version") != 2:
            raise ValueError("Unsupported Restormer checkpoint schema; expected version 2")
        if saved.get("experiment_identity") != experiment_identity:
            raise ValueError(
                "Resume refused: config, Restormer/trainer source, dataset loader, "
                "manifest, split files, validity metadata, or Git commit changed."
            )
        current_cuda_names = (
            [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())]
            if torch.cuda.is_available() else []
        )
        if saved.get("device_type") != device.type:
            raise ValueError("Resume device type differs from the saved checkpoint")
        if saved.get("cuda_device_names", []) != current_cuda_names:
            raise ValueError("CUDA GPU inventory differs from saved checkpoint")

        model.load_state_dict(saved["model_state_dict"])
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        train_generator.set_state(saved["train_loader_generator_state"].cpu())
        torch.set_rng_state(saved["torch_rng_state"].cpu())
        saved_cuda_states = saved.get("cuda_rng_states", [])
        if device.type == "cuda" and saved_cuda_states:
            torch.cuda.set_rng_state_all([value.cpu() for value in saved_cuda_states])
        best_state = saved.get("best_model_state_dict")
        if best_state is not None:
            best_state = {name: value.cpu() for name, value in best_state.items()}
        best_validation = float(saved["best_validation_missing_l1"])
        best_epoch = int(saved["best_epoch"])
        completed_epoch = int(saved["completed_epoch"])
        start_epoch = completed_epoch + 1
        history = list(saved["history"])
        if best_state is None:
            raise ValueError("Latest Restormer checkpoint is missing its best-model state")
        if start_epoch > epochs:
            raise ValueError(
                f"Checkpoint already completed epoch {completed_epoch}, but config requests {epochs} epochs"
            )

        # Reconcile a possibly stale/missing best file if the previous process
        # stopped after saving the latest checkpoint but before saving best.
        best_file_is_current = False
        if checkpoint_path.is_file():
            try:
                existing_best = _load_checkpoint(checkpoint_path)
                best_file_is_current = (
                    int(existing_best.get("epoch", -1)) == best_epoch
                    and abs(
                        float(existing_best.get("best_validation_missing_l1", float("inf")))
                        - best_validation
                    ) <= 1e-12
                )
            except (OSError, ValueError, KeyError, TypeError):
                best_file_is_current = False
        if not best_file_is_current:
            recovered_best = {
                "checkpoint_schema_version": 2,
                "model_name": "Restormer",
                "model_state_dict": best_state,
                "model_config": model_cfg,
                "in_channels": in_channels,
                "out_channels": out_channels,
                "include_validity_channel": include_validity,
                "patch_size": int(config.get("patch", {}).get("size", 256)),
                "normalization": config.get("normalization", {}),
                "transmission": config.get("transmission", {}),
                "seed": seed,
                "epoch": int(best_epoch),
                "best_epoch": int(best_epoch),
                "validation_missing_l1": float(best_validation),
                "best_validation_missing_l1": float(best_validation),
                "experiment_identity": experiment_identity,
                "device_type": device.type,
                "cuda_device_names": current_cuda_names,
                "parameter_count": int(parameter_count),
                "recovered_from_latest_checkpoint": True,
            }
            _atomic_torch_save(recovered_best, checkpoint_path)
            print(f"Recovered best Restormer checkpoint: {checkpoint_path}")

        print(f"Resuming Restormer from completed epoch {completed_epoch}")
    else:
        existing = [str(path) for path in artifact_paths if path.exists()]
        if existing:
            raise FileExistsError(
                "Restormer experiment artifacts already exist. Use --resume or move them aside:\n"
                + "\n".join(existing)
            )

    git = _git_state(PROJECT_ROOT)
    print("=" * 68)
    print("ASTRORECOVERAI - HAGS RESTORMER TRAINING")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")
    print(f"Parameters: {parameter_count:,}")
    print(f"Model: Restormer | input={in_channels} | output={out_channels} | dim={model_cfg.get('dim', 16)}")
    print(f"Train observations: {len(datasets['train'].records)} | patches/epoch: {len(datasets['train'])}")
    print(f"Validation observations: {len(datasets['val'].records)} | patches: {len(datasets['val'])}")
    print(f"Reserved test observations: {len(datasets['test'].records)}")
    print(f"Git commit: {git['commit']} | working tree clean: {git['working_tree_clean']}")
    print(f"Checkpoint: {checkpoint_path}")
    print("Test split is not used for model selection.")
    print("=" * 68)

    cuda_device_names = (
        [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())]
        if torch.cuda.is_available() else []
    )

    for epoch in range(start_epoch, epochs + 1):
        epoch_started = time.perf_counter()
        train_loss = _run_epoch(
            model,
            loaders["train"],
            device,
            optimizer=optimizer,
            dataset=datasets["train"],
            epoch=epoch - 1,
        )
        validation_loss = _run_epoch(model, loaders["val"], device)
        elapsed = time.perf_counter() - epoch_started

        improved = validation_loss < best_validation
        if improved:
            best_validation = validation_loss
            best_epoch = epoch
            best_state = _cpu_state_dict(model)

        history.append({
            "epoch": int(epoch),
            "train_missing_l1": float(train_loss),
            "validation_missing_l1": float(validation_loss),
            "epoch_seconds": float(elapsed),
        })
        print(
            f"Epoch {epoch:03d}/{epochs} | train missing L1={train_loss:.6f} "
            f"| validation missing L1={validation_loss:.6f} | seconds={elapsed:.1f}"
        )

        latest_checkpoint = {
            "checkpoint_schema_version": 2,
            "model_name": "Restormer",
            "model_state_dict": model.state_dict(),
            "best_model_state_dict": best_state,
            "model_config": model_cfg,
            "in_channels": in_channels,
            "out_channels": out_channels,
            "include_validity_channel": include_validity,
            "patch_size": int(config.get("patch", {}).get("size", 256)),
            "seed": seed,
            "completed_epoch": int(epoch),
            "best_epoch": int(best_epoch),
            "train_missing_l1": float(train_loss),
            "validation_missing_l1": float(validation_loss),
            "best_validation_missing_l1": float(best_validation),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loader_generator_state": train_generator.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_states": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "history": list(history),
            "experiment_identity": experiment_identity,
            "device_type": device.type,
            "cuda_device_names": cuda_device_names,
            "parameter_count": int(parameter_count),
        }
        # Save the resumable state first. It already contains the authoritative
        # best weights, so an interruption before updating the best-file is recoverable.
        _atomic_torch_save(latest_checkpoint, latest_path)
        _write_history(history_path, history)
        print(f"  Saved resumable checkpoint: {latest_path}")

        if improved:
            best_checkpoint = {
                "checkpoint_schema_version": 2,
                "model_name": "Restormer",
                "model_state_dict": best_state,
                "model_config": model_cfg,
                "in_channels": in_channels,
                "out_channels": out_channels,
                "include_validity_channel": include_validity,
                "patch_size": int(config.get("patch", {}).get("size", 256)),
                "normalization": config.get("normalization", {}),
                "transmission": config.get("transmission", {}),
                "seed": seed,
                "epoch": int(epoch),
                "best_epoch": int(best_epoch),
                "validation_missing_l1": float(validation_loss),
                "best_validation_missing_l1": float(best_validation),
                "experiment_identity": experiment_identity,
                "device_type": device.type,
                "cuda_device_names": cuda_device_names,
                "parameter_count": int(parameter_count),
            }
            _atomic_torch_save(best_checkpoint, checkpoint_path)
            print(f"  Saved best checkpoint: {checkpoint_path}")

    if best_state is None or not checkpoint_path.is_file():
        raise RuntimeError("Training completed without a best Restormer checkpoint")

    print("=" * 68)
    print("RESTORMER TRAINING COMPLETED")
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation missing-region L1: {best_validation:.6f}")
    print(f"Best checkpoint: {checkpoint_path}")
    print(f"Latest resumable checkpoint: {latest_path}")
    print(f"History: {history_path}")
    print("Test split was not used for model selection.")
    print("=" * 68)
    return checkpoint_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs/hags_v2_restormer.yaml",
        help="Restormer experiment YAML configuration",
    )
    parser.add_argument("--cpu", action="store_true", help="Force CPU training")
    parser.add_argument("--resume", action="store_true", help="Resume from the latest checkpoint")
    args = parser.parse_args()
    train(args.config, cpu=args.cpu, resume=args.resume)


if __name__ == "__main__":
    main()
