
"""Train the U-Net baseline on real HAGS FITS patches.

This trainer uses the scientific HAGS Dataset rather than the RGB demo
Dataset. It records experiment provenance in every best-model checkpoint.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import random
import subprocess

from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from torch import nn

from astrorecover.data.hags_dataset import build_hags_dataloaders
from astrorecover.models.unet import UNet


PROJECT_ROOT = Path(__file__).resolve().parents[3]


# ============================================================
# 1. SCIENTIFIC LOSS
# ============================================================

def masked_missing_l1(
    prediction: torch.Tensor,
    target: torch.Tensor,
    loss_mask: torch.Tensor,
) -> torch.Tensor:
    """Calculate L1 only on originally valid pixels that were not received."""

    if (
        prediction.shape != target.shape
        or prediction.shape != loss_mask.shape
    ):
        raise ValueError(
            "prediction, target and loss_mask shapes must match; "
            f"got {prediction.shape}, {target.shape}, {loss_mask.shape}"
        )

    weights = loss_mask.to(dtype=prediction.dtype)
    denominator = weights.sum()

    if denominator.detach().item() <= 0:
        raise ValueError(
            "Batch has no valid missing pixels; "
            "cannot compute missing-region loss"
        )

    return (
        torch.abs(prediction - target) * weights
    ).sum() / denominator


# ============================================================
# 2. REPRODUCIBILITY AND SEEDING
# ============================================================

def _seed_everything(seed: int) -> None:
    """Initialize random seeds and deterministic cuDNN settings."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Prefer deterministic cuDNN operations.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _load_config(path: Path) -> dict[str, Any]:
    """Load and validate the YAML experiment configuration."""

    if not path.is_file():
        raise FileNotFoundError(
            f"Config file not found: {path}"
        )

    data = yaml.safe_load(
        path.read_text(encoding="utf-8")
    ) or {}

    if not isinstance(data, dict):
        raise ValueError(
            "Config root must be a YAML mapping"
        )

    return data


def _sha256_file(path: Path) -> str:
    """Calculate SHA256 without loading the entire file into RAM."""

    if not path.is_file():
        raise FileNotFoundError(
            f"Cannot hash missing file: {path}"
        )

    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for block in iter(
            lambda: stream.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def _git_information() -> dict[str, Any]:
    """Capture the Git commit and working-tree status."""

    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout

        return {
            "commit": commit,
            "working_tree_clean": not bool(status.strip()),
        }

    except (OSError, subprocess.CalledProcessError):
        return {
            "commit": None,
            "working_tree_clean": None,
        }


def _package_version(package: str) -> str:
    """Return installed package version."""

    try:
        return importlib.metadata.version(package)

    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def _resolve_project_path(value: str | Path) -> Path:
    """Resolve a configured path relative to the project root."""

    path = Path(value).expanduser()

    if path.is_absolute():
        return path.resolve()

    return (PROJECT_ROOT / path).resolve()


def _display_path(path: Path) -> str:
    """Return a repository-relative path when possible."""

    try:
        return str(path.relative_to(PROJECT_ROOT))

    except ValueError:
        return str(path)


# ============================================================
# 3. EXPERIMENT PROVENANCE
# ============================================================

def _collect_reproducibility_metadata(
    config_path: Path,
    config: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """Capture experiment configuration and data provenance.

    This records experiment identity and software/hardware information.
    It does not claim exact bitwise reproducibility or exact mid-epoch
    training resumption.
    """

    dataset_cfg = dict(
        config.get("dataset", {})
    )

    manifest_path = _resolve_project_path(
        dataset_cfg.get(
            "manifest",
            "data/processed/HAGS/hags_usable_manifest.csv",
        )
    )

    split_dir = _resolve_project_path(
        dataset_cfg.get(
            "split_dir",
            "data/splits",
        )
    )

    split_names = ("train", "val", "test")

    split_paths = {
        name: split_dir / f"{name}.txt"
        for name in split_names
    }

    split_metadata_path = (
        split_dir / "split_metadata.json"
    )

    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Dataset manifest not found: {manifest_path}"
        )

    for name, path in split_paths.items():
        if not path.is_file():
            raise FileNotFoundError(
                f"{name} split not found: {path}"
            )

    if not split_metadata_path.is_file():
        raise FileNotFoundError(
            f"Split metadata not found: {split_metadata_path}"
        )

    split_metadata = json.loads(
        split_metadata_path.read_text(
            encoding="utf-8"
        )
    )

    config_display_path = _display_path(
        config_path
    )

    # --------------------------------------------------------
    # Hardware information
    # --------------------------------------------------------

    gpu_information = None

    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(
            device
        )

        gpu_information = {
            "name": torch.cuda.get_device_name(device),
            "total_memory_bytes": int(
                properties.total_memory
            ),
            "compute_capability": (
                f"{properties.major}.{properties.minor}"
            ),
        }

    # --------------------------------------------------------
    # Dataset and split provenance
    # --------------------------------------------------------

    dataset_information = {
        "dataset_version": dataset_cfg.get(
            "version",
            "HAGS-v2-164",
        ),

        "manifest_path": _display_path(
            manifest_path
        ),

        "manifest_sha256": _sha256_file(
            manifest_path
        ),

        "splits": {
            name: {
                "path": _display_path(
                    split_paths[name]
                ),
                "sha256": _sha256_file(
                    split_paths[name]
                ),
            }
            for name in split_names
        },

        "split_metadata": split_metadata,
    }

    # Record the full-observation validity side-channel inventory in checkpoint
    # provenance. Packet costs are stored once per original observation.
    validity_cfg = dict(
        config.get("transmission", {}).get("validity_metadata", {})
    )
    if validity_cfg.get("enabled", False):
        metadata_manifest_value = validity_cfg.get("manifest")
        if not metadata_manifest_value:
            raise ValueError(
                "Validity metadata is enabled but its manifest path is missing"
            )
        metadata_manifest_path = _resolve_project_path(
            metadata_manifest_value
        )
        if not metadata_manifest_path.is_file():
            raise FileNotFoundError(
                f"Validity metadata manifest not found: {metadata_manifest_path}"
            )
        with metadata_manifest_path.open(
            "r", newline="", encoding="utf-8"
        ) as stream:
            metadata_rows = list(csv.DictReader(stream))
        if not metadata_rows:
            raise ValueError("Validity metadata manifest is empty")
        total_metadata_bytes = sum(
            int(row["packet_bytes"]) for row in metadata_rows
        )
        dataset_information["validity_metadata"] = {
            "manifest_path": _display_path(metadata_manifest_path),
            "manifest_sha256": _sha256_file(metadata_manifest_path),
            "observation_count": len(metadata_rows),
            "total_packet_bytes": total_metadata_bytes,
            "accounting_unit": "one_packet_per_original_observation",
        }

    # --------------------------------------------------------
    # Software and hardware provenance
    # --------------------------------------------------------

    software_information = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "pytorch": str(torch.__version__),
        "numpy": str(np.__version__),

        "astropy": _package_version("astropy"),
        "pyyaml": _package_version("PyYAML"),
        "scikit_image": _package_version("scikit-image"),

        "cuda_runtime": (
            torch.version.cuda
            if torch.version.cuda is not None
            else None
        ),

        "cuda_available": torch.cuda.is_available(),
        "device": str(device),
        "gpu": gpu_information,

        "cudnn_deterministic": (
            torch.backends.cudnn.deterministic
        ),

        "cudnn_benchmark": (
            torch.backends.cudnn.benchmark
        ),
    }

    return {
        "schema_version": 1,

        "experiment_config": config,

        "config_path": config_display_path,

        "config_sha256": _sha256_file(
            config_path
        ),

        "git": _git_information(),

        "dataset": dataset_information,

        "software": software_information,

        "reproducibility_notes": [
            (
                "Random seeds are recorded and initialized "
                "for Python, NumPy and PyTorch."
            ),
            (
                "cuDNN deterministic mode is enabled and "
                "benchmarking is disabled."
            ),
            (
                "Dataset split files and manifest are "
                "identified by SHA256."
            ),
            (
                "Raw FITS file contents are not individually "
                "hashed by this trainer."
            ),
            (
                "GPU kernels and hardware may prevent "
                "bitwise-identical results."
            ),
            (
                "Exact mid-epoch training resumption "
                "is not implemented."
            ),
        ],
    }


# ============================================================
# 4. TRAINING AND VALIDATION EPOCH
# ============================================================

def _run_epoch(
    model: nn.Module,
    loader: Any,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    dataset: Any | None = None,
    epoch: int = 0,
) -> float:
    """Run one training or validation epoch.

    Returns globally pixel-weighted missing-region L1.
    """

    training = optimizer is not None

    if training:
        model.train()

        if dataset is not None:
            dataset.set_epoch(epoch)

    else:
        model.eval()

    total_absolute_error = 0.0
    total_missing_pixels = 0.0
    total_batches = 0

    for batch in loader:

        x = batch["input"].to(
            device,
            non_blocking=True,
        )

        target = batch["target"].to(
            device,
            non_blocking=True,
        )

        loss_mask = batch["loss_mask"].to(
            device,
            non_blocking=True,
        )

        # ----------------------------------------------------
        # Forward pass
        # ----------------------------------------------------

        if training:
            optimizer.zero_grad(
                set_to_none=True
            )

            prediction = model(x)

        else:
            with torch.no_grad():
                prediction = model(x)

        # ----------------------------------------------------
        # Missing-region loss
        # ----------------------------------------------------

        loss = masked_missing_l1(
            prediction,
            target,
            loss_mask,
        )

        # Reject invalid loss before backward.
        if not torch.isfinite(loss).item():
            raise FloatingPointError(
                "Non-finite loss encountered"
            )

        # ----------------------------------------------------
        # Backpropagation and optimizer update
        # ----------------------------------------------------

        if training:

            loss.backward()

            # Verify gradients before updating the model.
            for name, parameter in model.named_parameters():

                if parameter.grad is not None:

                    if not torch.isfinite(
                        parameter.grad
                    ).all().item():

                        raise FloatingPointError(
                            "Non-finite gradient encountered "
                            f"for parameter: {name}"
                        )

            optimizer.step()

            # Verify model parameters after the update.
            for name, parameter in model.named_parameters():

                if not torch.isfinite(
                    parameter
                ).all().item():

                    raise FloatingPointError(
                        "Non-finite model parameter after "
                        f"optimizer update: {name}"
                    )

        # ----------------------------------------------------
        # Global pixel-weighted metric accumulation
        # ----------------------------------------------------

        weights = loss_mask.to(
            dtype=prediction.dtype
        )

        batch_error = (
            torch.abs(
                prediction.detach() - target
            ) * weights
        ).sum()

        batch_missing_pixels = weights.sum()

        if not torch.isfinite(batch_error).item():
            raise FloatingPointError(
                "Non-finite epoch error encountered"
            )

        total_absolute_error += batch_error.item()
        total_missing_pixels += batch_missing_pixels.item()
        total_batches += 1

    # --------------------------------------------------------
    # Epoch validation
    # --------------------------------------------------------

    if total_batches == 0:
        raise RuntimeError(
            "DataLoader produced no batches"
        )

    if total_missing_pixels <= 0:
        raise RuntimeError(
            "Epoch contains no valid missing pixels"
        )

    return (
        total_absolute_error / total_missing_pixels
    )


# ============================================================
# 5. MAIN TRAINING FUNCTION
# ============================================================

def train(
    config_path: Path,
    *,
    cpu: bool = False,
) -> Path:
    """Train the HAGS U-Net baseline and save its best checkpoint."""

    # --------------------------------------------------------
    # Resolve configuration
    # --------------------------------------------------------

    config_path = config_path.expanduser()

    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path

    config_path = config_path.resolve()

    config = _load_config(
        config_path
    )

    seed = int(
        config.get(
            "project", {}
        ).get(
            "seed", 42
        )
    )

    _seed_everything(seed)

    # --------------------------------------------------------
    # Build real HAGS FITS DataLoaders
    # --------------------------------------------------------

    loaders, datasets = build_hags_dataloaders(
        config,
        project_root=PROJECT_ROOT,
    )

    model_cfg = dict(
        config.get("model", {})
    )

    training_cfg = dict(
        config.get("training", {})
    )

    # --------------------------------------------------------
    # Validate the scientific model contract
    # --------------------------------------------------------

    # Preserve the primary [Y,R,V] contract and allow a controlled [Y,R] ablation.
    include_validity_channel = bool(
        model_cfg.get("include_validity_channel", True)
    )
    expected_in_channels = 3 if include_validity_channel else 2
    in_channels = int(model_cfg.get("in_channels", expected_in_channels))
    out_channels = int(model_cfg.get("out_channels", 1))

    if in_channels != expected_in_channels or out_channels != 1:
        expected_contract = "[Y,R,V] -> X" if include_validity_channel else "[Y,R] -> X"
        raise ValueError(
            f"HAGS restoration with include_validity_channel="
            f"{include_validity_channel} requires in_channels="
            f"{expected_in_channels}, out_channels=1 ({expected_contract})."
        )

    base_channels = int(
        model_cfg.get("base_channels", 16)
    )

    if base_channels < 1:
        raise ValueError(
            "model.base_channels must be >= 1"
        )

    model = UNet(
        in_channels=in_channels,
        out_channels=out_channels,
        base_channels=base_channels,
    )

    # --------------------------------------------------------
    # Select training device
    # --------------------------------------------------------

    device = torch.device(
        "cuda"
        if torch.cuda.is_available() and not cpu
        else "cpu"
    )

    model.to(device)

    # --------------------------------------------------------
    # Optimizer
    # --------------------------------------------------------

    learning_rate = float(
        training_cfg.get(
            "learning_rate", 1e-4
        )
    )

    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError(
            "training.learning_rate must be a finite positive number"
        )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )

    # --------------------------------------------------------
    # Epoch configuration
    # --------------------------------------------------------

    epochs = int(
        training_cfg.get(
            "epochs", 20
        )
    )

    if epochs < 1:
        raise ValueError(
            "training.epochs must be >= 1"
        )

    # --------------------------------------------------------
    # Checkpoint destination
    # --------------------------------------------------------

    output_value = Path(
        training_cfg.get(
            "checkpoint",
            "checkpoints/hags_v2_unet_best.pt",
        )
    ).expanduser()

    output_path = (
        output_value.resolve()
        if output_value.is_absolute()
        else (PROJECT_ROOT / output_value).resolve()
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Capture provenance before training
    # --------------------------------------------------------

    reproducibility = _collect_reproducibility_metadata(
        config_path,
        config,
        device,
    )

    split_metadata = (
        reproducibility["dataset"]["split_metadata"]
    )

    # --------------------------------------------------------
    # Print experiment information
    # --------------------------------------------------------

    print("=" * 65)
    print("ASTRORECOVERAI - HAGS U-NET TRAINING")
    print("=" * 65)

    print(f"Device: {device}")

    print(
        f"Git commit: "
        f"{reproducibility['git']['commit']}"
    )

    print(
        "Working tree clean:",
        reproducibility["git"]["working_tree_clean"],
    )

    print(
        f"Training images: "
        f"{len(datasets['train'].records)}"
        f" | patches/epoch: {len(datasets['train'])}"
    )

    print(
        f"Validation images: "
        f"{len(datasets['val'].records)}"
        f" | validation patches: {len(datasets['val'])}"
    )

    print(
        f"Test images reserved: "
        f"{len(datasets['test'].records)}"
    )

    print(
        f"Model: U-Net | input={in_channels} "
        f"| output={out_channels} "
        f"| base_channels={base_channels}"
    )

    print(
        "Configuration SHA256:",
        reproducibility["config_sha256"],
    )

    print(
        "Manifest SHA256:",
        reproducibility["dataset"]["manifest_sha256"],
    )

    print(
        "cuDNN deterministic:",
        torch.backends.cudnn.deterministic,
    )

    print(
        "cuDNN benchmark:",
        torch.backends.cudnn.benchmark,
    )

    print("=" * 65)

    # --------------------------------------------------------
    # Best-checkpoint tracking
    # --------------------------------------------------------

    best_val = float("inf")
    best_epoch = 0

    # --------------------------------------------------------
    # Training loop
    # --------------------------------------------------------

    for epoch in range(1, epochs + 1):

        train_loss = _run_epoch(
            model,
            loaders["train"],
            device,
            optimizer,
            dataset=datasets["train"],
            epoch=epoch - 1,
        )

        val_loss = _run_epoch(
            model,
            loaders["val"],
            device,
        )

        print(
            f"Epoch {epoch:03d}/{epochs}"
            f" | train missing L1={train_loss:.6f}"
            f" | validation missing L1={val_loss:.6f}"
        )

        # ----------------------------------------------------
        # Select the best checkpoint using validation only
        # ----------------------------------------------------

        if val_loss < best_val:

            best_val = val_loss
            best_epoch = epoch

            checkpoint = {
                # Model architecture and parameters.
                "model_state_dict": model.state_dict(),
                "model_name": "UNet",
                "in_channels": in_channels,
                "out_channels": out_channels,
                "include_validity_channel": include_validity_channel,
                "base_channels": base_channels,

                # Experiment definition.
                "patch_size": int(
                    config.get(
                        "patch", {}
                    ).get(
                        "size", 256
                    )
                ),

                "normalization": config.get(
                    "normalization", {}
                ),

                "transmission": config.get(
                    "transmission", {}
                ),

                # Dataset and split identity.
                "dataset_version": (
                    reproducibility["dataset"]["dataset_version"]
                ),

                "split_metadata": split_metadata,

                # Training results.
                "seed": seed,
                "epoch": epoch,
                "train_missing_l1": train_loss,
                "validation_missing_l1": val_loss,

                # Optimizer state for future continuation.
                "optimizer_state_dict": optimizer.state_dict(),

                # Complete experiment provenance.
                "reproducibility": reproducibility,
            }

            torch.save(
                checkpoint,
                output_path,
            )

            print(
                f"  Saved best checkpoint: {output_path}"
            )

    # --------------------------------------------------------
    # Training summary
    # --------------------------------------------------------

    if best_epoch == 0:
        raise RuntimeError(
            "Training completed without producing a valid checkpoint"
        )

    print("=" * 65)
    print("TRAINING COMPLETED")
    print(f"Best epoch: {best_epoch}")
    print(
        f"Best validation missing-region L1: {best_val:.6f}"
    )
    print(f"Checkpoint: {output_path}")
    print(
        "Test split was not used for model selection."
    )
    print("=" * 65)

    return output_path


# ============================================================
# 6. COMMAND-LINE INTERFACE
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs/hags_v2.yaml",
        help="Experiment YAML configuration",
    )

    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Force CPU training",
    )

    args = parser.parse_args()

    train(
        args.config,
        cpu=args.cpu,
    )


if __name__ == "__main__":
    main()
