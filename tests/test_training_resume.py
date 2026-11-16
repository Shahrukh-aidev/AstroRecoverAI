from __future__ import annotations

import csv
import random

import numpy as np
import pytest
import torch

from astrorecover.training.train_hags_unet import (
    _atomic_torch_save,
    _capture_rng_state,
    _restore_rng_state,
    _training_artifact_paths,
)


def test_training_artifact_paths_for_primary_checkpoint(tmp_path):
    best = tmp_path / "hags_v2_unet_best.pt"
    latest, history = _training_artifact_paths(best)

    assert latest == tmp_path / "hags_v2_unet_last.pt"
    assert history == tmp_path / "hags_v2_training_history.csv"


def test_training_artifact_paths_for_custom_checkpoint(tmp_path):
    best = tmp_path / "cpu_benchmark.pt"
    latest, history = _training_artifact_paths(best)

    assert latest == tmp_path / "cpu_benchmark_last.pt"
    assert history == tmp_path / "cpu_benchmark_training_history.csv"


def test_rng_state_round_trip_restores_python_numpy_and_torch(tmp_path):
    original_state = _capture_rng_state()
    try:
        random.seed(1234)
        np.random.seed(1234)
        torch.manual_seed(1234)

        captured = _capture_rng_state()
        expected_python = random.random()
        expected_numpy = float(np.random.random())
        expected_torch = torch.rand(4)

        _restore_rng_state(captured)

        assert random.random() == expected_python
        assert float(np.random.random()) == expected_numpy
        assert torch.equal(torch.rand(4), expected_torch)
    finally:
        _restore_rng_state(original_state)


def test_atomic_checkpoint_can_be_loaded_safely(tmp_path):
    checkpoint_path = tmp_path / "checkpoint.pt"
    payload = {
        "epoch": 3,
        "weights": torch.arange(5),
        "metadata": {"label": "test"},
    }

    _atomic_torch_save(payload, checkpoint_path)
    loaded = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

    assert loaded["epoch"] == 3
    assert torch.equal(loaded["weights"], payload["weights"])
    assert loaded["metadata"]["label"] == "test"
    assert not list(tmp_path.glob("*.tmp"))


def test_dataloader_generator_state_restores_next_epoch_order():
    from torch.utils.data import DataLoader, TensorDataset

    dataset = TensorDataset(torch.arange(100))

    def epoch_order(generator):
        loader = DataLoader(
            dataset,
            batch_size=1,
            shuffle=True,
            num_workers=0,
            generator=generator,
        )
        return [int(batch[0].item()) for batch in loader]

    generator = torch.Generator().manual_seed(42)

    epoch_order(generator)
    saved_state = generator.get_state().clone()

    expected = epoch_order(generator)

    restored = torch.Generator()
    restored.set_state(saved_state)

    actual = epoch_order(restored)

    assert actual == expected


def test_training_resumes_after_interruption_and_matches_uninterrupted_run(
    tmp_path, monkeypatch
):
    import yaml

    import astrorecover.training.train_hags_unet as trainer
    from torch.utils.data import DataLoader, Dataset

    class TinyDataset(Dataset):
        def __init__(self, count, training=False):
            self.records = list(range(count))
            self.training = training
            self.epoch = 0

        def __len__(self):
            return len(self.records)

        def set_epoch(self, epoch):
            self.epoch = epoch

        def __getitem__(self, index):
            value = torch.full(
                (1, 4, 4),
                index * 0.1 + 0.2 + (
                    self.epoch * 0.01 if self.training else 0
                ),
            )

            return {
                "input": torch.cat(
                    [value, value * 2, torch.ones_like(value)],
                    dim=0,
                ),
                "target": value * 0.7 + 0.15,
                "loss_mask": torch.ones_like(value),
            }

    class TinyModel(torch.nn.Module):
        def __init__(self, in_channels, out_channels, base_channels):
            super().__init__()
            self.conv = torch.nn.Conv2d(in_channels, out_channels, 1)

        def forward(self, x):
            return self.conv(x)

    def fake_loaders(config, project_root):
        datasets = {
            "train": TinyDataset(4, training=True),
            "val": TinyDataset(2),
            "test": TinyDataset(1),
        }

        generator = torch.Generator().manual_seed(
            config["project"]["seed"]
        )

        loaders = {
            "train": DataLoader(
                datasets["train"],
                batch_size=1,
                shuffle=True,
                num_workers=0,
                generator=generator,
            ),
            "val": DataLoader(
                datasets["val"],
                batch_size=1,
                shuffle=False,
                num_workers=0,
            ),
            "test": DataLoader(
                datasets["test"],
                batch_size=1,
                shuffle=False,
                num_workers=0,
            ),
        }

        return loaders, datasets

    def fake_provenance(config_path, config, device):
        return {
            "git": {
                "commit": "synthetic-integration-test",
                "working_tree_clean": True,
            },
            "config_sha256": trainer._sha256_file(config_path),
            "dataset": {
                "dataset_version": "synthetic-test",
                "manifest_sha256": "synthetic-manifest",
                "splits": {
                    name: {"sha256": f"{name}-hash"}
                    for name in ("train", "val", "test")
                },
                "split_metadata": {"synthetic": True},
            },
        }

    monkeypatch.setattr(trainer, "UNet", TinyModel)
    monkeypatch.setattr(
        trainer, "build_hags_dataloaders", fake_loaders
    )
    monkeypatch.setattr(
        trainer, "_collect_reproducibility_metadata", fake_provenance
    )

    def write_config(path, checkpoint):
        config = {
            "project": {"seed": 42},
            "dataset": {},
            "patch": {"size": 4},
            "transmission": {"chunk_size": 2, "loss_ratio": 0.3},
            "model": {
                "in_channels": 3,
                "out_channels": 1,
                "base_channels": 2,
                "include_validity_channel": True,
            },
            "training": {
                "epochs": 2,
                "learning_rate": 0.001,
                "checkpoint": str(checkpoint),
            },
        }

        path.write_text(yaml.safe_dump(config))
        return path

    # First run: simulate interruption immediately before epoch 2.
    interrupted_best = tmp_path / "interrupted" / "hags_v2_unet_best.pt"
    interrupted_config = write_config(
        tmp_path / "interrupted.yaml", interrupted_best
    )

    original_run_epoch = trainer._run_epoch

    def interrupt_before_epoch_two(
        model, loader, device, optimizer=None, dataset=None, epoch=0
    ):
        if optimizer is not None and epoch == 1:
            raise RuntimeError("simulated interruption")

        return original_run_epoch(
            model, loader, device, optimizer, dataset, epoch
        )

    monkeypatch.setattr(
        trainer, "_run_epoch", interrupt_before_epoch_two
    )

    with pytest.raises(RuntimeError, match="simulated interruption"):
        trainer.train(interrupted_config)

    latest_path, history_path = trainer._training_artifact_paths(
        interrupted_best
    )

    assert interrupted_best.is_file()
    assert latest_path.is_file()

    # Second run: restore the latest completed epoch and finish training.
    monkeypatch.setattr(trainer, "_run_epoch", original_run_epoch)

    trainer.train(interrupted_config, resume=True)

    with history_path.open(newline="") as stream:
        resumed_history = list(csv.DictReader(stream))

    assert [int(row["epoch"]) for row in resumed_history] == [1, 2]

    # Reference run: train uninterrupted for both epochs.
    full_best = tmp_path / "uninterrupted" / "hags_v2_unet_best.pt"
    full_config = write_config(
        tmp_path / "uninterrupted.yaml", full_best
    )

    trainer.train(full_config)

    full_latest, _ = trainer._training_artifact_paths(full_best)

    resumed = torch.load(latest_path, map_location="cpu", weights_only=True)
    uninterrupted = torch.load(
        full_latest, map_location="cpu", weights_only=True
    )

    assert resumed["completed_epoch"] == 2
    assert uninterrupted["completed_epoch"] == 2
    assert resumed["best_epoch"] == uninterrupted["best_epoch"]

    for name, value in resumed["model_state_dict"].items():
        assert torch.equal(
            value, uninterrupted["model_state_dict"][name]
        ), f"Model parameter differs after resume: {name}"

    assert torch.equal(
        resumed["train_loader_generator_state"],
        uninterrupted["train_loader_generator_state"],
    )
