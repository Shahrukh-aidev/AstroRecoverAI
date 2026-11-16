
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
import torch
from astropy.io import fits

from astrorecover.data.hags_dataset import (
    HAGSRestorationDataset,
    validate_hags_splits,
)


def _write_field(
    path: Path,
    target: str,
    seed: int,
) -> dict[str, str]:
    """Create a small synthetic FITS fixture for Dataset unit tests."""

    rng = np.random.default_rng(seed)

    sci = rng.normal(
        0.01,
        0.03,
        size=(64, 64),
    ).astype(np.float32)

    wht = np.ones(
        (64, 64),
        dtype=np.float32,
    )

    # Simulate originally invalid pixels.
    wht[:4, :4] = 0.0

    primary = fits.PrimaryHDU()

    sci_hdu = fits.ImageHDU(
        data=sci,
        name="SCI",
    )
    sci_hdu.header["BUNIT"] = "ELECTRONS/S"

    wht_hdu = fits.ImageHDU(
        data=wht,
        name="WHT",
    )

    fits.HDUList(
        [primary, sci_hdu, wht_hdu]
    ).writeto(path)

    return {
        "filename": path.name,
        "target": target,
        "status": "VALID",
        "expected_bytes": str(path.stat().st_size),
    }


def _fixture(tmp_path: Path):
    """Create a temporary FITS dataset, manifest and split files."""

    image_dir = tmp_path / "images"
    image_dir.mkdir()

    rows = [
        _write_field(
            image_dir / "field_a.fits",
            "ARP-MADORE0942-313A",
            1,
        ),
        _write_field(
            image_dir / "field_b.fits",
            "ARP-MADORE0942-313B",
            2,
        ),
        _write_field(
            image_dir / "field_c.fits",
            "ARP-TEST-001",
            3,
        ),
    ]

    manifest = tmp_path / "manifest.csv"

    with manifest.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as stream:

        writer = csv.DictWriter(
            stream,
            fieldnames=list(rows[0]),
        )

        writer.writeheader()
        writer.writerows(rows)

    split_dir = tmp_path / "splits"
    split_dir.mkdir()

    (split_dir / "train.txt").write_text(
        "field_a.fits\nfield_b.fits\n"
    )

    (split_dir / "val.txt").write_text(
        "field_c.fits\n"
    )

    (split_dir / "test.txt").write_text(
        "field_c.fits\n"
    )

    return image_dir, manifest, split_dir


# ============================================================
# TEST 1: DATASET CONTRACT AND MASK SEMANTICS
# ============================================================

def test_dataset_contract_and_mask_semantics(
    tmp_path: Path,
):
    image_dir, manifest, split_dir = _fixture(tmp_path)

    dataset = HAGSRestorationDataset(
        image_dir,
        manifest,
        split_dir / "train.txt",
        patch_size=32,
        samples_per_image=1,
        chunk_size=8,
        loss_ratio=0.25,
        asinh_scale=0.01584292672164738,
        min_valid_fraction=0.80,
    )

    item = dataset[0]

    # Verify input and target dimensions.
    assert item["input"].shape == (3, 32, 32)
    assert item["target"].shape == (1, 32, 32)

    # Verify mask dimensions.
    assert item["valid_mask"].shape == (1, 32, 32)
    assert item["received_mask"].shape == (1, 32, 32)
    assert item["missing_mask"].shape == (1, 32, 32)
    assert item["loss_mask"].shape == (1, 32, 32)

    # At least some pixels must be available for reconstruction.
    assert item["loss_mask"].sum() > 0

    # All generated tensors must be finite.
    assert torch.isfinite(item["input"]).all()
    assert torch.isfinite(item["target"]).all()

    # Y = X * R * V
    assert torch.allclose(
        item["input"][0:1],
        item["target"]
        * item["received_mask"]
        * item["valid_mask"],
    )

    # Loss mask = V * (1 - R)
    assert torch.allclose(
        item["loss_mask"],
        item["valid_mask"]
        * (1 - item["received_mask"]),
    )

    # Received and missing masks must be complementary.
    assert torch.allclose(
        item["received_mask"] + item["missing_mask"],
        torch.ones_like(item["received_mask"]),
    )


# ============================================================
# TEST 2: TARGET-GROUP LEAKAGE DETECTION
# ============================================================

def test_split_group_leakage_is_rejected(
    tmp_path: Path,
):
    _, manifest, split_dir = _fixture(tmp_path)

    # Deliberately separate two overlapping target variants.
    (split_dir / "train.txt").write_text(
        "field_a.fits\n"
    )

    (split_dir / "val.txt").write_text(
        "field_b.fits\n"
    )

    (split_dir / "test.txt").write_text(
        "field_c.fits\n"
    )

    with pytest.raises(
        ValueError,
        match="Target-group leakage",
    ):
        validate_hags_splits(
            manifest,
            {
                "train": split_dir / "train.txt",
                "val": split_dir / "val.txt",
                "test": split_dir / "test.txt",
            },
            require_exhaustive=True,
        )


# ============================================================
# TEST 3: STRICT MISSING-VALID PIXEL THRESHOLD
# ============================================================

def test_dataset_rejects_unattainable_missing_fraction(
    tmp_path: Path,
):
    image_dir, manifest, split_dir = _fixture(tmp_path)

    dataset = HAGSRestorationDataset(
        image_dir,
        manifest,
        split_dir / "train.txt",
        patch_size=32,
        samples_per_image=1,
        chunk_size=8,
        loss_ratio=0.25,
        asinh_scale=0.01584292672164738,
        min_valid_fraction=0.80,
        min_missing_valid_fraction=0.90,
        max_patch_attempts=3,
    )

    # Only 25% of chunks can be missing, so a 90% missing-valid
    # fraction is mathematically impossible.
    with pytest.raises(
        RuntimeError,
        match="best missing-valid fraction",
    ):
        dataset[0]


def test_two_channel_ablation_retains_validity_side_information(tmp_path: Path):
    image_dir, manifest, split_dir = _fixture(tmp_path)
    dataset = HAGSRestorationDataset(
        image_dir,
        manifest,
        split_dir / "train.txt",
        patch_size=32,
        samples_per_image=1,
        chunk_size=8,
        loss_ratio=0.25,
        asinh_scale=0.01584292672164738,
        min_valid_fraction=0.80,
        min_missing_valid_fraction=0.05,
        max_patch_attempts=24,
        include_validity_channel=False,
    )

    sample = dataset[0]
    assert sample["input"].shape == (2, 32, 32)
    assert sample["valid_mask"].shape == (1, 32, 32)
    assert sample["loss_mask"].shape == (1, 32, 32)
    assert sample["loss_mask"].sum().item() > 0
