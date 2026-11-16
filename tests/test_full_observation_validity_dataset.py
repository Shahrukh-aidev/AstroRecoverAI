from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from astrorecover.data.hags_dataset import HAGSRestorationDataset
from astrorecover.transmission.validity_metadata import serialize_validity_mask


def _fixture(tmp_path: Path):
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    rows = []
    for filename, target, seed in (
        ("field_a.fits", "ARP-MADORE0942-313A", 1),
        ("field_b.fits", "ARP-MADORE0942-313B", 2),
    ):
        rng = np.random.default_rng(seed)
        sci = rng.normal(0.01, 0.03, size=(64, 64)).astype(np.float32)
        wht = np.ones((64, 64), dtype=np.float32)
        wht[:4, :4] = 0.0
        primary = fits.PrimaryHDU()
        sci_hdu = fits.ImageHDU(data=sci, name="SCI")
        sci_hdu.header["BUNIT"] = "ELECTRONS/S"
        wht_hdu = fits.ImageHDU(data=wht, name="WHT")
        fits.HDUList([primary, sci_hdu, wht_hdu]).writeto(image_dir / filename)
        rows.append({
            "filename": filename,
            "target": target,
            "status": "VALID",
            "expected_bytes": str((image_dir / filename).stat().st_size),
        })

    source_manifest = tmp_path / "source_manifest.csv"
    with source_manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    split_dir = tmp_path / "splits"
    split_dir.mkdir()
    (split_dir / "train.txt").write_text("field_a.fits\nfield_b.fits\n")
    (split_dir / "val.txt").write_text("field_a.fits\n")
    (split_dir / "test.txt").write_text("field_b.fits\n")
    return image_dir, source_manifest, split_dir


def _make_metadata_manifest(image_dir: Path, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for fits_path in sorted(image_dir.glob("*.fits")):
        with fits.open(fits_path, memmap=True) as hdul:
            sci = hdul["SCI"].data
            wht = hdul["WHT"].data
            valid = np.isfinite(sci) & np.isfinite(wht) & (wht > 0)
            valid = np.ascontiguousarray(valid, dtype=np.bool_)
        packet = serialize_validity_mask(valid, image_id=fits_path.name)
        packet_path = output_dir / f"{fits_path.name}.arvm"
        packet_path.write_bytes(packet)
        rows.append({
            "filename": fits_path.name,
            "packet_path": packet_path.name,
            "height": valid.shape[0],
            "width": valid.shape[1],
            "validity_payload_bytes": (valid.size + 7) // 8,
            "packet_bytes": len(packet),
            "packet_sha256": hashlib.sha256(packet).hexdigest(),
            "source_size_bytes": fits_path.stat().st_size,
            "source_mtime_ns": fits_path.stat().st_mtime_ns,
            "action": "created",
        })
    manifest = output_dir / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return manifest


def _dataset(image_dir, source_manifest, split_dir, metadata_manifest, *, include_v=True):
    return HAGSRestorationDataset(
        image_dir,
        source_manifest,
        split_dir / "train.txt",
        patch_size=32,
        samples_per_image=1,
        chunk_size=8,
        loss_ratio=0.25,
        min_valid_fraction=0.80,
        min_missing_valid_fraction=0.05,
        validity_metadata_manifest=metadata_manifest,
        include_validity_channel=include_v,
    )


def test_dataset_uses_full_observation_validity_packet_crop(tmp_path: Path):
    import torch
    image_dir, source_manifest, split_dir = _fixture(tmp_path)
    metadata_manifest = _make_metadata_manifest(image_dir, tmp_path / "validity_metadata")
    sample = _dataset(image_dir, source_manifest, split_dir, metadata_manifest)[0]
    assert sample["valid_mask"].shape == (1, 32, 32)
    assert sample["input"].shape == (3, 32, 32)
    assert torch.equal(sample["input"][2:3], sample["valid_mask"])


def test_two_channel_ablation_uses_packet_but_hides_v_from_model(tmp_path: Path):
    image_dir, source_manifest, split_dir = _fixture(tmp_path)
    metadata_manifest = _make_metadata_manifest(image_dir, tmp_path / "validity_metadata")
    sample = _dataset(
        image_dir, source_manifest, split_dir, metadata_manifest, include_v=False
    )[0]
    assert sample["input"].shape == (2, 32, 32)
    assert sample["valid_mask"].shape == (1, 32, 32)
    assert sample["loss_mask"].sum().item() > 0


def test_dataset_rejects_corrupt_full_observation_packet(tmp_path: Path):
    image_dir, source_manifest, split_dir = _fixture(tmp_path)
    metadata_manifest = _make_metadata_manifest(image_dir, tmp_path / "validity_metadata")
    with metadata_manifest.open(newline="", encoding="utf-8") as stream:
        row = next(csv.DictReader(stream))
    packet_path = metadata_manifest.parent / row["packet_path"]
    packet = bytearray(packet_path.read_bytes())
    packet[-1] ^= 0x01
    packet_path.write_bytes(packet)

    dataset = _dataset(image_dir, source_manifest, split_dir, metadata_manifest)
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        dataset[0]


def test_dataset_rejects_missing_metadata_entry(tmp_path: Path):
    image_dir, source_manifest, split_dir = _fixture(tmp_path)
    metadata_manifest = _make_metadata_manifest(image_dir, tmp_path / "validity_metadata")
    lines = metadata_manifest.read_text(encoding="utf-8").splitlines()
    metadata_manifest.write_text("\n".join(lines[:2]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="entry missing"):
        _dataset(image_dir, source_manifest, split_dir, metadata_manifest)
