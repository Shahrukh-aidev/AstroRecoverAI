
"""Leakage-aware, lazy FITS patch dataset for AstroRecoverAI's HAGS experiments.

Receiver input contract: [Y, R, V]
    Y: normalized pixels actually received (zero elsewhere)
    R: 1 for received application-level chunks, 0 for missing chunks
    V: 1 for originally valid SCI/WHT pixels, 0 otherwise

Target:
    X: normalized reference SCI image (one channel)

Original FITS files are read-only. Only individual patches are copied into RAM.
"""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from astropy.io import fits
from torch.utils.data import DataLoader, Dataset

from astrorecover.degradation.chunk_mask import (
    build_pixel_mask,
    build_received_pixel_mask,
    generate_missing_chunk_ids,
)
from astrorecover.transmission.chunks import split_into_chunks
from astrorecover.transmission.validity_metadata import (
    parse_validity_mask_packet,
)



def _read_validity_metadata_manifest(
    manifest_path: Path,
) -> dict[str, dict[str, Any]]:
    """Read full-observation validity packet inventory."""
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Validity metadata manifest not found: {manifest_path}"
        )

    required = {
        "filename", "packet_path", "height", "width", "packet_bytes",
        "packet_sha256", "source_size_bytes",
    }
    entries: dict[str, dict[str, Any]] = {}

    with manifest_path.open("r", newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                "Validity metadata manifest is missing columns: "
                f"{sorted(missing)}"
            )

        for row in reader:
            filename = (row.get("filename") or "").strip()
            if not filename:
                raise ValueError(
                    "Validity metadata manifest contains an empty filename"
                )
            if filename in entries:
                raise ValueError(
                    f"Duplicate validity metadata entry: {filename}"
                )

            raw_packet_path_value = (row.get("packet_path") or "").strip()
            if not raw_packet_path_value:
                raise ValueError(
                    f"Empty packet_path for validity metadata: {filename}"
                )
            raw_packet_path = Path(raw_packet_path_value).expanduser()
            packet_path = (
                raw_packet_path.resolve()
                if raw_packet_path.is_absolute()
                else (manifest_path.parent / raw_packet_path).resolve()
            )

            try:
                height = int(row["height"])
                width = int(row["width"])
                packet_bytes = int(row["packet_bytes"])
                source_size_bytes = int(row["source_size_bytes"])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid numeric metadata fields for {filename}"
                ) from exc

            packet_sha256 = (row.get("packet_sha256") or "").strip().lower()
            if (
                height < 1 or width < 1 or packet_bytes < 1
                or source_size_bytes < 1
                or len(packet_sha256) != 64
            ):
                raise ValueError(
                    f"Invalid dimensions, sizes or SHA256 for {filename}"
                )

            entries[filename] = {
                "packet_path": packet_path,
                "height": height,
                "width": width,
                "packet_bytes": packet_bytes,
                "packet_sha256": packet_sha256,
                "source_size_bytes": source_size_bytes,
            }

    if not entries:
        raise ValueError(
            f"Validity metadata manifest is empty: {manifest_path}"
        )
    return entries


@lru_cache(maxsize=8)
def _load_validity_packet_cached(
    packet_path: str,
    expected_sha256: str,
    expected_packet_bytes: int,
    expected_image_id: str,
):
    """Load and verify a compact packet; cache at most eight observations."""
    path = Path(packet_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Validity metadata packet not found: {path}"
        )

    packet = path.read_bytes()
    if len(packet) != expected_packet_bytes:
        raise ValueError(
            f"Validity packet size mismatch for {expected_image_id}: "
            f"expected {expected_packet_bytes}, got {len(packet)}"
        )

    actual_sha256 = hashlib.sha256(packet).hexdigest()
    if actual_sha256 != expected_sha256:
        raise ValueError(
            f"Validity packet SHA256 mismatch for {expected_image_id}"
        )

    return parse_validity_mask_packet(
        packet,
        expected_image_id=expected_image_id,
    )


@dataclass(frozen=True)
class HAGSRecord:
    """Metadata identifying one validated HAGS observation."""

    filename: str
    target: str
    path: Path
    expected_bytes: int | None


def _read_manifest(manifest_path: Path) -> dict[str, dict[str, str]]:
    """Read the validated HAGS manifest."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"HAGS manifest not found: {manifest_path}")

    with manifest_path.open("r", newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)

        required = {"filename", "target", "status", "expected_bytes"}
        missing = required - set(reader.fieldnames or [])

        if missing:
            raise ValueError(
                f"Manifest is missing required columns: {sorted(missing)}"
            )

        rows: dict[str, dict[str, str]] = {}

        for row in reader:
            filename = (row.get("filename") or "").strip()

            if not filename:
                raise ValueError("Manifest contains a row with an empty filename")

            if filename in rows:
                raise ValueError(f"Duplicate filename in manifest: {filename}")

            rows[filename] = row

    return rows


def _read_split_file(path: Path) -> list[str]:
    """Read a split file and reject duplicate or empty entries."""
    if not path.is_file():
        raise FileNotFoundError(f"Split file not found: {path}")

    names = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    if not names:
        raise ValueError(f"Split file is empty: {path}")

    if len(names) != len(set(names)):
        raise ValueError(f"Duplicate filenames in split file: {path}")

    return names


def _target_group(target: str, all_targets: set[str]) -> str:
    """Merge terminal A/B variants only when both exact siblings exist."""
    if target.endswith(("A", "B")):
        parent = target[:-1]

        if f"{parent}A" in all_targets and f"{parent}B" in all_targets:
            return parent

    return target


def validate_hags_splits(
    manifest_path: str | Path,
    split_paths: Mapping[str, str | Path],
    *,
    require_exhaustive: bool = True,
) -> dict[str, list[str]]:
    """Validate image membership, exhaustive coverage and target-group isolation."""

    manifest = _read_manifest(Path(manifest_path))

    valid_rows = {
        name: row
        for name, row in manifest.items()
        if (row.get("status") or "").strip().upper() == "VALID"
    }

    valid_names = set(valid_rows)

    split_names = {
        name: _read_split_file(Path(path))
        for name, path in split_paths.items()
    }

    # Check that no image appears in more than one split.
    owner: dict[str, str] = {}

    for split_name, names in split_names.items():
        for filename in names:
            if filename not in valid_names:
                raise ValueError(
                    f"{filename} in {split_name} is not VALID in the manifest"
                )

            if filename in owner:
                raise ValueError(
                    f"Image leakage: {filename} appears in both "
                    f"{owner[filename]} and {split_name}"
                )

            owner[filename] = split_name

    # Ensure every VALID image is assigned exactly once.
    if require_exhaustive:
        absent = valid_names - set(owner)
        extra = set(owner) - valid_names

        if absent or extra:
            raise ValueError(
                "Splits do not cover the valid manifest exactly; "
                f"missing={len(absent)}, extra={len(extra)}"
            )

    # Check target-level grouping to prevent related observations
    # from crossing train, validation and test.
    all_targets = {
        (row.get("target") or "").strip()
        for row in valid_rows.values()
        if (row.get("target") or "").strip()
    }

    group_owner: dict[str, str] = {}

    for split_name, names in split_names.items():
        for filename in names:
            target = (valid_rows[filename].get("target") or "").strip()

            if not target:
                raise ValueError(
                    f"No target identifier in manifest for {filename}"
                )

            group = _target_group(target, all_targets)
            previous = group_owner.get(group)

            if previous is not None and previous != split_name:
                raise ValueError(
                    f"Target-group leakage: group {group} appears in "
                    f"{previous} and {split_name}"
                )

            group_owner[group] = split_name

    return split_names


class HAGSRestorationDataset(Dataset[dict[str, Any]]):
    """Random, reproducible FITS patches for missing-chunk restoration."""

    def __init__(
        self,
        image_dir: str | Path,
        manifest_path: str | Path,
        split_file: str | Path,
        *,
        patch_size: int = 256,
        samples_per_image: int = 16,
        chunk_size: int = 32,
        loss_ratio: float = 0.30,
        asinh_scale: float = 0.01584292672164738,
        seed: int = 42,
        min_valid_fraction: float = 0.80,
        min_missing_valid_fraction: float = 0.05,
        max_patch_attempts: int = 24,
        expected_bunit: str = "ELECTRONS/S",
        training: bool = True,
        verify_file_sizes: bool = True,
        include_validity_channel: bool = True,
        validity_metadata_manifest: str | Path | None = None,
    ) -> None:

        # Configuration validation.
        if patch_size < 32 or patch_size % 4:
            raise ValueError(
                "patch_size must be >= 32 and divisible by 4 for this U-Net"
            )

        if chunk_size < 1 or patch_size % chunk_size:
            raise ValueError(
                "patch_size must be divisible by chunk_size"
            )

        if samples_per_image < 1:
            raise ValueError("samples_per_image must be >= 1")

        if not 0.0 <= loss_ratio < 1.0:
            raise ValueError("loss_ratio must be in [0, 1)")

        if asinh_scale <= 0 or not np.isfinite(asinh_scale):
            raise ValueError("asinh_scale must be finite and positive")

        if not 0.0 <= min_valid_fraction <= 1.0:
            raise ValueError("min_valid_fraction must be in [0, 1]")

        if not 0.0 < min_missing_valid_fraction <= 1.0:
            raise ValueError(
                "min_missing_valid_fraction must be in (0, 1]"
            )

        if max_patch_attempts < 1:
            raise ValueError("max_patch_attempts must be >= 1")

        self.image_dir = Path(image_dir)
        self.manifest_path = Path(manifest_path)
        self.split_file = Path(split_file)

        self.patch_size = int(patch_size)
        self.samples_per_image = int(samples_per_image)
        self.chunk_size = int(chunk_size)

        self.loss_ratio = float(loss_ratio)
        self.asinh_scale = float(asinh_scale)
        self.seed = int(seed)

        self.min_valid_fraction = float(min_valid_fraction)
        self.min_missing_valid_fraction = float(
            min_missing_valid_fraction
        )

        self.max_patch_attempts = int(max_patch_attempts)
        self.expected_bunit = expected_bunit.strip().upper()
        self.training = bool(training)
        self.include_validity_channel = bool(include_validity_channel)
        self.validity_metadata_manifest = (
            Path(validity_metadata_manifest).expanduser().resolve()
            if validity_metadata_manifest is not None
            else None
        )
        self.validity_metadata_entries: dict[str, dict[str, Any]] | None = None
        self.epoch = 0

        # Read and validate image records.
        manifest = _read_manifest(self.manifest_path)
        filenames = _read_split_file(self.split_file)

        self.records: list[HAGSRecord] = []

        for filename in filenames:
            row = manifest.get(filename)

            if row is None or (
                row.get("status") or ""
            ).strip().upper() != "VALID":
                raise ValueError(
                    f"Split image is absent or not VALID in manifest: {filename}"
                )

            path = self.image_dir / filename

            if not path.is_file():
                raise FileNotFoundError(
                    f"HAGS FITS image not found: {path}"
                )

            expected_text = (row.get("expected_bytes") or "").strip()
            expected = int(expected_text) if expected_text else None

            if (
                verify_file_sizes
                and expected is not None
                and path.stat().st_size != expected
            ):
                raise ValueError(
                    f"FITS size mismatch for {filename}: "
                    f"expected {expected}, found {path.stat().st_size}"
                )

            target = (row.get("target") or "").strip()

            if not target:
                raise ValueError(
                    f"Empty target identifier for {filename}"
                )

            self.records.append(
                HAGSRecord(filename, target, path, expected)
            )

        if not self.records:
            raise ValueError(
                f"No records found in split file: {self.split_file}"
            )

        # Full-observation metadata is optional for legacy/demo configurations,
        # but mandatory whenever a side-channel manifest is supplied.
        if self.validity_metadata_manifest is not None:
            entries = _read_validity_metadata_manifest(
                self.validity_metadata_manifest
            )
            for record in self.records:
                entry = entries.get(record.filename)
                if entry is None:
                    raise ValueError(
                        "Validity metadata entry missing for observation: "
                        f"{record.filename}"
                    )
                if not entry["packet_path"].is_file():
                    raise FileNotFoundError(
                        f"Validity packet not found for {record.filename}: "
                        f"{entry['packet_path']}"
                    )
                actual_source_size = record.path.stat().st_size
                if entry["source_size_bytes"] != actual_source_size:
                    raise ValueError(
                        f"Validity metadata source-size mismatch for {record.filename}: "
                        f"inventory={entry['source_size_bytes']}, "
                        f"FITS={actual_source_size}"
                    )
            self.validity_metadata_entries = entries

        # Prepare deterministic chunk geometry.
        self.chunks = split_into_chunks(
            self.patch_size,
            self.patch_size,
            self.chunk_size,
        )

        self.expected_missing_chunks = int(
            round(len(self.chunks) * self.loss_ratio)
        )

        if self.expected_missing_chunks < 1:
            raise ValueError(
                "loss_ratio and chunk geometry produce zero missing chunks; "
                "increase loss_ratio"
            )

    def __len__(self) -> int:
        return len(self.records) * self.samples_per_image

    def set_epoch(self, epoch: int) -> None:
        """Change training patch/mask sampling deterministically."""
        if epoch < 0:
            raise ValueError("epoch must be non-negative")

        self.epoch = int(epoch)

    def _read_random_patch(
        self,
        record: HAGSRecord,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray, int, int, int, int]:
        """Open a FITS once and copy one SCI/WHT patch into RAM."""

        with fits.open(
            record.path,
            memmap=True,
            lazy_load_hdus=True,
        ) as hdul:

            if "SCI" not in hdul or "WHT" not in hdul:
                raise ValueError(
                    f"SCI/WHT extension missing from {record.filename}"
                )

            sci_hdu = hdul["SCI"]
            wht_hdu = hdul["WHT"]

            if sci_hdu.data is None or wht_hdu.data is None:
                raise ValueError(
                    f"SCI/WHT data missing from {record.filename}"
                )

            if (
                sci_hdu.data.ndim != 2
                or sci_hdu.data.shape != wht_hdu.data.shape
            ):
                raise ValueError(
                    f"SCI/WHT shape mismatch or non-2D data in {record.filename}"
                )

            height, width = map(int, sci_hdu.data.shape)

            if height < self.patch_size or width < self.patch_size:
                raise ValueError(
                    f"Image is smaller than patch_size: {record.filename}"
                )

            bunit = str(
                sci_hdu.header.get("BUNIT", "")
            ).strip().upper()

            if self.expected_bunit and bunit != self.expected_bunit:
                raise ValueError(
                    f"Unexpected SCI BUNIT in {record.filename}: "
                    f"{bunit!r}; expected {self.expected_bunit!r}"
                )

            y0 = int(
                rng.integers(0, height - self.patch_size + 1)
            )

            x0 = int(
                rng.integers(0, width - self.patch_size + 1)
            )

            y1 = y0 + self.patch_size
            x1 = x0 + self.patch_size

            # Only the selected patch is copied from the memory-mapped FITS.
            sci = np.array(
                sci_hdu.data[y0:y1, x0:x1],
                dtype=np.float32,
                copy=True,
            )

            wht = np.array(
                wht_hdu.data[y0:y1, x0:x1],
                dtype=np.float32,
                copy=True,
            )

        return sci, wht, y0, x0, height, width

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Extract one reproducible patch and simulate transmission loss."""

        if index < 0 or index >= len(self):
            raise IndexError(index)

        record_index, sample_index = divmod(
            index,
            self.samples_per_image,
        )

        record = self.records[record_index]

        effective_epoch = self.epoch if self.training else 0

        rng = np.random.default_rng(
            np.random.SeedSequence(
                [self.seed, effective_epoch, index]
            )
        )

        best: (
            tuple[np.ndarray, np.ndarray, np.ndarray, int, int] | None
        ) = None

        best_missing_fraction = -1.0

        # Try multiple crops to find one meeting both quality thresholds.
        for _ in range(self.max_patch_attempts):

            sci, wht, y0, x0, image_height, image_width = self._read_random_patch(
                record,
                rng,
            )

            # Independently derive validity from the SCI/WHT crop as a
            # consistency check against the transmitted full-observation mask.
            fits_valid = (
                np.isfinite(sci)
                & np.isfinite(wht)
                & (wht > 0)
            )

            if self.validity_metadata_entries is not None:
                entry = self.validity_metadata_entries[record.filename]
                packet = _load_validity_packet_cached(
                    str(entry["packet_path"]),
                    entry["packet_sha256"],
                    entry["packet_bytes"],
                    record.filename,
                )
                if packet.shape != (image_height, image_width):
                    raise ValueError(
                        f"Validity packet dimensions for {record.filename} are "
                        f"{packet.shape}, but FITS dimensions are "
                        f"{(image_height, image_width)}"
                    )
                valid = packet.crop(
                    y0,
                    x0,
                    self.patch_size,
                    self.patch_size,
                )
                if not np.array_equal(valid, fits_valid):
                    raise ValueError(
                        f"Decoded full-observation validity metadata disagrees "
                        f"with SCI/WHT for {record.filename} at crop {(y0, x0)}"
                    )
            else:
                # Backward-compatible path for configs without side-channel metadata.
                valid = fits_valid

            valid_fraction = float(valid.mean())

            if valid_fraction < self.min_valid_fraction:
                continue

            # Simulate missing application-level transmission chunks.
            mask_seed = int(
                rng.integers(
                    0,
                    np.iinfo(np.uint32).max,
                    dtype=np.uint32,
                )
            )

            missing_ids = generate_missing_chunk_ids(
                self.patch_size,
                self.patch_size,
                self.chunk_size,
                self.loss_ratio,
                mask_seed,
            )

            missing = build_pixel_mask(
                (self.patch_size, self.patch_size),
                self.chunks,
                missing_ids,
            )

            missing_valid = valid & missing

            # Fraction uses the whole patch as denominator.
            missing_valid_fraction = float(
                missing_valid.mean()
            )

            candidate = (
                sci,
                valid,
                missing,
                y0,
                x0,
            )

            if missing_valid_fraction > best_missing_fraction:
                best = candidate
                best_missing_fraction = missing_valid_fraction

            # Accept immediately if both thresholds are satisfied.
            if (
                missing_valid_fraction
                >= self.min_missing_valid_fraction
            ):
                best = candidate
                break

        # Strict sampling validation: never silently accept a failed patch.
        if best is None:
            raise RuntimeError(
                f"Could not sample a patch meeting the valid-pixel "
                f"threshold for {record.filename} after "
                f"{self.max_patch_attempts} attempts."
            )

        if best_missing_fraction <= 0:
            raise RuntimeError(
                f"No originally valid missing pixels found in "
                f"sampled patches from {record.filename}."
            )

        if best_missing_fraction < self.min_missing_valid_fraction:
            raise RuntimeError(
                f"Patch sampling failed for {record.filename}: "
                f"best missing-valid fraction={best_missing_fraction:.4f}, "
                f"required={self.min_missing_valid_fraction:.4f}. "
                f"Consider increasing max_patch_attempts or reviewing "
                f"the thresholds."
            )

        # Exactly one accepted patch is used.
        sci, valid, missing, y0, x0 = best

        # Transform only originally valid SCI pixels.
        # Invalid pixels are zero-filled and excluded from the loss.
        target = np.zeros(
            (self.patch_size, self.patch_size),
            dtype=np.float32,
        )

        target[valid] = np.arcsinh(
            sci[valid].astype(np.float64) / self.asinh_scale
        ).astype(np.float32)

        # R=1 means the application-level chunk was received.
        # R is built from IDs recorded as received by the simulated receiver.
        received_chunk_ids = {chunk.index for chunk in self.chunks} - missing_ids
        received = build_received_pixel_mask(
            (self.patch_size, self.patch_size),
            self.chunks,
            received_chunk_ids,
        ).astype(np.float32)

        # V=1 means the original SCI/WHT pixel was valid.
        valid_float = valid.astype(np.float32)

        # Incomplete receiver image.
        observed = target * received * valid_float

        # Train only on originally valid, missing pixels.
        loss_mask = valid_float * missing.astype(np.float32)

        # Primary input: [Y, R, V]. The controlled ablation uses [Y, R].
        # V remains available in valid_mask for loss/evaluation/receiver assembly.
        model_channels = (
            (observed, received, valid_float)
            if self.include_validity_channel
            else (observed, received)
        )
        model_input = np.stack(
            model_channels,
            axis=0,
        ).astype(np.float32)

        # One-channel reference target.
        target_chw = target[None, :, :].astype(
            np.float32,
            copy=False,
        )

        return {
            "input": torch.from_numpy(
                np.ascontiguousarray(model_input)
            ),
            "target": torch.from_numpy(
                np.ascontiguousarray(target_chw)
            ),
            "valid_mask": torch.from_numpy(
                valid_float[None, :, :].copy()
            ),
            "received_mask": torch.from_numpy(
                received[None, :, :].copy()
            ),
            "missing_mask": torch.from_numpy(
                missing[None, :, :].astype(np.float32)
            ),
            "loss_mask": torch.from_numpy(
                loss_mask[None, :, :].copy()
            ),
            "filename": record.filename,
            "target_name": record.target,
            "origin_yx": torch.tensor(
                (y0, x0),
                dtype=torch.int64,
            ),
            "sample_index": torch.tensor(
                sample_index,
                dtype=torch.int64,
            ),
        }


def build_hags_dataloaders(
    config: Mapping[str, Any],
    *,
    project_root: str | Path,
) -> tuple[
    dict[str, DataLoader],
    dict[str, HAGSRestorationDataset],
]:
    """Build train/validation/test loaders from frozen HAGS split files."""

    root = Path(project_root).resolve()

    dataset_cfg = dict(config.get("dataset", {}))
    norm_cfg = dict(config.get("normalization", {}))
    patch_cfg = dict(config.get("patch", {}))
    tx_cfg = dict(config.get("transmission", {}))
    loader_cfg = dict(config.get("loader", {}))
    model_cfg = dict(config.get("model", {}))

    def resolved(value: str | Path) -> Path:
        path = Path(value).expanduser()

        if path.is_absolute():
            return path

        return root / path

    image_dir = resolved(
        dataset_cfg.get(
            "image_dir",
            "data/raw/HAGS/images",
        )
    )

    manifest_path = resolved(
        dataset_cfg.get(
            "manifest",
            "data/processed/HAGS/hags_usable_manifest.csv",
        )
    )

    split_dir = resolved(
        dataset_cfg.get(
            "split_dir",
            "data/splits",
        )
    )

    split_paths = {
        "train": split_dir / "train.txt",
        "val": split_dir / "val.txt",
        "test": split_dir / "test.txt",
    }

    validity_metadata_cfg = dict(tx_cfg.get("validity_metadata", {}))
    validity_metadata_enabled = bool(
        validity_metadata_cfg.get("enabled", False)
    )
    validity_metadata_manifest = None
    if validity_metadata_enabled:
        manifest_value = validity_metadata_cfg.get("manifest")
        if not manifest_value:
            raise ValueError(
                "transmission.validity_metadata.enabled is true, but "
                "transmission.validity_metadata.manifest is missing"
            )
        validity_metadata_manifest = resolved(manifest_value)
        if not validity_metadata_manifest.is_file():
            raise FileNotFoundError(
                "Validity metadata is enabled but its manifest does not exist: "
                f"{validity_metadata_manifest}"
            )

    # Validate all splits before creating any Dataset.
    validate_hags_splits(
        manifest_path,
        split_paths,
        require_exhaustive=True,
    )

    common = {
        "image_dir": image_dir,
        "manifest_path": manifest_path,
        "patch_size": int(patch_cfg.get("size", 256)),
        "chunk_size": int(tx_cfg.get("chunk_size", 32)),
        "loss_ratio": float(tx_cfg.get("loss_ratio", 0.30)),
        "asinh_scale": float(
            norm_cfg.get(
                "scale",
                0.01584292672164738,
            )
        ),
        "seed": int(config.get("project", {}).get("seed", 42)),
        "min_valid_fraction": float(
            patch_cfg.get("min_valid_fraction", 0.80)
        ),
        "min_missing_valid_fraction": float(
            patch_cfg.get("min_missing_valid_fraction", 0.05)
        ),
        "max_patch_attempts": int(
            patch_cfg.get("max_patch_attempts", 24)
        ),
        "expected_bunit": str(
            norm_cfg.get("unit", "ELECTRONS/S")
        ),
        "include_validity_channel": bool(
            model_cfg.get("include_validity_channel", True)
        ),
        "validity_metadata_manifest": validity_metadata_manifest,
    }

    train_samples = int(
        patch_cfg.get(
            "samples_per_image_per_epoch",
            16,
        )
    )

    eval_samples = int(
        patch_cfg.get(
            "evaluation_samples_per_image",
            2,
        )
    )

    datasets = {
        "train": HAGSRestorationDataset(
            split_file=split_paths["train"],
            samples_per_image=train_samples,
            training=True,
            **common,
        ),

        "val": HAGSRestorationDataset(
            split_file=split_paths["val"],
            samples_per_image=eval_samples,
            training=False,
            seed=common["seed"] + 100_000,
            **{
                key: value
                for key, value in common.items()
                if key != "seed"
            },
        ),

        "test": HAGSRestorationDataset(
            split_file=split_paths["test"],
            samples_per_image=eval_samples,
            training=False,
            seed=common["seed"] + 200_000,
            **{
                key: value
                for key, value in common.items()
                if key != "seed"
            },
        ),
    }

    batch_size = int(loader_cfg.get("batch_size", 1))
    workers = int(loader_cfg.get("num_workers", 0))

    if batch_size < 1 or workers < 0:
        raise ValueError(
            "loader batch_size must be >= 1 and num_workers must be >= 0"
        )

    pin_memory = bool(
        loader_cfg.get("pin_memory", False)
    )

    generator = torch.Generator().manual_seed(
        int(config.get("project", {}).get("seed", 42))
    )

    loaders = {
        "train": DataLoader(
            datasets["train"],
            batch_size=batch_size,
            shuffle=True,
            num_workers=workers,
            pin_memory=pin_memory,
            persistent_workers=False,
            generator=generator,
        ),

        "val": DataLoader(
            datasets["val"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=workers,
            pin_memory=pin_memory,
            persistent_workers=False,
        ),

        "test": DataLoader(
            datasets["test"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=workers,
            pin_memory=pin_memory,
            persistent_workers=False,
        ),
    }

    return loaders, datasets
