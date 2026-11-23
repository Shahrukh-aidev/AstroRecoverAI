"""HAGS FITS loading, validity-side-channel verification and safe output writing."""
from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np
from astropy.io import fits

from astrorecover.degradation.chunk_mask import (
    build_received_pixel_mask,
    generate_missing_chunk_ids,
)
from astrorecover.transmission.chunks import split_into_chunks
from astrorecover.transmission.validity_metadata import deserialize_validity_mask


@dataclass
class HAGSObservation:
    filename: str
    path: Path
    sci_original: np.ndarray
    sci_float32: np.ndarray
    valid_mask: np.ndarray
    sci_header: fits.Header
    original_shape: tuple[int, int]
    bunit: str


def load_hags_observation(
    fits_path: str | Path,
    *,
    validity_manifest: str | Path,
    expected_bunit: str = "ELECTRONS/S",
) -> HAGSObservation:
    """Read SCI/WHT and require the full-observation CRC/SHA-verified V packet."""
    fits_path = Path(fits_path).resolve()
    manifest_path = Path(validity_manifest).resolve()
    if not fits_path.is_file():
        raise FileNotFoundError(f"FITS observation not found: {fits_path}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Validity metadata manifest not found: {manifest_path}")

    with fits.open(fits_path, memmap=True, lazy_load_hdus=True) as hdul:
        if "SCI" not in hdul or "WHT" not in hdul:
            raise ValueError(f"SCI/WHT extension missing from {fits_path.name}")
        sci_hdu = hdul["SCI"]
        wht_hdu = hdul["WHT"]
        if sci_hdu.data is None or wht_hdu.data is None:
            raise ValueError(f"SCI/WHT data missing from {fits_path.name}")
        if sci_hdu.data.ndim != 2 or sci_hdu.data.shape != wht_hdu.data.shape:
            raise ValueError(f"SCI/WHT must be matching 2D arrays: {fits_path.name}")

        bunit = str(sci_hdu.header.get("BUNIT", "")).strip().upper()
        if expected_bunit and bunit != expected_bunit.strip().upper():
            raise ValueError(
                f"Unexpected SCI BUNIT in {fits_path.name}: {bunit!r}; "
                f"expected {expected_bunit!r}"
            )

        sci_view = np.asarray(sci_hdu.data)
        wht_view = np.asarray(wht_hdu.data)
        fits_valid = np.isfinite(sci_view) & np.isfinite(wht_view) & (wht_view > 0)
        sci_original = np.array(sci_view, copy=True)
        sci_float32 = np.asarray(sci_view, dtype=np.float32).copy()
        sci_header = sci_hdu.header.copy()
        shape = tuple(map(int, sci_view.shape))

    if not np.isfinite(sci_float32[fits_valid]).all():
        raise FloatingPointError(
            f"Valid SCI values cannot be represented as finite float32: {fits_path.name}"
        )

    entries: dict[str, dict[str, str]] = {}
    with manifest_path.open("r", newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        required = {
            "filename", "packet_path", "height", "width", "packet_bytes",
            "packet_sha256", "source_size_bytes",
        }
        missing_columns = required - set(reader.fieldnames or [])
        if missing_columns:
            raise ValueError(
                f"Validity manifest missing columns: {sorted(missing_columns)}"
            )
        for row in reader:
            name = (row.get("filename") or "").strip()
            if name in entries:
                raise ValueError(f"Duplicate validity manifest row: {name}")
            entries[name] = row

    entry = entries.get(fits_path.name)
    if entry is None:
        raise ValueError(f"No validity side-channel entry for {fits_path.name}")

    packet_value = Path(entry["packet_path"].strip()).expanduser()
    packet_path = (
        packet_value.resolve()
        if packet_value.is_absolute()
        else (manifest_path.parent / packet_value).resolve()
    )
    if not packet_path.is_file():
        raise FileNotFoundError(f"Validity packet not found: {packet_path}")

    expected_height, expected_width = int(entry["height"]), int(entry["width"])
    if (expected_height, expected_width) != shape:
        raise ValueError(
            f"Validity manifest dimensions {(expected_height, expected_width)} != FITS {shape}"
        )
    packet_bytes = packet_path.read_bytes()
    if len(packet_bytes) != int(entry["packet_bytes"]):
        raise ValueError(f"Validity packet byte-count mismatch for {fits_path.name}")
    if int(entry["source_size_bytes"]) != fits_path.stat().st_size:
        raise ValueError(f"Validity packet source-size mismatch for {fits_path.name}")
    actual_sha256 = hashlib.sha256(packet_bytes).hexdigest()
    if actual_sha256 != entry["packet_sha256"].strip().lower():
        raise ValueError(f"Validity packet SHA256 mismatch for {fits_path.name}")

    valid_mask = deserialize_validity_mask(
        packet_bytes,
        expected_image_id=fits_path.name,
    )
    if valid_mask.shape != shape:
        raise ValueError(f"Decoded validity packet shape mismatch for {fits_path.name}")
    if not np.array_equal(valid_mask, fits_valid):
        mismatch_count = int(np.count_nonzero(valid_mask != fits_valid))
        raise ValueError(
            f"Validity side-channel disagrees with SCI/WHT for {fits_path.name}: "
            f"{mismatch_count:,} pixels differ"
        )

    return HAGSObservation(
        filename=fits_path.name,
        path=fits_path,
        sci_original=sci_original,
        sci_float32=sci_float32,
        valid_mask=valid_mask,
        sci_header=sci_header,
        original_shape=shape,
        bunit=bunit,
    )


def make_observation_loss_mask(
    shape: tuple[int, int],
    *,
    chunk_size: int = 32,
    loss_ratio: float = 0.30,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, set[int], list[Any]]:
    """Generate one global chunk-loss pattern for the entire observation."""
    chunks = split_into_chunks(shape[0], shape[1], chunk_size)
    missing_ids = generate_missing_chunk_ids(
        shape[0], shape[1], chunk_size, loss_ratio, seed
    )
    all_ids = {chunk.index for chunk in chunks}
    received_ids = all_ids - missing_ids
    received = build_received_pixel_mask(shape, chunks, received_ids)
    missing = ~received
    if not np.array_equal(received | missing, np.ones(shape, dtype=bool)):
        raise AssertionError("Received/missing masks do not partition the observation")
    return received, missing, missing_ids, chunks


def _masked_metrics(reference: np.ndarray, prediction: np.ndarray) -> dict[str, float | None]:
    ref = np.asarray(reference, dtype=np.float64).reshape(-1)
    pred = np.asarray(prediction, dtype=np.float64).reshape(-1)
    if ref.size == 0 or ref.shape != pred.shape:
        raise ValueError("Metric arrays must be non-empty and have matching shapes")
    if not np.isfinite(ref).all() or not np.isfinite(pred).all():
        raise FloatingPointError("Metric arrays contain non-finite values")
    error = pred - ref
    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error * error))),
        "bias_prediction_minus_target": float(np.mean(error)),
    }


def build_recovered_sci(
    observation: HAGSObservation,
    predicted_normalized: np.ndarray,
    reconstruction_mask: np.ndarray,
    *,
    asinh_scale: float,
) -> np.ndarray:
    """Replace only originally-valid missing SCI pixels; copy all other SCI values."""
    if not math.isfinite(asinh_scale) or asinh_scale <= 0:
        raise ValueError("asinh_scale must be finite and positive")
    predicted = np.asarray(predicted_normalized, dtype=np.float32)
    mask = np.asarray(reconstruction_mask, dtype=bool)
    if predicted.shape != observation.original_shape or mask.shape != observation.original_shape:
        raise ValueError("Prediction and reconstruction mask must match the FITS SCI shape")
    if np.any(mask & ~observation.valid_mask):
        raise ValueError("Reconstruction mask includes originally-invalid pixels")
    if not np.isfinite(predicted[mask]).all():
        raise FloatingPointError("Missing-valid normalized predictions are non-finite")

    recovered = np.array(observation.sci_original, copy=True)
    prediction_sci = float(asinh_scale) * np.sinh(predicted[mask].astype(np.float64))
    if not np.isfinite(prediction_sci).all():
        raise FloatingPointError("Inverse-asinh predictions contain non-finite SCI values")
    recovered[mask] = prediction_sci.astype(recovered.dtype, copy=False)
    return recovered


def make_summary(
    observation: HAGSObservation,
    recovered_sci: np.ndarray,
    normalized_reference: np.ndarray,
    predicted_normalized: np.ndarray,
    received_mask: np.ndarray,
    missing_chunk_mask: np.ndarray,
    reconstruction_mask: np.ndarray,
    *,
    missing_chunk_count: int,
    total_chunk_count: int,
    tile_count: int,
    seed: int,
    loss_ratio: float,
    chunk_size: int,
    tile_size: int,
    overlap: int,
    asinh_scale: float,
    model_metadata: dict[str, Any],
    device: str,
) -> dict[str, Any]:
    """Create image-level metrics over the complete observation's missing-valid region."""
    valid = observation.valid_mask
    received = np.asarray(received_mask, dtype=bool)
    missing_chunks = np.asarray(missing_chunk_mask, dtype=bool)
    rec_mask = np.asarray(reconstruction_mask, dtype=bool)
    if rec_mask.shape != valid.shape or received.shape != valid.shape:
        raise ValueError("Summary masks do not match observation dimensions")

    missing_valid = valid & missing_chunks
    if not np.array_equal(rec_mask, missing_valid):
        raise AssertionError("The reconstruction mask must equal valid & missing")

    # Exact preservation applies to all received pixels. Invalid pixels are
    # separately preserved as their original SCI values and are never inferred.
    if not np.array_equal(recovered_sci[received], observation.sci_original[received], equal_nan=True):
        raise AssertionError("One or more received SCI values changed")
    if not np.array_equal(recovered_sci[~valid], observation.sci_original[~valid], equal_nan=True):
        raise AssertionError("One or more originally-invalid SCI values changed")
    if not np.isfinite(recovered_sci[missing_valid]).all():
        raise FloatingPointError("Recovered SCI has non-finite values in reconstructed pixels")

    target_norm = np.asarray(normalized_reference, dtype=np.float32)[missing_valid]
    prediction_norm = np.asarray(predicted_normalized, dtype=np.float32)[missing_valid]
    normalized_metrics = _masked_metrics(target_norm, prediction_norm)
    valid_target_norm = np.asarray(normalized_reference, dtype=np.float32)[valid]
    data_range = float(valid_target_norm.max() - valid_target_norm.min())
    mse = normalized_metrics["rmse"] ** 2
    normalized_metrics["psnr_db"] = (
        None if mse == 0 else float(10.0 * math.log10((data_range * data_range) / mse))
    )

    target_sci = observation.sci_float32[missing_valid].astype(np.float64)
    predicted_sci = recovered_sci[missing_valid].astype(np.float64)
    sci_metrics = _masked_metrics(target_sci, predicted_sci)
    target_sum = float(np.sum(target_sci, dtype=np.float64))
    prediction_sum = float(np.sum(predicted_sci, dtype=np.float64))
    sci_metrics["target_missing_region_sci_sum"] = target_sum
    sci_metrics["prediction_missing_region_sci_sum"] = prediction_sum
    sci_metrics["relative_missing_region_sci_sum_error_percent"] = (
        float(abs(prediction_sum - target_sum) / abs(target_sum) * 100.0)
        if abs(target_sum) > 1e-12 else None
    )

    return {
        "evaluation_scope": "one complete HAGS FITS observation; metrics scored only on originally-valid missing SCI pixels",
        "observation": {
            "filename": observation.filename,
            "shape": list(observation.original_shape),
            "sci_bunit": observation.bunit,
            "valid_pixels": int(valid.sum()),
            "originally_invalid_pixels": int((~valid).sum()),
            "received_pixels": int(received.sum()),
            "missing_chunk_pixels": int(missing_chunks.sum()),
            "missing_valid_pixels_scored": int(missing_valid.sum()),
            "missing_valid_fraction_of_full_image": float(missing_valid.mean()),
        },
        "transmission_simulation": {
            "chunk_size_pixels": chunk_size,
            "total_chunks": total_chunk_count,
            "missing_chunks": missing_chunk_count,
            "actual_missing_chunk_fraction": float(missing_chunk_count / total_chunk_count),
            "requested_loss_ratio": loss_ratio,
            "seed": seed,
            "scope": "one global row-major chunk grid over the complete observation",
        },
        "inference": {
            "tile_size": tile_size,
            "overlap": overlap,
            "stride": tile_size - overlap,
            "tiles_evaluated": tile_count,
            "device": device,
            "checkpoint": model_metadata,
        },
        "normalization": {
            "transform": "asinh(SCI / scale)",
            "inverse": "scale * sinh(normalized_value)",
            "scale": asinh_scale,
            "normalized_psnr_data_range": data_range,
            "data_range_definition": "max minus min of originally-valid normalized SCI over this complete observation",
        },
        "metrics_on_missing_valid_pixels": {
            "normalized_asinh": normalized_metrics,
            "original_sci_units": sci_metrics,
        },
        "integrity": {
            "received_sci_preserved_exactly": True,
            "received_pixels_checked": int(received.sum()),
            "originally_invalid_sci_preserved": True,
            "originally_invalid_pixels_checked": int((~valid).sum()),
            "reconstructed_pixels": int(rec_mask.sum()),
            "wht_extension_modified": False,
            "validity_sidechannel_verified_against_sci_wht": True,
        },
        "notes": [
            "This is full-observation evaluation, not the earlier 50-patch evaluation.",
            "SCI_RECOVERED changes only originally-valid pixels in simulated missing chunks.",
            "Original SCI, WHT and other input HDUs are retained; reconstructed pixels do not receive invented WHT values.",
            "PSNR is computed over missing-valid pixels using the valid normalized SCI range for this observation.",
            "SSIM and Stage B astronomical source measurements are not yet included in this first Stage A implementation.",
        ],
    }


def write_recovered_fits(
    observation: HAGSObservation,
    output_path: str | Path,
    recovered_sci: np.ndarray,
    received_mask: np.ndarray,
    reconstruction_mask: np.ndarray,
    *,
    missing_chunk_mask: np.ndarray,
    model_name: str,
    seed: int,
    loss_ratio: float,
    tile_size: int,
    overlap: int,
    asinh_scale: float,
) -> Path:
    """Write a new FITS product while retaining all original HDUs unchanged."""
    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite an existing recovery product: {output_path}"
        )

    recovered = np.asarray(recovered_sci)
    received = np.asarray(received_mask, dtype=bool)
    rec_mask = np.asarray(reconstruction_mask, dtype=bool)
    missing = np.asarray(missing_chunk_mask, dtype=bool)
    shape = observation.original_shape
    if any(array.shape != shape for array in (recovered, received, rec_mask, missing)):
        raise ValueError("FITS output arrays must match the original SCI dimensions")

    with fits.open(observation.path, memmap=True, lazy_load_hdus=True) as source:
        copied_hdus = [hdu.copy() for hdu in source]

    existing_names = {str(hdu.name).upper() for hdu in copied_hdus}
    new_names = {"SCI_DAMAGED", "SCI_RECOVERED", "CHUNK_RECEIVED", "RECOVERY_MASK"}
    conflicts = existing_names & new_names
    if conflicts:
        raise ValueError(f"Input FITS already contains recovery extension names: {sorted(conflicts)}")

    sci_header = observation.sci_header.copy()
    sci_header["ARCMODEL"] = (model_name, "AstroRecoverAI restoration model")
    sci_header["ARCSEED"] = (int(seed), "Global observation chunk-loss RNG seed")
    sci_header["ARCLRAT"] = (float(loss_ratio), "Requested fraction of lost chunks")
    sci_header["ARCTILE"] = (int(tile_size), "Model inference tile size in pixels")
    sci_header["ARCOVLP"] = (int(overlap), "Overlap between inference tiles in pixels")
    sci_header["ARCSCALE"] = (float(asinh_scale), "SCI asinh normalization scale")

    damaged = np.array(observation.sci_original, copy=True)
    if np.issubdtype(damaged.dtype, np.floating):
        damaged[~received] = np.nan
    else:
        raise TypeError("SCI_DAMAGED requires a floating-point SCI array to mark lost chunks as NaN")

    damaged_header = sci_header.copy()
    damaged_header["EXTNAME"] = "SCI_DAMAGED"
    damaged_header.add_comment("Simulated receiver image; all pixels in missing chunks are NaN.")

    recovered_header = sci_header.copy()
    recovered_header["EXTNAME"] = "SCI_RECOVERED"
    recovered_header.add_comment("Only originally-valid pixels in missing chunks are reconstructed.")
    recovered_header.add_comment("Original SCI and WHT HDUs are retained unchanged.")

    received_header = observation.sci_header.copy()
    received_header["EXTNAME"] = "CHUNK_RECEIVED"
    received_header["BUNIT"] = "1"
    received_header.add_comment("1=application chunk received; 0=chunk lost.")

    recovery_header = observation.sci_header.copy()
    recovery_header["EXTNAME"] = "RECOVERY_MASK"
    recovery_header["BUNIT"] = "1"
    recovery_header.add_comment("1=originally-valid missing SCI pixel reconstructed by the model.")

    hdul = fits.HDUList(copied_hdus)
    hdul.append(fits.ImageHDU(data=damaged, header=damaged_header, name="SCI_DAMAGED"))
    hdul.append(fits.ImageHDU(data=np.array(recovered, copy=True), header=recovered_header, name="SCI_RECOVERED"))
    hdul.append(fits.ImageHDU(data=received.astype(np.uint8), header=received_header, name="CHUNK_RECEIVED"))
    hdul.append(fits.ImageHDU(data=rec_mask.astype(np.uint8), header=recovery_header, name="RECOVERY_MASK"))

    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=output_path.stem + ".",
            suffix=".tmp.fits",
            dir=output_path.parent,
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
        hdul.writeto(temporary_path, overwrite=True, checksum=True)
        os.replace(temporary_path, output_path)
    except Exception:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
        raise
    finally:
        hdul.close()

    return output_path


def write_json(path: str | Path, payload: dict[str, Any]) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    return output
