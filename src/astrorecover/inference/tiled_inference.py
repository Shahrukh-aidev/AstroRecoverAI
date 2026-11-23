"""Overlap-tiled inference with weighted blending for complete 2D observations."""
from __future__ import annotations

from dataclasses import dataclass
import math
from collections.abc import Iterator

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class TiledInferenceConfig:
    """Geometry and batching for the 256x256 HAGS restoration models."""

    tile_size: int = 256
    overlap: int = 64
    chunk_size: int = 32
    batch_size: int = 2

    def validate(self) -> None:
        if self.tile_size < 32 or self.tile_size % 4:
            raise ValueError("tile_size must be >=32 and divisible by 4")
        if self.chunk_size < 1 or self.tile_size % self.chunk_size:
            raise ValueError("tile_size must be divisible by chunk_size")
        if not 0 <= self.overlap < self.tile_size:
            raise ValueError("overlap must be in [0, tile_size)")
        stride = self.tile_size - self.overlap
        if stride % self.chunk_size:
            raise ValueError(
                "tile stride must be divisible by chunk_size so local model chunks "
                "remain aligned with the observation-level chunk grid"
            )
        if self.batch_size < 1:
            raise ValueError("batch_size must be >=1")

    @property
    def stride(self) -> int:
        return self.tile_size - self.overlap


def tile_starts(length: int, tile_size: int, stride: int) -> list[int]:
    """Return stride-aligned starts covering an axis, allowing final zero padding."""
    if length < 1 or tile_size < 1 or stride < 1:
        raise ValueError("length, tile_size and stride must be positive")
    if length <= tile_size:
        return [0]
    steps = int(math.ceil((length - tile_size) / stride))
    return [index * stride for index in range(steps + 1)]


def _tile_batches(
    observed: np.ndarray,
    received: np.ndarray,
    valid: np.ndarray,
    *,
    config: TiledInferenceConfig,
) -> Iterator[tuple[list[tuple[int, int, int, int]], np.ndarray]]:
    """Yield batches of [Y,R,V] tiles, zero-padding only beyond image edges."""
    height, width = observed.shape
    y_starts = tile_starts(height, config.tile_size, config.stride)
    x_starts = tile_starts(width, config.tile_size, config.stride)
    pending_meta: list[tuple[int, int, int, int]] = []
    pending_tiles: list[np.ndarray] = []

    for y0 in y_starts:
        for x0 in x_starts:
            y1 = min(y0 + config.tile_size, height)
            x1 = min(x0 + config.tile_size, width)
            tile_y = np.zeros((config.tile_size, config.tile_size), dtype=np.float32)
            tile_r = np.zeros_like(tile_y)
            tile_v = np.zeros_like(tile_y)
            crop = np.s_[y0:y1, x0:x1]
            local = np.s_[0:y1 - y0, 0:x1 - x0]

            tile_y[local] = observed[crop]
            tile_r[local] = received[crop].astype(np.float32, copy=False)
            tile_v[local] = valid[crop].astype(np.float32, copy=False)
            pending_tiles.append(np.stack((tile_y, tile_r, tile_v), axis=0))
            pending_meta.append((y0, x0, y1, x1))

            if len(pending_tiles) == config.batch_size:
                yield pending_meta, np.stack(pending_tiles, axis=0)
                pending_meta, pending_tiles = [], []

    if pending_tiles:
        yield pending_meta, np.stack(pending_tiles, axis=0)


def run_tiled_inference(
    model: nn.Module,
    normalized_sci: np.ndarray,
    received_mask: np.ndarray,
    valid_mask: np.ndarray,
    *,
    device: torch.device,
    config: TiledInferenceConfig = TiledInferenceConfig(),
) -> tuple[np.ndarray, int]:
    """Predict only missing-valid pixels and blend overlapping tile outputs.

    Args:
        normalized_sci: Full observation transformed as asinh(SCI / scale),
            with originally invalid pixels represented as zero.
        received_mask: Boolean HxW mask. True means the application chunk arrived.
        valid_mask: Boolean HxW original SCI/WHT validity mask.
        device: Selected Torch device.
        config: Tile, overlap, chunk alignment and batch settings.

    Returns:
        A float32 HxW array containing normalized predictions at missing-valid
        pixels and zeros elsewhere, plus the number of model tiles evaluated.
    """
    config.validate()
    target = np.asarray(normalized_sci, dtype=np.float32)
    received = np.asarray(received_mask, dtype=bool)
    valid = np.asarray(valid_mask, dtype=bool)
    if target.ndim != 2 or target.shape != received.shape or target.shape != valid.shape:
        raise ValueError("normalized_sci, received_mask and valid_mask must be matching 2D arrays")
    if not np.isfinite(target).all():
        raise ValueError("normalized_sci contains non-finite values")

    missing_valid = valid & ~received
    if not missing_valid.any():
        raise ValueError("Observation has no originally-valid missing pixels to reconstruct")

    # Invalid and missing pixels are zero in Y. R describes chunk arrival, not
    # original astronomical validity; V separately identifies valid SCI/WHT.
    observed = target.copy()
    observed[~received] = 0.0
    observed[~valid] = 0.0

    # Positive Hann weights avoid a zero-weight outer border when an image edge
    # is covered by only one tile. Overlap regions are smoothly blended.
    one_d = np.hanning(config.tile_size + 2)[1:-1].astype(np.float32)
    one_d = np.maximum(one_d, np.float32(1e-3))
    window = np.outer(one_d, one_d).astype(np.float32, copy=False)

    height, width = target.shape
    prediction_sum = np.zeros((height, width), dtype=np.float32)
    weight_sum = np.zeros((height, width), dtype=np.float32)
    tile_count = 0

    model.eval()
    with torch.inference_mode():
        for locations, batch_array in _tile_batches(
            observed, received, valid, config=config
        ):
            batch_tensor = torch.from_numpy(np.ascontiguousarray(batch_array)).to(
                device, non_blocking=(device.type == "cuda")
            )
            outputs = model(batch_tensor)
            expected = (len(locations), 1, config.tile_size, config.tile_size)
            if tuple(outputs.shape) != expected:
                raise RuntimeError(
                    f"Model output shape {tuple(outputs.shape)} != expected {expected}"
                )
            if not torch.isfinite(outputs).all():
                raise FloatingPointError("Model produced non-finite tile predictions")

            output_array = outputs[:, 0].detach().float().cpu().numpy()
            for output, (y0, x0, y1, x1) in zip(output_array, locations, strict=True):
                local_h, local_w = y1 - y0, x1 - x0
                region = np.s_[y0:y1, x0:x1]
                local_missing = missing_valid[region]
                if local_missing.any():
                    local_weights = window[:local_h, :local_w]
                    sums_view = prediction_sum[region]
                    weights_view = weight_sum[region]
                    tile_prediction = output[:local_h, :local_w]
                    sums_view[local_missing] += (
                        tile_prediction[local_missing] * local_weights[local_missing]
                    )
                    weights_view[local_missing] += local_weights[local_missing]
                tile_count += 1

    if tile_count == 0:
        raise RuntimeError("No tiles were evaluated")
    if np.any(weight_sum[missing_valid] <= 0):
        raise RuntimeError("Some missing-valid pixels were not covered by a prediction tile")

    blended = np.zeros((height, width), dtype=np.float32)
    blended[missing_valid] = (
        prediction_sum[missing_valid] / weight_sum[missing_valid]
    )
    if not np.isfinite(blended[missing_valid]).all():
        raise FloatingPointError("Blended prediction contains non-finite missing-valid values")
    return blended, tile_count
