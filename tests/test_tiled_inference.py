from __future__ import annotations

import numpy as np
import torch
from torch import nn

from astrorecover.inference.tiled_inference import (
    TiledInferenceConfig,
    run_tiled_inference,
    tile_starts,
)


class ConstantModel(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.full(
            (x.shape[0], 1, x.shape[2], x.shape[3]),
            0.25,
            dtype=x.dtype,
            device=x.device,
        )


def test_tile_starts_cover_axis_and_keep_stride_alignment() -> None:
    starts = tile_starts(4302, tile_size=256, stride=192)
    assert starts[0] == 0
    assert starts[-1] * 1 + 256 >= 4302
    assert all(value % 32 == 0 for value in starts)


def test_tiled_inference_predicts_only_missing_valid_pixels() -> None:
    shape = (430, 421)
    target = np.ones(shape, dtype=np.float32)
    valid = np.ones(shape, dtype=bool)
    received = np.ones(shape, dtype=bool)
    received[64:160, 64:160] = False
    valid[100:120, 100:120] = False

    config = TiledInferenceConfig(tile_size=256, overlap=64, chunk_size=32, batch_size=2)
    prediction, tile_count = run_tiled_inference(
        ConstantModel(),
        target,
        received,
        valid,
        device=torch.device("cpu"),
        config=config,
    )

    missing_valid = valid & ~received
    assert tile_count > 1
    assert np.all(prediction[missing_valid] == np.float32(0.25))
    assert np.all(prediction[~missing_valid] == 0.0)


def test_invalid_tile_geometry_is_rejected() -> None:
    config = TiledInferenceConfig(tile_size=256, overlap=48, chunk_size=32)
    try:
        config.validate()
    except ValueError as exc:
        assert "stride" in str(exc)
    else:
        raise AssertionError("Expected non-chunk-aligned stride to be rejected")
