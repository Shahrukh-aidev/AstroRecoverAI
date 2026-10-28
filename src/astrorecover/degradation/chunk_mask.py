"""Generate deterministic tile-loss masks for controlled experiments."""
from __future__ import annotations

import numpy as np
from astrorecover.transmission.chunks import Chunk, split_into_chunks


def generate_missing_chunk_ids(height: int, width: int, tile_size: int,
                               loss_ratio: float, seed: int = 42) -> set[int]:
    """Select a reproducible fraction of whole chunks as lost."""
    if not 0.0 <= loss_ratio < 1.0:
        raise ValueError("loss_ratio must be in [0, 1). Use values below 1 for a non-empty receiver.")
    chunks = split_into_chunks(height, width, tile_size)
    n_missing = int(round(len(chunks) * loss_ratio))
    if n_missing == 0:
        return set()
    chosen = np.random.default_rng(seed).choice(len(chunks), size=n_missing, replace=False)
    return {int(index) for index in chosen}


def build_pixel_mask(shape: tuple[int, int], chunks: list[Chunk],
                     missing_ids: set[int]) -> np.ndarray:
    """Return an HxW Boolean mask; True means the pixel's chunk is missing."""
    height, width = shape
    mask = np.zeros((height, width), dtype=bool)
    for chunk in chunks:
        if chunk.index in missing_ids:
            mask[chunk.y0:chunk.y1, chunk.x0:chunk.x1] = True
    return mask
