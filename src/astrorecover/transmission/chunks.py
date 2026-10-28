"""Application-level image tile geometry and image assembly helpers."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True, slots=True)
class Chunk:
    """A rectangular application-level image chunk (not a network packet)."""
    index: int
    row: int
    col: int
    y0: int
    y1: int
    x0: int
    x1: int

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def pixels(self) -> int:
        return self.height * self.width


def split_into_chunks(height: int, width: int, tile_size: int) -> list[Chunk]:
    """Return deterministic row-major chunk geometry; edge chunks may be smaller."""
    if height <= 0 or width <= 0:
        raise ValueError("height and width must be positive")
    if tile_size <= 0:
        raise ValueError("tile_size must be positive")
    chunks: list[Chunk] = []
    index = 0
    for row, y0 in enumerate(range(0, height, tile_size)):
        for col, x0 in enumerate(range(0, width, tile_size)):
            chunks.append(Chunk(index, row, col, y0, min(y0 + tile_size, height),
                                x0, min(x0 + tile_size, width)))
            index += 1
    return chunks


def assemble_received_image(image: np.ndarray, chunks: list[Chunk],
                            missing_ids: set[int], fill_value: int = 0
                            ) -> tuple[np.ndarray, np.ndarray]:
    """Assemble received chunks and return (received image, missing pixel mask)."""
    source = np.asarray(image)
    if source.ndim not in (2, 3):
        raise ValueError(f"Expected HxW or HxWxC image, got {source.shape}")
    received = np.full_like(source, fill_value)
    mask = np.zeros(source.shape[:2], dtype=bool)
    for chunk in chunks:
        region = np.s_[chunk.y0:chunk.y1, chunk.x0:chunk.x1]
        if chunk.index in missing_ids:
            mask[region] = True
        else:
            received[region] = source[region]
    unknown = missing_ids - {chunk.index for chunk in chunks}
    if unknown:
        raise ValueError(f"Unknown missing chunk IDs: {sorted(unknown)}")
    return received, mask


def restore_requested_chunks(received: np.ndarray, original: np.ndarray,
                             chunks: list[Chunk], requested_ids: set[int]) -> np.ndarray:
    """Replace requested tiles with original payloads (simulated retransmission)."""
    output = np.asarray(received).copy()
    source = np.asarray(original)
    if output.shape != source.shape:
        raise ValueError("received and original image shapes must match")
    known_ids = {chunk.index for chunk in chunks}
    unknown = requested_ids - known_ids
    if unknown:
        raise ValueError(f"Unknown requested chunk IDs: {sorted(unknown)}")
    for chunk in chunks:
        if chunk.index in requested_ids:
            region = np.s_[chunk.y0:chunk.y1, chunk.x0:chunk.x1]
            output[region] = source[region]
    return output
