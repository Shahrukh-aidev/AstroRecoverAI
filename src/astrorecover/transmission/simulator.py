"""Deterministic simulation of application-level chunk loss and payload accounting."""
from __future__ import annotations

import numpy as np
from astrorecover.transmission.chunks import Chunk


def estimate_bytes_for_chunks(image: np.ndarray, chunks: list[Chunk],
                              chunk_ids: set[int]) -> int:
    """Estimate uncompressed payload bytes for selected chunks, excluding protocol overhead."""
    array = np.asarray(image)
    known = {chunk.index for chunk in chunks}
    unknown = chunk_ids - known
    if unknown:
        raise ValueError(f"Unknown chunk IDs: {sorted(unknown)}")
    return int(sum(chunks[index].pixels * (array.dtype.itemsize *
                    (1 if array.ndim == 2 else int(np.prod(array.shape[2:]))))
                   for index in chunk_ids))


def retransmission_reduction_percent(baseline_bytes: int, policy_bytes: int) -> float:
    """Return percentage payload reduction against a declared baseline."""
    if baseline_bytes < 0 or policy_bytes < 0:
        raise ValueError("byte counts cannot be negative")
    if baseline_bytes == 0:
        return 0.0 if policy_bytes == 0 else -100.0 * policy_bytes
    return 100.0 * (baseline_bytes - policy_bytes) / baseline_bytes
