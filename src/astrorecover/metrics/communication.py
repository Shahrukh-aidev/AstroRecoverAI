"""Byte accounting for first-pass delivery and selective retransmission.

The first-pass image bytes count every chunk sent, including chunks later lost.
Validity metadata is a reliable side-channel packet and is charged once per
original observation. Requested chunks are additional transmissions.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from numbers import Integral
from typing import Mapping, Sequence

from astrorecover.transmission.chunks import Chunk


@dataclass(frozen=True)
class CommunicationCost:
    initial_image_payload_bytes: int
    initial_lost_payload_bytes: int
    validity_metadata_bytes: int
    control_bytes: int
    retransmission_payload_bytes: int
    total_transmitted_bytes: int
    full_retransmission_total_bytes: int
    retransmission_bytes_saved: int
    retransmission_savings_fraction: float
    received_image_payload_bytes: int
    received_data_bytes_including_validity: int
    missing_chunk_count: int
    requested_chunk_count: int

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)


def compute_communication_cost(
    chunks: Sequence[Chunk],
    missing_chunk_ids: set[int],
    requested_chunk_ids: set[int],
    *,
    validity_metadata_bytes: int,
    control_bytes: int = 0,
    bytes_per_pixel: int = 4,
    channels: int = 1,
    chunk_payload_bytes: Mapping[int, int] | None = None,
) -> CommunicationCost:
    """Calculate actual sent bytes for one observation.

    By default, each SCI pixel is represented as ``channels`` values of
    ``bytes_per_pixel`` bytes (float32 SCI: 4 bytes/pixel). For compressed or
    otherwise variable-sized payloads, pass exact ``chunk_payload_bytes`` for
    every chunk index. ``validity_metadata_bytes`` should be the length of one
    serialized full-observation validity packet, not one packet per patch.
    """
    if not chunks:
        raise ValueError("chunks must not be empty")
    byte_counts = {
        "validity_metadata_bytes": validity_metadata_bytes,
        "control_bytes": control_bytes,
    }
    for name, value in byte_counts.items():
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    validity_metadata_bytes = int(validity_metadata_bytes)
    control_bytes = int(control_bytes)

    chunk_ids = [int(chunk.index) for chunk in chunks]
    known_ids = set(chunk_ids)
    if len(known_ids) != len(chunk_ids):
        raise ValueError("chunk indices must be unique")

    missing = set(missing_chunk_ids)
    requested = set(requested_chunk_ids)
    unknown_missing = missing - known_ids
    unknown_requested = requested - known_ids
    if unknown_missing:
        raise ValueError(f"unknown missing chunk IDs: {sorted(unknown_missing)}")
    if unknown_requested:
        raise ValueError(f"unknown requested chunk IDs: {sorted(unknown_requested)}")
    if not requested.issubset(missing):
        raise ValueError("only chunks missing from the first pass may be requested")

    if chunk_payload_bytes is None:
        if (
            isinstance(bytes_per_pixel, bool)
            or not isinstance(bytes_per_pixel, Integral)
            or isinstance(channels, bool)
            or not isinstance(channels, Integral)
            or bytes_per_pixel < 1
            or channels < 1
        ):
            raise ValueError("bytes_per_pixel and channels must be positive integers")
        payload_sizes = {
            int(chunk.index): int(chunk.pixels) * int(bytes_per_pixel) * int(channels)
            for chunk in chunks
        }
    else:
        payload_sizes: dict[int, int] = {}
        for key, value in chunk_payload_bytes.items():
            if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
                raise ValueError("every chunk payload size must be a positive integer")
            payload_sizes[int(key)] = int(value)
        if set(payload_sizes) != known_ids:
            raise ValueError("chunk_payload_bytes must provide exactly one size per chunk")

    initial_bytes = sum(payload_sizes.values())
    initial_lost_bytes = sum(payload_sizes[index] for index in missing)
    retransmission_bytes = sum(payload_sizes[index] for index in requested)
    all_missing_retransmission_bytes = initial_lost_bytes

    total_transmitted = (
        initial_bytes
        + validity_metadata_bytes
        + control_bytes
        + retransmission_bytes
    )
    full_retransmission_total = (
        initial_bytes
        + validity_metadata_bytes
        + control_bytes
        + all_missing_retransmission_bytes
    )
    saved = all_missing_retransmission_bytes - retransmission_bytes
    savings_fraction = (
        saved / all_missing_retransmission_bytes
        if all_missing_retransmission_bytes
        else 0.0
    )
    received_image_bytes = initial_bytes - initial_lost_bytes + retransmission_bytes

    return CommunicationCost(
        initial_image_payload_bytes=initial_bytes,
        initial_lost_payload_bytes=initial_lost_bytes,
        validity_metadata_bytes=int(validity_metadata_bytes),
        control_bytes=int(control_bytes),
        retransmission_payload_bytes=retransmission_bytes,
        total_transmitted_bytes=total_transmitted,
        full_retransmission_total_bytes=full_retransmission_total,
        retransmission_bytes_saved=saved,
        retransmission_savings_fraction=float(savings_fraction),
        received_image_payload_bytes=received_image_bytes,
        received_data_bytes_including_validity=received_image_bytes + validity_metadata_bytes,
        missing_chunk_count=len(missing),
        requested_chunk_count=len(requested),
    )
