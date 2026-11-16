import pytest

from astrorecover.metrics.communication import compute_communication_cost
from astrorecover.transmission.chunks import split_into_chunks


def test_communication_cost_counts_initial_loss_metadata_and_selective_retry():
    chunks = split_into_chunks(4, 12, 4)  # three chunks, 16 pixels each
    cost = compute_communication_cost(
        chunks,
        missing_chunk_ids={0, 1},
        requested_chunk_ids={0},
        validity_metadata_bytes=31,
        control_bytes=7,
        bytes_per_pixel=4,
    )

    assert cost.initial_image_payload_bytes == 192
    assert cost.initial_lost_payload_bytes == 128
    assert cost.validity_metadata_bytes == 31
    assert cost.control_bytes == 7
    assert cost.retransmission_payload_bytes == 64
    assert cost.total_transmitted_bytes == 294
    assert cost.full_retransmission_total_bytes == 358
    assert cost.retransmission_bytes_saved == 64
    assert cost.retransmission_savings_fraction == pytest.approx(0.5)
    assert cost.received_image_payload_bytes == 128


def test_communication_cost_full_retransmission_matches_reference():
    chunks = split_into_chunks(4, 8, 4)
    cost = compute_communication_cost(
        chunks,
        missing_chunk_ids={0, 1},
        requested_chunk_ids={0, 1},
        validity_metadata_bytes=24,
    )
    assert cost.total_transmitted_bytes == cost.full_retransmission_total_bytes
    assert cost.retransmission_bytes_saved == 0


def test_communication_cost_rejects_requesting_a_received_chunk():
    chunks = split_into_chunks(4, 8, 4)
    with pytest.raises(ValueError, match="only chunks missing"):
        compute_communication_cost(
            chunks,
            missing_chunk_ids={0},
            requested_chunk_ids={1},
            validity_metadata_bytes=24,
        )


def test_communication_cost_accepts_exact_encoded_chunk_sizes():
    chunks = split_into_chunks(4, 8, 4)
    cost = compute_communication_cost(
        chunks,
        missing_chunk_ids={1},
        requested_chunk_ids=set(),
        validity_metadata_bytes=20,
        chunk_payload_bytes={0: 25, 1: 37},
    )
    assert cost.initial_image_payload_bytes == 62
    assert cost.initial_lost_payload_bytes == 37
    assert cost.total_transmitted_bytes == 82


def test_communication_cost_rejects_fractional_byte_counts():
    chunks = split_into_chunks(4, 8, 4)
    with pytest.raises(ValueError, match="non-negative integer"):
        compute_communication_cost(
            chunks,
            missing_chunk_ids=set(),
            requested_chunk_ids=set(),
            validity_metadata_bytes=12.5,
        )
