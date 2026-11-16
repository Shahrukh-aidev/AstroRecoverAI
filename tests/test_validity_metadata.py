import numpy as np
import pytest

from astrorecover.transmission.validity_metadata import (
    deserialize_validity_mask,
    serialize_validity_mask,
    validity_metadata_nbytes,
)


def test_validity_packet_round_trip_non_byte_aligned_shape():
    mask = np.array(
        [[1, 0, 1, 1, 0], [0, 1, 0, 1, 1], [1, 1, 0, 0, 1]],
        dtype=bool,
    )
    packet = serialize_validity_mask(mask, image_id="hags-field-01")
    recovered = deserialize_validity_mask(
        packet,
        expected_image_id="hags-field-01",
    )
    assert recovered.dtype == np.bool_
    assert np.array_equal(recovered, mask)
    assert validity_metadata_nbytes(mask, image_id="hags-field-01") == len(packet)


def test_validity_packet_rejects_wrong_observation_id():
    packet = serialize_validity_mask(np.ones((8, 9), dtype=bool), image_id="field-A")
    with pytest.raises(ValueError, match="image_id mismatch"):
        deserialize_validity_mask(packet, expected_image_id="field-B")


def test_validity_packet_rejects_payload_corruption():
    packet = bytearray(
        serialize_validity_mask(np.ones((8, 9), dtype=bool), image_id="field-A")
    )
    packet[-1] ^= 0x01
    with pytest.raises(ValueError, match="checksum mismatch"):
        deserialize_validity_mask(packet)


def test_validity_packet_rejects_non_binary_mask():
    with pytest.raises(ValueError, match="only 0/1"):
        serialize_validity_mask(np.array([[0.0, 0.5]]), image_id="field-A")


def test_validity_packet_rejects_empty_or_non_2d_mask():
    with pytest.raises(ValueError, match="non-empty 2D"):
        serialize_validity_mask(np.zeros((0, 4), dtype=bool), image_id="field-A")
    with pytest.raises(ValueError, match="non-empty 2D"):
        serialize_validity_mask(np.zeros((4,), dtype=bool), image_id="field-A")
