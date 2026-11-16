import numpy as np

from astrorecover.recovery.validity_aware_assembly import (
    assemble_validity_aware_reconstruction,
)


def test_assembly_preserves_received_pixels_fills_only_missing_valid_and_keeps_invalid():
    received = np.array([[1.0, 0.0], [0.0, 4.0]], dtype=np.float32)
    prediction = np.array([[10.0, 20.0], [30.0, 40.0]], dtype=np.float32)
    received_mask = np.array([[1, 0], [0, 1]], dtype=bool)
    valid_mask = np.array([[1, 1], [0, 1]], dtype=bool)

    result, output_valid = assemble_validity_aware_reconstruction(
        received,
        prediction,
        received_mask,
        valid_mask,
    )

    assert result[0, 0] == 1.0  # preserve actual received value
    assert result[0, 1] == 20.0  # fill missing but valid pixel
    assert np.isnan(result[1, 0])  # never invent an invalid pixel
    assert result[1, 1] == 4.0
    assert np.array_equal(output_valid, valid_mask)
