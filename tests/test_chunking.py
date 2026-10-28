import numpy as np
import pytest
from astrorecover.transmission.chunks import (
    split_into_chunks, assemble_received_image, restore_requested_chunks,
)


def test_zero_loss_reproduces_original_exactly():
    image = np.arange(17 * 19 * 3, dtype=np.uint8).reshape(17, 19, 3)
    chunks = split_into_chunks(17, 19, tile_size=8)
    received, mask = assemble_received_image(image, chunks, set())
    assert np.array_equal(received, image)
    assert not mask.any()


def test_all_missing_retransmitted_reproduces_original():
    image = np.arange(23 * 21 * 3, dtype=np.uint8).reshape(23, 21, 3)
    chunks = split_into_chunks(23, 21, tile_size=8)
    missing = {chunk.index for chunk in chunks}
    received, mask = assemble_received_image(image, chunks, missing)
    assert mask.all()
    recovered = restore_requested_chunks(received, image, chunks, missing)
    assert np.array_equal(recovered, image)


def test_unknown_chunk_is_rejected():
    image = np.zeros((10, 10, 3), dtype=np.uint8)
    chunks = split_into_chunks(10, 10, 4)
    with pytest.raises(ValueError):
        assemble_received_image(image, chunks, {999})


def test_invalid_tile_size_is_rejected():
    with pytest.raises(ValueError):
        split_into_chunks(10, 10, 0)
