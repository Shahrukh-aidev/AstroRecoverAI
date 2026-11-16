import pytest

from astrorecover.degradation.chunk_mask import build_received_pixel_mask
from astrorecover.transmission.chunks import split_into_chunks


def test_received_mask_is_built_from_received_chunk_ids():
    chunks = split_into_chunks(4, 8, 4)
    received = build_received_pixel_mask((4, 8), chunks, {1})
    assert not received[:, :4].any()
    assert received[:, 4:].all()


def test_received_mask_rejects_unknown_chunk_ids():
    chunks = split_into_chunks(4, 8, 4)
    with pytest.raises(ValueError, match="Unknown received"):
        build_received_pixel_mask((4, 8), chunks, {99})
