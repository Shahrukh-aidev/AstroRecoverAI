import numpy as np
import pytest
from astrorecover.degradation.chunk_mask import generate_missing_chunk_ids
from astrorecover.degradation.image_corruptions import add_gaussian_noise, gaussian_blur, jpeg_compress


def test_chunk_loss_is_reproducible():
    a = generate_missing_chunk_ids(64, 64, 8, 0.25, seed=10)
    b = generate_missing_chunk_ids(64, 64, 8, 0.25, seed=10)
    assert a == b
    assert len(a) == 16


def test_zero_noise_keeps_image_unchanged():
    image = np.full((16, 16, 3), 128, dtype=np.uint8)
    assert np.array_equal(add_gaussian_noise(image, 0, seed=3), image)


def test_corruption_argument_validation():
    image = np.zeros((16, 16, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        add_gaussian_noise(image, -1)
    with pytest.raises(ValueError):
        gaussian_blur(image, -1)
    with pytest.raises(ValueError):
        jpeg_compress(image, 101)
