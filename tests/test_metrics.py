import numpy as np
import pytest
from astrorecover.metrics.image_metrics import psnr, ssim


def test_perfect_match_has_infinite_psnr_and_unit_ssim():
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    assert np.isinf(psnr(image, image))
    assert ssim(image, image) == pytest.approx(1.0)


def test_metric_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        psnr(np.zeros((10, 10)), np.zeros((8, 8)))
