"""Image quality metric helpers with explicit data-range handling."""
from __future__ import annotations
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def _validate_pair(reference: np.ndarray, prediction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ref = np.asarray(reference)
    pred = np.asarray(prediction)
    if ref.shape != pred.shape:
        raise ValueError(f"Image shapes must match: {ref.shape} != {pred.shape}")
    if ref.size == 0:
        raise ValueError("Images must not be empty")
    return ref, pred


def psnr(reference: np.ndarray, prediction: np.ndarray, data_range: float = 255.0) -> float:
    """Compute PSNR; only meaningful when reference and prediction are aligned."""
    ref, pred = _validate_pair(reference, prediction)
    if data_range <= 0:
        raise ValueError("data_range must be positive")
    return float(peak_signal_noise_ratio(ref, pred, data_range=data_range))


def ssim(reference: np.ndarray, prediction: np.ndarray, data_range: float = 255.0) -> float:
    """Compute SSIM for an aligned 2D or HxWxC image."""
    ref, pred = _validate_pair(reference, prediction)
    if data_range <= 0:
        raise ValueError("data_range must be positive")
    kwargs = {"data_range": data_range}
    if ref.ndim == 3:
        kwargs["channel_axis"] = -1
    return float(structural_similarity(ref, pred, **kwargs))
