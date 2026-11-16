"""Receiver-side assembly that never fills originally invalid pixels."""
from __future__ import annotations

import numpy as np


def _binary_mask(mask: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(mask)
    if array.ndim != 2:
        raise ValueError(f"{name} must be a 2D mask")
    if array.dtype != np.bool_:
        try:
            if not np.isfinite(array).all() or not np.isin(array, (0, 1)).all():
                raise ValueError(f"{name} must contain only 0/1 values")
        except TypeError as exc:
            raise ValueError(f"{name} must contain only 0/1 values") from exc
    return array.astype(np.bool_, copy=False)


def assemble_validity_aware_reconstruction(
    received_image: np.ndarray,
    prediction: np.ndarray,
    received_mask: np.ndarray,
    valid_mask: np.ndarray,
    *,
    invalid_fill_value: float = np.nan,
) -> tuple[np.ndarray, np.ndarray]:
    """Preserve received valid samples, fill missing valid samples, mark invalid.

    Returns ``(science_image, output_valid_mask)``. The output science array
    contains original received values wherever ``valid & received``; model
    predictions only wherever ``valid & ~received``; and ``invalid_fill_value``
    wherever the original observation was invalid. The validity mask is
    returned separately and must be preserved in any saved product.
    """
    received = np.asarray(received_image)
    predicted = np.asarray(prediction)
    if received.ndim != 2 or predicted.ndim != 2:
        raise ValueError("received_image and prediction must be 2D arrays")
    if received.shape != predicted.shape:
        raise ValueError("received_image and prediction shapes must match")

    received_bits = _binary_mask(received_mask, "received_mask")
    valid_bits = _binary_mask(valid_mask, "valid_mask")
    if received_bits.shape != received.shape or valid_bits.shape != received.shape:
        raise ValueError("image and mask shapes must match")

    dtype = np.result_type(received.dtype, predicted.dtype, np.float32)
    output = np.full(received.shape, invalid_fill_value, dtype=dtype)
    keep_original = valid_bits & received_bits
    fill_missing = valid_bits & ~received_bits

    output[keep_original] = received[keep_original]
    output[fill_missing] = predicted[fill_missing]

    return output, valid_bits.copy()
