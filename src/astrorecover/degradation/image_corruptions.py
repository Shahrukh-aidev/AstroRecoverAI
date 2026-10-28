"""Simple, reproducible corruptions for synthetic paired-data experiments."""
from __future__ import annotations

import io
import numpy as np
from PIL import Image, ImageFilter


def add_gaussian_noise(image: np.ndarray, sigma: float, seed: int = 42) -> np.ndarray:
    """Add zero-mean Gaussian noise to a uint8 image and clip back to uint8."""
    if sigma < 0:
        raise ValueError("sigma must be non-negative")
    source = np.asarray(image, dtype=np.float32)
    noise = np.random.default_rng(seed).normal(0.0, sigma, source.shape)
    return np.clip(source + noise, 0, 255).astype(np.uint8)


def gaussian_blur(image: np.ndarray, radius: float) -> np.ndarray:
    """Apply Gaussian blur with Pillow; radius is the blur radius in pixels."""
    if radius < 0:
        raise ValueError("radius must be non-negative")
    return np.asarray(Image.fromarray(np.asarray(image, dtype=np.uint8)).filter(
        ImageFilter.GaussianBlur(radius=radius)))


def jpeg_compress(image: np.ndarray, quality: int = 40) -> np.ndarray:
    """Round-trip an RGB image through JPEG in memory at a chosen quality."""
    if not 1 <= quality <= 100:
        raise ValueError("quality must be between 1 and 100")
    buffer = io.BytesIO()
    Image.fromarray(np.asarray(image, dtype=np.uint8)).convert("RGB").save(
        buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    with Image.open(buffer) as decoded:
        return np.asarray(decoded.convert("RGB"), dtype=np.uint8).copy()
