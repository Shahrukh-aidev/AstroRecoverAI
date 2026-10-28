"""Deterministic synthetic image used to smoke-test the MVP without dataset downloads."""
from __future__ import annotations
import numpy as np


def make_synthetic_image(height: int = 256, width: int = 256) -> np.ndarray:
    """Create a simple RGB test image containing gradients, rings and bright points."""
    if height < 32 or width < 32:
        raise ValueError("Synthetic image dimensions must both be at least 32")
    yy, xx = np.mgrid[0:height, 0:width]
    x = xx / max(width - 1, 1)
    y = yy / max(height - 1, 1)
    image = np.zeros((height, width, 3), dtype=np.float32)
    image[..., 0] = 20 + 50 * x
    image[..., 1] = 15 + 45 * y
    image[..., 2] = 30 + 55 * (1 - x * y)
    cx, cy = width * 0.52, height * 0.48
    radius = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    rings = (np.sin(radius * 0.22) > 0.55) & (radius < min(height, width) * 0.40)
    image[rings] += np.array([115, 110, 95], dtype=np.float32)
    stars = [(0.18, 0.20), (0.78, 0.22), (0.22, 0.75), (0.76, 0.78), (0.63, 0.50)]
    for sx, sy in stars:
        px, py = int(sx * (width - 1)), int(sy * (height - 1))
        image[max(py - 1, 0):py + 2, max(px - 1, 0):px + 2] = [250, 245, 230]
    return np.clip(image, 0, 255).astype(np.uint8)
