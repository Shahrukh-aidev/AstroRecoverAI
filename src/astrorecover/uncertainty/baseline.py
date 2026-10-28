"""Baseline uncertainty representations; these are not calibrated probabilities."""
import numpy as np


def missing_region_indicator(missing_pixel_mask: np.ndarray) -> np.ndarray:
    """Return a float map of 1 for unobserved pixels and 0 for observed pixels.

    This only indicates missing observation. It is not a model uncertainty estimate and
    cannot distinguish easy from difficult missing regions. Use it as a transparent baseline.
    """
    return np.asarray(missing_pixel_mask, dtype=np.float32)
