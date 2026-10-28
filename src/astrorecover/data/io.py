"""Image readers. Preserve scientific FITS arrays when working with astronomy data."""
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def load_image(path: str | Path) -> np.ndarray:
    """Load a conventional image as an HxWxC uint8 RGB array."""
    image_path = Path(path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")
    with Image.open(image_path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8).copy()


def save_image(array: np.ndarray, path: str | Path) -> None:
    """Save an HxW or HxWxC array as a display image, with explicit clipping."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image = np.asarray(array)
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    if image.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D image array, got shape {image.shape}.")
    Image.fromarray(image).save(output_path)


def load_fits(path: str | Path, hdu: int = 0) -> tuple[np.ndarray, Any]:
    """Load an astronomy FITS HDU as a numeric array and return its header.

    Astropy is optional. This returns the stored/scaled numeric array; it does not
    perform scientific calibration or a display stretch.
    """
    try:
        from astropy.io import fits
    except ImportError as exc:  # pragma: no cover - depends on optional dependency
        raise ImportError("FITS loading requires Astropy. Install with: pip install '.[astro]'") from exc

    fits_path = Path(path)
    if not fits_path.is_file():
        raise FileNotFoundError(f"FITS file not found: {fits_path}")
    with fits.open(fits_path, memmap=False) as hdus:
        if hdu >= len(hdus):
            raise ValueError(f"HDU index {hdu} is out of range; file has {len(hdus)} HDUs.")
        data = hdus[hdu].data
        header = hdus[hdu].header.copy()
        if data is None:
            raise ValueError(f"HDU {hdu} contains no data array.")
        return np.asarray(data).copy(), header
