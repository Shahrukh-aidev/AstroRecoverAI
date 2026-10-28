"""On-the-fly synthetic corruption dataset for supervised restoration.

Provide directories containing only clean/reference images. Keep train and validation
source images in separate directories, split by original source before generating crops.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from astrorecover.degradation.image_corruptions import (
    add_gaussian_noise,
    gaussian_blur,
    jpeg_compress,
)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def list_images(directory: str | Path) -> list[Path]:
    """Recursively list image files under a directory in a stable order."""
    folder = Path(directory)
    if not folder.is_dir():
        raise NotADirectoryError(f"Image directory not found: {folder}")
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


class SyntheticRestorationDataset(Dataset):
    """Build deterministic degraded/clean tensor pairs from clean reference images."""

    def __init__(self, image_paths: list[str | Path], patch_size: int = 128,
                 samples_per_image: int = 8, seed: int = 42) -> None:
        if not image_paths:
            raise ValueError("image_paths must contain at least one clean image")
        if patch_size < 16:
            raise ValueError("patch_size must be at least 16")
        if samples_per_image < 1:
            raise ValueError("samples_per_image must be at least 1")
        self.image_paths = [Path(p) for p in image_paths]
        absent = [str(p) for p in self.image_paths if not p.is_file()]
        if absent:
            raise FileNotFoundError(f"Dataset image(s) not found: {absent[:3]}")
        self.patch_size = patch_size
        self.samples_per_image = samples_per_image
        self.seed = seed

    def __len__(self) -> int:
        return len(self.image_paths) * self.samples_per_image

    @staticmethod
    def _to_tensor(image: np.ndarray) -> torch.Tensor:
        # HWC uint8 -> CHW float32 in [0, 1]
        return torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).float() / 255.0

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        if index < 0 or index >= len(self):
            raise IndexError(index)
        image_path = self.image_paths[index % len(self.image_paths)]
        rng = np.random.default_rng(self.seed + index)
        with Image.open(image_path) as handle:
            clean = np.asarray(handle.convert("RGB"), dtype=np.uint8).copy()
        height, width = clean.shape[:2]
        # Resize only if necessary so all batches have fixed tensor dimensions.
        if height < self.patch_size or width < self.patch_size:
            scale = max(self.patch_size / height, self.patch_size / width)
            new_size = (max(self.patch_size, round(width * scale)),
                        max(self.patch_size, round(height * scale)))
            clean = np.asarray(Image.fromarray(clean).resize(new_size, Image.Resampling.BICUBIC))
            height, width = clean.shape[:2]
        y0 = int(rng.integers(0, height - self.patch_size + 1))
        x0 = int(rng.integers(0, width - self.patch_size + 1))
        clean = clean[y0:y0 + self.patch_size, x0:x0 + self.patch_size].copy()

        kind = str(rng.choice(["noise", "blur", "jpeg", "combined"]))
        if kind == "noise":
            degraded = add_gaussian_noise(clean, sigma=float(rng.choice([5, 10, 20])), seed=self.seed + index)
        elif kind == "blur":
            degraded = gaussian_blur(clean, radius=float(rng.choice([0.6, 1.0, 1.6])))
        elif kind == "jpeg":
            degraded = jpeg_compress(clean, quality=int(rng.choice([20, 40, 60])))
        else:
            degraded = gaussian_blur(clean, radius=0.8)
            degraded = add_gaussian_noise(degraded, sigma=8.0, seed=self.seed + index)
        return self._to_tensor(degraded), self._to_tensor(clean)
