#!/usr/bin/env python
"""Build a frozen, original-image source catalogue for AstroRecoverAI Stage B.

This first-stage script detects sources only on the original HAGS SCI image.
It does not inspect model outputs, tune model checkpoints, or measure recovered
photometry.  The resulting ECSV catalogue and segmentation map are the fixed
reference positions/labels for subsequent paired photometry measurements.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.convolution import Gaussian2DKernel, convolve
from astropy.io import fits
from astropy.stats import SigmaClip
from astropy.visualization import AsinhStretch, ImageNormalize, PercentileInterval
from astropy.wcs import WCS
from photutils import __version__ as photutils_version
from photutils.background import Background2D, MedianBackground
from photutils.segmentation import SourceCatalog, SourceFinder

ROOT = Path(__file__).resolve().parents[1]
FILENAME = (
    "hlsp_hags_hst_acs_arp-madore0135-650_f606w_v1_drz.fits"
)
SOURCE_PATH = ROOT / "data" / "raw" / "HAGS" / "images" / FILENAME
OUTPUT_DIR = ROOT / "reports" / "stage_b_pilot"

# Detection settings are predeclared and saved in the run metadata.
BACKGROUND_BOX = (64, 64)
BACKGROUND_FILTER = (3, 3)
BACKGROUND_EXCLUDE_PERCENTILE = 30.0
SIGMA_CLIP = 3.0
SIGMA_CLIP_MAXITERS = 10
GAUSSIAN_SIGMA_PIX = 1.0
GAUSSIAN_SIZE = 5
DETECTION_THRESHOLD_SIGMA = 3.0
MIN_CONNECTED_PIXELS = 10
DEBLEND_N_LEVELS = 32
DEBLEND_CONTRAST = 0.001


def main() -> int:
    if not SOURCE_PATH.is_file():
        raise FileNotFoundError(f"Original HAGS FITS not found: {SOURCE_PATH}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("========== ASTRORECOVERAI STAGE B: REFERENCE SOURCE CATALOG ==========")
    print(f"Python: {sys.version.split()[0]}")
    print(f"Photutils: {photutils_version}")
    print(f"Input: {SOURCE_PATH}")

    with fits.open(SOURCE_PATH, memmap=True, lazy_load_hdus=True) as hdul:
        if "SCI" not in hdul or "WHT" not in hdul:
            raise ValueError("HAGS FITS must contain SCI and WHT extensions")
        sci_hdu = hdul["SCI"]
        wht_hdu = hdul["WHT"]
        if sci_hdu.data is None or wht_hdu.data is None:
            raise ValueError("SCI or WHT extension has no data")
        if sci_hdu.data.ndim != 2 or sci_hdu.data.shape != wht_hdu.data.shape:
            raise ValueError("SCI/WHT must be aligned 2D arrays")

        sci_header = sci_hdu.header.copy()
        primary_header = hdul[0].header.copy()
        sci = np.array(sci_hdu.data, dtype=np.float32, copy=True)
        wht = np.array(wht_hdu.data, dtype=np.float32, copy=True)

    if str(sci_header.get("BUNIT", "")).strip().upper() != "ELECTRONS/S":
        raise ValueError(
            f"Unexpected SCI BUNIT: {sci_header.get('BUNIT')!r}; expected ELECTRONS/S"
        )

    valid = np.isfinite(sci) & np.isfinite(wht) & (wht > 0)
    mask = ~valid
    if not valid.any():
        raise ValueError("No valid SCI/WHT pixels are available")

    shape = tuple(map(int, sci.shape))
    valid_fraction = float(valid.mean())
    print(f"Image shape: {shape}")
    print(f"Valid pixels: {int(valid.sum()):,} ({valid_fraction:.4%})")
    print(f"Masked pixels: {int(mask.sum()):,}")

    # WHT is used here only to derive the project's established valid-pixel mask.
    # Its statistical weighting convention is not assumed for photometric errors.
    finite_wht = wht[np.isfinite(wht)]
    wht_stats = {
        "minimum_finite": float(np.min(finite_wht)),
        "median_finite": float(np.median(finite_wht)),
        "maximum_finite": float(np.max(finite_wht)),
        "positive_pixel_count": int(np.count_nonzero(wht > 0)),
    }

    print("\n========== BACKGROUND ESTIMATION ==========")
    sigma_clip = SigmaClip(sigma=SIGMA_CLIP, maxiters=SIGMA_CLIP_MAXITERS)
    background_model = Background2D(
        sci,
        box_size=BACKGROUND_BOX,
        filter_size=BACKGROUND_FILTER,
        mask=mask,
        sigma_clip=sigma_clip,
        bkg_estimator=MedianBackground(),
        exclude_percentile=BACKGROUND_EXCLUDE_PERCENTILE,
    )
    background = np.asarray(background_model.background, dtype=np.float32)
    background_rms = np.asarray(background_model.background_rms, dtype=np.float32)
    if background.shape != sci.shape or background_rms.shape != sci.shape:
        raise RuntimeError("Background2D returned arrays with unexpected dimensions")
    if not np.isfinite(background[valid]).all():
        raise FloatingPointError("Non-finite background on valid pixels")
    if not np.isfinite(background_rms[valid]).all():
        raise FloatingPointError("Non-finite background RMS on valid pixels")

    residual = (sci - background).astype(np.float32, copy=False)
    residual[mask] = np.nan
    median_bkg = float(np.nanmedian(background[valid]))
    median_rms = float(np.nanmedian(background_rms[valid]))
    print(f"Median estimated background: {median_bkg:.8g} electrons/s/pixel")
    print(f"Median background RMS: {median_rms:.8g} electrons/s/pixel")

    print("\n========== SOURCE DETECTION ==========")
    kernel = Gaussian2DKernel(
        x_stddev=GAUSSIAN_SIGMA_PIX,
        y_stddev=GAUSSIAN_SIGMA_PIX,
        x_size=GAUSSIAN_SIZE,
        y_size=GAUSSIAN_SIZE,
    )
    convolved = convolve(
        residual,
        kernel,
        boundary="extend",
        nan_treatment="interpolate",
        mask=mask,
        preserve_nan=True,
    ).astype(np.float32, copy=False)

    threshold = DETECTION_THRESHOLD_SIGMA * background_rms
    finder = SourceFinder(
        n_pixels=MIN_CONNECTED_PIXELS,
        deblend=True,
        n_levels=DEBLEND_N_LEVELS,
        contrast=DEBLEND_CONTRAST,
        progress_bar=True,
    )
    segmentation = finder(convolved, threshold, mask=mask)
    if segmentation is None:
        raise RuntimeError(
            "No sources detected. Do not continue to photometry; review the "
            "background and detection settings first."
        )

    catalog = SourceCatalog(
        residual,
        segmentation,
        convolved_data=convolved,
        mask=mask,
        background=background,
        wcs=WCS(sci_header),
        n_threads=4,
    )
    table = catalog.to_table()
    if len(table) == 0:
        raise RuntimeError("SourceCatalog returned an empty catalogue")

    catalog_path = OUTPUT_DIR / "reference_sources.ecsv"
    table.write(catalog_path, format="ascii.ecsv", overwrite=True)

    # Save the segmentation labels with the SCI celestial WCS, independently of
    # the original FITS product. This is a derived reference artifact.
    seg_header = WCS(sci_header).to_header(relax=True)
    seg_header["BUNIT"] = "LABEL"
    seg_header["ORIGFILE"] = FILENAME
    seg_header["DETECT"] = "ORIGINAL SCI ONLY"
    seg_path = OUTPUT_DIR / "reference_segmentation.fits"
    fits.PrimaryHDU(
        data=np.asarray(segmentation.data, dtype=np.int32),
        header=seg_header,
    ).writeto(seg_path, overwrite=True, checksum=True)

    # Full-field overview with the frozen original-image detections.
    stride = 4
    display = residual[::stride, ::stride]
    norm = ImageNormalize(
        display,
        interval=PercentileInterval(99.7),
        stretch=AsinhStretch(),
    )
    fig, ax = plt.subplots(figsize=(13, 11), constrained_layout=True)
    ax.imshow(display, origin="lower", cmap="gray", norm=norm)
    x = np.asarray(catalog.xcentroid, dtype=np.float64) / stride
    y = np.asarray(catalog.ycentroid, dtype=np.float64) / stride
    finite_centroids = np.isfinite(x) & np.isfinite(y)
    ax.scatter(
        x[finite_centroids],
        y[finite_centroids],
        s=3,
        facecolors="none",
        edgecolors="cyan",
        linewidths=0.35,
    )
    ax.set_title(
        f"HAGS original SCI: frozen source detections ({len(table)} sources)\n"
        f"{FILENAME} | detection threshold={DETECTION_THRESHOLD_SIGMA:g} x local RMS"
    )
    ax.set_xlabel(f"Pixel X (overview sampled every {stride} pixels)")
    ax.set_ylabel(f"Pixel Y (overview sampled every {stride} pixels)")
    preview_path = OUTPUT_DIR / "reference_detection_overview.png"
    fig.savefig(preview_path, dpi=160)
    plt.close(fig)

    photsys = {
        "bunit": sci_header.get("BUNIT"),
        "photflam": sci_header.get("PHOTFLAM"),
        "photplam_angstrom": sci_header.get("PHOTPLAM"),
        "photzpt": sci_header.get("PHOTZPT"),
        "photmode": sci_header.get("PHOTMODE"),
        "exptime_seconds": primary_header.get("EXPTIME", sci_header.get("EXPTIME")),
    }

    # Approximate local pixel scale from the determinant of the CD matrix.
    pixel_scale_arcsec = None
    cd_keys = ("CD1_1", "CD1_2", "CD2_1", "CD2_2")
    if all(key in sci_header for key in cd_keys):
        cd11, cd12, cd21, cd22 = (float(sci_header[key]) for key in cd_keys)
        pixel_scale_arcsec = float(
            np.sqrt(abs(cd11 * cd22 - cd12 * cd21)) * 3600.0
        )

    metadata: dict[str, Any] = {
        "observation": FILENAME,
        "detection_image": "original SCI only",
        "shape_yx": list(shape),
        "valid_pixel_rule": "finite(SCI) & finite(WHT) & (WHT > 0)",
        "valid_pixel_count": int(valid.sum()),
        "valid_pixel_fraction": valid_fraction,
        "wht_statistics": wht_stats,
        "wht_semantics_note": (
            "WHT used only for the established validity mask. Its weight convention "
            "has not been asserted or used to calculate photometric uncertainties."
        ),
        "background": {
            "estimator": "Background2D + MedianBackground",
            "box_size_yx": list(BACKGROUND_BOX),
            "filter_size_yx": list(BACKGROUND_FILTER),
            "sigma_clip_sigma": SIGMA_CLIP,
            "sigma_clip_maxiters": SIGMA_CLIP_MAXITERS,
            "exclude_percentile": BACKGROUND_EXCLUDE_PERCENTILE,
            "median_background_electrons_per_s_per_pixel": median_bkg,
            "median_background_rms_electrons_per_s_per_pixel": median_rms,
        },
        "detection": {
            "method": "Photutils SourceFinder on Gaussian-smoothed background-subtracted SCI",
            "photutils_version": photutils_version,
            "gaussian_sigma_pixels": GAUSSIAN_SIGMA_PIX,
            "gaussian_kernel_size": GAUSSIAN_SIZE,
            "threshold_multiple_of_local_background_rms": DETECTION_THRESHOLD_SIGMA,
            "minimum_connected_pixels": MIN_CONNECTED_PIXELS,
            "deblend": True,
            "deblend_n_levels": DEBLEND_N_LEVELS,
            "deblend_contrast": DEBLEND_CONTRAST,
            "source_count": int(len(table)),
        },
        "photometric_metadata": photsys,
        "approximate_pixel_scale_arcsec": pixel_scale_arcsec,
        "outputs": {
            "catalogue": str(catalog_path.relative_to(ROOT)),
            "segmentation": str(seg_path.relative_to(ROOT)),
            "overview": str(preview_path.relative_to(ROOT)),
        },
        "interpretation": (
            "This is a pilot reference detection catalogue, not yet the final "
            "scientific photometry result. Detection settings must be inspected "
            "and frozen before applying the same protocol to the other 24 observations."
        ),
    }
    metadata_path = OUTPUT_DIR / "detection_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\n========== REFERENCE CATALOG COMPLETE ==========")
    print(f"Detected sources: {len(table):,}")
    print(f"Catalogue: {catalog_path}")
    print(f"Segmentation: {seg_path}")
    print(f"Overview: {preview_path}")
    print(f"Metadata: {metadata_path}")
    print("Next: inspect the overview and catalogue before freezing the protocol.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
