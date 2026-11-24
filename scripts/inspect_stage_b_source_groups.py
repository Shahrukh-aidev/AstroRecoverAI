#!/usr/bin/env python
"""Create labelled SCI/segmentation cutouts for Stage B source-group review."""
from __future__ import annotations

from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.visualization import AsinhStretch, ImageNormalize, PercentileInterval

ROOT = Path(__file__).resolve().parents[1]
# When copied into <repo>/scripts, parents[1] resolves to the repository root.
FILENAME = "hlsp_hags_hst_acs_arp-madore0135-650_f606w_v1_drz.fits"
SCI_PATH = ROOT / "data/raw/HAGS/images" / FILENAME
SEG_PATH = ROOT / "reports/stage_b_pilot/reference_segmentation.fits"
CATALOG_PATH = ROOT / "reports/stage_b_pilot/reference_sources.ecsv"
OUT_DIR = ROOT / "reports/stage_b_pilot/source_group_review"

# Centers are chosen from the largest/brightest catalogue detections.
# (x, y, half-width, descriptive label)
REGIONS = [
    (1325, 2330, 150, "A_label769_and_nearby_components"),
    (2745, 2565, 160, "B_labels776_777_and_neighbors"),
    (650, 3390, 160, "C_labels940_941_and_neighbors"),
    (2565, 3020, 160, "D_label822_and_neighbors"),
    (2050, 3150, 210, "E_bright_cluster_852_885_856_888_887_854"),
    (1050, 3630, 170, "F_labels1080_1081_and_neighbors"),
]


def main() -> int:
    for path in (SCI_PATH, SEG_PATH, CATALOG_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Required Stage B input not found: {path}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    catalog = Table.read(CATALOG_PATH, format="ascii.ecsv")

    with fits.open(SCI_PATH, memmap=True, lazy_load_hdus=True) as hdul:
        sci = np.asarray(hdul["SCI"].data, dtype=np.float32)
        wht = np.asarray(hdul["WHT"].data, dtype=np.float32)
        valid = np.isfinite(sci) & np.isfinite(wht) & (wht > 0)
        sci_header = hdul["SCI"].header.copy()

    with fits.open(SEG_PATH, memmap=True) as hdul:
        segmentation = np.asarray(hdul[0].data)
        if segmentation.ndim != 2:
            # Fall back to the first image HDU, if the primary HDU is empty.
            image_hdus = [hdu for hdu in hdul if hdu.data is not None and hdu.data.ndim == 2]
            if not image_hdus:
                raise ValueError(f"No 2D segmentation image found in {SEG_PATH}")
            segmentation = np.asarray(image_hdus[0].data)

    if sci.shape != segmentation.shape:
        raise ValueError(
            f"SCI/segmentation shape mismatch: {sci.shape} vs {segmentation.shape}"
        )

    x_all = np.asarray(catalog["x_centroid"], dtype=float)
    y_all = np.asarray(catalog["y_centroid"], dtype=float)
    labels_all = np.asarray(catalog["label"], dtype=int)
    flux_all = np.asarray(catalog["segment_flux"], dtype=float)
    area_all = np.asarray(catalog["area"], dtype=float)
    flags_all = np.asarray(catalog["flags"], dtype=int)

    rows_for_csv: list[dict[str, object]] = []
    fig, axes = plt.subplots(2, 3, figsize=(18, 12), constrained_layout=True)
    axes_flat = axes.ravel()
    cmap = plt.get_cmap("tab20")

    height, width = sci.shape
    for panel_idx, (cx, cy, half, title) in enumerate(REGIONS):
        ax = axes_flat[panel_idx]
        x0 = max(0, int(round(cx - half)))
        x1 = min(width, int(round(cx + half)))
        y0 = max(0, int(round(cy - half)))
        y1 = min(height, int(round(cy + half)))

        image_crop = sci[y0:y1, x0:x1].copy()
        valid_crop = valid[y0:y1, x0:x1]
        image_crop[~valid_crop] = np.nan
        seg_crop = segmentation[y0:y1, x0:x1]

        finite_values = image_crop[np.isfinite(image_crop)]
        if finite_values.size < 10:
            raise ValueError(f"Insufficient valid pixels in region {title}")
        norm = ImageNormalize(
            image_crop,
            interval=PercentileInterval(99.7),
            stretch=AsinhStretch(),
            clip=True,
        )
        ax.imshow(
            image_crop,
            origin="lower",
            extent=(x0, x1, y0, y1),
            cmap="gray",
            norm=norm,
            interpolation="nearest",
        )

        inside = (
            (x_all >= x0) & (x_all < x1)
            & (y_all >= y0) & (y_all < y1)
        )
        region_indices = np.flatnonzero(inside)
        # Draw every segmentation boundary in this cutout.
        present_ids = [int(v) for v in np.unique(seg_crop) if int(v) != 0]
        for j, source_id in enumerate(present_ids):
            source_mask = seg_crop == source_id
            ax.contour(
                source_mask.astype(np.uint8),
                levels=[0.5],
                colors=[cmap(j % 20)],
                linewidths=0.7,
                origin="lower",
                extent=(x0, x1, y0, y1),
            )

        # Label up to 14 sources per panel, prioritizing the brightest segment flux.
        ranked = sorted(
            region_indices.tolist(),
            key=lambda i: float(flux_all[i]),
            reverse=True,
        )
        labelled = ranked[:14]
        for rank, i in enumerate(labelled):
            source_id = int(labels_all[i])
            color = cmap(present_ids.index(source_id) % 20) if source_id in present_ids else "yellow"
            ax.scatter([x_all[i]], [y_all[i]], s=15, marker="+", color=color, linewidths=0.9)
            ax.annotate(
                str(source_id),
                (x_all[i], y_all[i]),
                xytext=(3, 3),
                textcoords="offset points",
                fontsize=7,
                color="yellow",
                bbox={"facecolor": "black", "alpha": 0.45, "edgecolor": "none", "pad": 1},
            )

        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_title(f"{title}\n{len(region_indices)} catalogue detections", fontsize=9)
        ax.set_xlabel("Pixel X")
        ax.set_ylabel("Pixel Y")

        for i in region_indices:
            rows_for_csv.append({
                "region": title,
                "label": int(labels_all[i]),
                "x_centroid": float(x_all[i]),
                "y_centroid": float(y_all[i]),
                "area_pixels": float(area_all[i]),
                "segment_flux_electrons_per_s": float(flux_all[i]),
                "flags": int(flags_all[i]),
            })

    fig.suptitle(
        "HAGS original SCI: candidate source-group cutouts with segmentation boundaries\n"
        "Catalogue labels are component IDs, not confirmed independent astrophysical sources",
        fontsize=12,
    )
    png_path = OUT_DIR / "source_group_cutouts.png"
    fig.savefig(png_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    csv_path = OUT_DIR / "source_group_cutout_catalogue.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        fieldnames = [
            "region", "label", "x_centroid", "y_centroid", "area_pixels",
            "segment_flux_electrons_per_s", "flags",
        ]
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows_for_csv)

    print("========== STAGE B SOURCE-GROUP REVIEW ==========")
    print("SCI:", SCI_PATH)
    print("Catalogue detections:", len(catalog))
    print("Regions:", len(REGIONS))
    print("PNG:", png_path)
    print("CSV:", csv_path)
    for region in REGIONS:
        count = sum(1 for row in rows_for_csv if row["region"] == region[3])
        print(f"{region[3]}: {count} detections")
    print("Review these cutouts before freezing aperture definitions.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
