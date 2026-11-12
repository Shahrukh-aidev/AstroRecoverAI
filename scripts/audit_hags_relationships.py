#!/usr/bin/env python3
"""Audit HAGS target metadata and pairwise WCS footprint overlaps.

Reads the validated manifest and FITS headers only. It does not modify raw
FITS files or create train/validation/test splits. Requires astropy and numpy.
"""
from __future__ import annotations

import csv
import math
from collections import Counter
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/processed/HAGS/hags_usable_manifest.csv"
IMAGE_DIR = ROOT / "data/raw/HAGS/images"
OUT_DIR = ROOT / "data/processed/HAGS"
META_OUT = OUT_DIR / "hags_field_metadata.csv"
OVERLAP_OUT = OUT_DIR / "hags_wcs_overlap_candidates.csv"


def unique_header_or_table_values(hdul, key: str) -> list[str]:
    values: set[str] = set()
    for hdu in (hdul[0], hdul["SCI"]):
        value = hdu.header.get(key)
        if value not in (None, "", "N/A"):
            values.add(str(value).strip())
    if "HDRTAB" in hdul and hdul["HDRTAB"].data is not None:
        table = hdul["HDRTAB"].data
        names = {name.upper(): name for name in table.names}
        actual = names.get(key.upper())
        if actual:
            for value in table[actual]:
                decoded = value.decode(errors="replace") if isinstance(value, bytes) else str(value)
                decoded = decoded.strip()
                if decoded and decoded not in {"N/A", "None"}:
                    values.add(decoded)
    return sorted(values)


def angular_sep_rad(ra1, dec1, ra2, dec2) -> float:
    dra = math.atan2(math.sin(ra2 - ra1), math.cos(ra2 - ra1))
    sin_d = math.sin((dec2 - dec1) / 2.0)
    sin_a = math.sin(dra / 2.0)
    h = sin_d * sin_d + math.cos(dec1) * math.cos(dec2) * sin_a * sin_a
    return 2.0 * math.asin(min(1.0, math.sqrt(max(0.0, h))))


def gnomonic(ra_deg, dec_deg, ra0_deg, dec0_deg):
    ra = np.deg2rad(np.asarray(ra_deg, dtype=float))
    dec = np.deg2rad(np.asarray(dec_deg, dtype=float))
    ra0 = math.radians(ra0_deg)
    dec0 = math.radians(dec0_deg)
    dra = np.arctan2(np.sin(ra - ra0), np.cos(ra - ra0))
    denom = (math.sin(dec0) * np.sin(dec)
             + math.cos(dec0) * np.cos(dec) * np.cos(dra))
    if np.any(denom <= 0):
        raise ValueError("Footprint is outside the tangent-plane hemisphere")
    x = np.cos(dec) * np.sin(dra) / denom
    y = (math.cos(dec0) * np.sin(dec)
         - math.sin(dec0) * np.cos(dec) * np.cos(dra)) / denom
    return np.column_stack((np.rad2deg(x), np.rad2deg(y)))


def signed_area(poly) -> float:
    if len(poly) < 3:
        return 0.0
    p = np.asarray(poly, dtype=float)
    return 0.5 * float(np.sum(p[:, 0] * np.roll(p[:, 1], -1)
                               - np.roll(p[:, 0], -1) * p[:, 1]))


def polygon_intersection(subject, clip):
    """Sutherland-Hodgman intersection for two convex polygons."""
    output = [np.asarray(p, dtype=float) for p in subject]
    clip = [np.asarray(p, dtype=float) for p in clip]
    orientation = 1.0 if signed_area(clip) >= 0 else -1.0
    eps = 1e-11

    for i in range(len(clip)):
        a, b = clip[i], clip[(i + 1) % len(clip)]
        edge = b - a
        input_list = output
        output = []
        if not input_list:
            break

        def inside(p):
            rel = p - a
            cross = edge[0] * rel[1] - edge[1] * rel[0]
            return orientation * cross >= -eps

        def intersection(s, e):
            direction = e - s
            denom = direction[0] * edge[1] - direction[1] * edge[0]
            if abs(denom) < 1e-15:
                return e
            delta = a - s
            t = (delta[0] * edge[1] - delta[1] * edge[0]) / denom
            return s + t * direction

        previous = input_list[-1]
        previous_inside = inside(previous)
        for current in input_list:
            current_inside = inside(current)
            if current_inside:
                if not previous_inside:
                    output.append(intersection(previous, current))
                output.append(current)
            elif previous_inside:
                output.append(intersection(previous, current))
            previous, previous_inside = current, current_inside
    return output


def main():
    if not MANIFEST.is_file():
        raise FileNotFoundError(f"Validated manifest not found: {MANIFEST}")

    with MANIFEST.open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r.get("status", "").upper() == "VALID"]

    fields = []
    wcs_failures = []
    print(f"Reading WCS/header metadata for {len(rows)} valid FITS images...")

    for index, row in enumerate(rows, start=1):
        path = IMAGE_DIR / row["filename"]
        try:
            with fits.open(path, memmap=True, mode="readonly") as hdul:
                sci = hdul["SCI"]
                ny, nx = sci.data.shape
                wcs = WCS(sci.header).celestial
                if not wcs.has_celestial:
                    raise ValueError("SCI extension has no celestial WCS")

                px = [0, nx - 1, nx - 1, 0]
                py = [0, 0, ny - 1, ny - 1]
                corners = wcs.pixel_to_world(px, py)
                center = wcs.pixel_to_world((nx - 1) / 2, (ny - 1) / 2)
                corner_ra = np.asarray(corners.ra.deg, dtype=float)
                corner_dec = np.asarray(corners.dec.deg, dtype=float)
                ra_c = math.radians(float(center.ra.deg))
                dec_c = math.radians(float(center.dec.deg))
                radius = max(
                    angular_sep_rad(ra_c, dec_c, math.radians(float(ra)), math.radians(float(dec)))
                    for ra, dec in zip(corner_ra, corner_dec)
                )

                f1 = unique_header_or_table_values(hdul, "FILTER1")
                f2 = unique_header_or_table_values(hdul, "FILTER2")
                targ = (hdul[0].header.get("TARGNAME")
                        or sci.header.get("TARGNAME") or row.get("target", ""))
                fields.append({
                    "filename": row["filename"],
                    "target": str(targ).strip().upper(),
                    "instrument": hdul[0].header.get("INSTRUME", sci.header.get("INSTRUME", "")),
                    "detector": hdul[0].header.get("DETECTOR", sci.header.get("DETECTOR", "")),
                    "filter1": ";".join(f1),
                    "filter2": ";".join(f2),
                    "proposid": hdul[0].header.get("PROPOSID", sci.header.get("PROPOSID", "")),
                    "date_obs": hdul[0].header.get("DATE-OBS", sci.header.get("DATE-OBS", "")),
                    "ra_center_deg": float(center.ra.deg),
                    "dec_center_deg": float(center.dec.deg),
                    "shape": f"{ny}x{nx}",
                    "_ra": corner_ra,
                    "_dec": corner_dec,
                    "_center_ra": ra_c,
                    "_center_dec": dec_c,
                    "_radius": radius,
                })
        except Exception as exc:
            wcs_failures.append({"filename": row["filename"], "error": f"{type(exc).__name__}: {exc}"})
        if index % 20 == 0 or index == len(rows):
            print(f"  Processed {index}/{len(rows)}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta_fields = [
        "filename", "target", "instrument", "detector", "filter1", "filter2",
        "proposid", "date_obs", "ra_center_deg", "dec_center_deg", "shape",
    ]
    with META_OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=meta_fields)
        writer.writeheader()
        for item in fields:
            writer.writerow({k: item[k] for k in meta_fields})

    overlaps = []
    for i, first in enumerate(fields):
        for second in fields[i + 1:]:
            center_sep = angular_sep_rad(
                first["_center_ra"], first["_center_dec"],
                second["_center_ra"], second["_center_dec"],
            )
            if center_sep > first["_radius"] + second["_radius"] + math.radians(2 / 3600):
                continue

            ra0 = math.degrees(math.atan2(
                math.sin(first["_center_ra"]) + math.sin(second["_center_ra"]),
                math.cos(first["_center_ra"]) + math.cos(second["_center_ra"]),
            ))
            dec0 = (first["_center_dec"] + second["_center_dec"]) / 2.0
            try:
                p1 = gnomonic(first["_ra"], first["_dec"], ra0, math.degrees(dec0))
                p2 = gnomonic(second["_ra"], second["_dec"], ra0, math.degrees(dec0))
                intersection = polygon_intersection(p1, p2)
                area = abs(signed_area(intersection)) * (3600.0 ** 2)
                smaller = min(abs(signed_area(p1)), abs(signed_area(p2))) * (3600.0 ** 2)
                fraction = area / smaller if smaller > 0 else 0.0
                if area > 1.0:
                    overlaps.append({
                        "filename_1": first["filename"],
                        "target_1": first["target"],
                        "filename_2": second["filename"],
                        "target_2": second["target"],
                        "center_separation_arcmin": center_sep * 180.0 / math.pi * 60.0,
                        "overlap_area_arcsec2": area,
                        "fraction_of_smaller_footprint_pct": fraction * 100.0,
                    })
            except Exception as exc:
                overlaps.append({
                    "filename_1": first["filename"], "target_1": first["target"],
                    "filename_2": second["filename"], "target_2": second["target"],
                    "center_separation_arcmin": center_sep * 180.0 / math.pi * 60.0,
                    "overlap_area_arcsec2": "GEOMETRY_ERROR",
                    "fraction_of_smaller_footprint_pct": f"{type(exc).__name__}: {exc}",
                })

    overlap_fields = [
        "filename_1", "target_1", "filename_2", "target_2",
        "center_separation_arcmin", "overlap_area_arcsec2",
        "fraction_of_smaller_footprint_pct",
    ]
    overlaps.sort(key=lambda r: float(r["overlap_area_arcsec2"])
                  if isinstance(r["overlap_area_arcsec2"], (int, float)) else -1,
                  reverse=True)
    with OVERLAP_OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=overlap_fields)
        writer.writeheader()
        writer.writerows(overlaps)

    print("\n=== HAGS FIELD RELATIONSHIP AUDIT ===")
    print("Valid images:", len(rows))
    print("Images with usable celestial WCS:", len(fields))
    print("WCS failures:", len(wcs_failures))
    print("Images with FILTER1 metadata:", sum(bool(x["filter1"]) for x in fields))
    print("Images with FILTER2 metadata:", sum(bool(x["filter2"]) for x in fields))
    print("FILTER1 values:", dict(Counter(v for x in fields for v in x["filter1"].split(";") if v)))
    print("FILTER2 values:", dict(Counter(v for x in fields for v in x["filter2"].split(";") if v)))
    print("WCS footprint overlap candidates:", len(overlaps))
    for item in overlaps[:30]:
        print(
            f"  {item['target_1']} <-> {item['target_2']} | "
            f"centers={item['center_separation_arcmin']:.3f} arcmin | "
            f"overlap={item['overlap_area_arcsec2']} arcsec^2 | "
            f"smaller-footprint={item['fraction_of_smaller_footprint_pct']}%"
        )
    if wcs_failures:
        print("\nWCS failures (first 20):")
        for item in wcs_failures[:20]:
            print(f"  {item['filename']}: {item['error']}")
    print("\nMetadata report:", META_OUT.relative_to(ROOT))
    print("Overlap report:", OVERLAP_OUT.relative_to(ROOT))
    print("No original FITS files or split files were modified.")


if __name__ == "__main__":
    main()
