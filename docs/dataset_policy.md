# Dataset policy

## Data sources

- **RealBlur**: use for paired real-world deblurring experiments only after reading the source terms and confirming the downloaded split and file layout. It is not an astronomy dataset and does not cover every proposed degradation type.
- **Synthetic pairs**: create reproducible blur, noise, compression and missing-chunk variants from clean references. Store generation parameters and random seeds.
- **Hubble / MAST**: select appropriate public science products for scientific-domain validation. Preserve raw FITS arrays and headers. Record instrument, filter, processing/calibration level, observation identifiers and archive URL when available.

## Split rules

1. Split by original source image or observation before generating patches and corruptions.
2. Never place crops of one original image in more than one split.
3. Use the validation split for model selection and threshold tuning.
4. Do not inspect test metrics to tune the system.
5. Fix and document seeds for repeatability; report variability when feasible.

## Storage and licensing

- Do not upload full datasets to GitHub.
- Keep unmodified downloaded data under `data/raw/` and derived data under `data/processed/`.
- Add a source manifest with URL, access date, license/terms, checksum if practical, preprocessing code version and split IDs.
- Do not redistribute data unless the source terms explicitly allow it.

## FITS handling checklist

- Read header and HDU metadata before choosing an array.
- Confirm the science array units, shape, dtype, scaling and calibration status.
- Do not treat a display-stretched or exported 8-bit PNG as the original scientific measurement.
- Record any masking, background subtraction, normalization or clipping operation.
- Do not compare unrelated Hubble observations as if one were pixel-perfect ground truth for the other.
