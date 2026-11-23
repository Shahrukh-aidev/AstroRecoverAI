# AstroRecoverAI dataset policy

## 1. Current scientific dataset

The current primary experiment uses selected Hubble Arp Galaxy Survey (HAGS), observed with the Hubble Space Telescope Advanced Camera for Surveys/Wide Field Camera (ACS/WFC) in F606W. The HAGS release describes an atlas of 216 F606W images; this project uses a selected subset of 164 observations for the current HAGS-v2 experiment.

The frozen observation-level split is:

| Split | Observations |
|---|---:|
| Train | 115 |
| Validation | 24 |
| Test | 25 |

Split files are retained in `data/splits/` and versioned metadata under `reports/dataset_versions/`. The selected observation list and split membership must be treated as experiment inputs, not regenerated casually during model development.

## 2. FITS handling

FITS files are scientific data products, not simply display images. Preserve original arrays and headers. Inspect HDU names, shapes, data types, scaling, units, WCS and calibration/product metadata before processing.

The current HAGS workflow uses:

- `SCI`: science image values used as the reconstruction target.
- `WHT`: weight image used in the original-validity rule.
- `CTX`: context information where present; it is not used as a substitute for SCI or WHT.

Do not treat a stretched PNG, screenshot or 8-bit export as the original science measurement.

## 3. Original-validity rule

For the current experiment, a pixel is originally valid only when:

\[
V=\operatorname{finite}(SCI)\land\operatorname{finite}(WHT)\land(WHT>0).
\]

This is the project's declared operational validity rule for this dataset/configuration. It should not be generalized automatically to every instrument, filter, data product or science use case. Review instrument- and product-specific quality flags before extending to other datasets.

An originally invalid pixel is not a transmission loss. The system must not ask the restoration model to infer an invalid sky measurement as if it were a missing but valid SCI value.

## 4. Normalization and units

The current experiment uses the asinh transform:

\[
X=\operatorname{asinh}(SCI/s),
\]

with `s = 0.01584292672164738` and configured unit `ELECTRONS/S`. The inverse is:

\[
SCI=s\sinh(X).
\]

Record the scale and unit with every derived product. Do not clip or alter original SCI values in-place. Apply the transform only to pixels declared valid under the experiment's validity rule.

## 5. Transmission and patch sampling

The primary experiment uses 256 × 256 patches and 32 × 32 application-level chunks, with a configured chunk-loss ratio of 0.30. The evaluation configuration samples two deterministic patches per held-out observation.

The 50 test patches represent 25 held-out observations; they do not exhaustively cover the complete FITS images. Preserve the original observation filename, crop origin and sample index for every patch. For comparisons, U-Net, NAFNet and Restormer must use exactly the same patch identities, coordinates, validity masks and loss masks.

The original-validity map is passed through a versioned bit-packed `bitpacked_crc32_v1` side-channel. CRC32 is an accidental-corruption check, not a cryptographic authentication mechanism.

## 6. Split and leakage policy

1. Split by original observation before extracting patches or generating corruptions.
2. Never allow patches from one original observation to cross train, validation and test splits.
3. Use training observations for gradient updates.
4. Use validation observations for checkpoint selection and hyperparameter decisions.
5. Keep test observations out of model selection, threshold tuning and architecture decisions.
6. Use identical test observations, patch coordinates, masks and metric definitions for model comparisons.
7. Record seeds and generated mask identities. Report variability across seeds when multi-seed experiments are available.

## 7. Storage and provenance

- Keep original downloaded files under `data/raw/` and derived data under `data/processed/`.
- Do not commit full FITS datasets, model weights or large prediction arrays to ordinary Git history.
- Preserve source archive/provider, access date, observation identifiers, product names, processing level, instrument, filter, license/terms and checksums in a data manifest where available.
- Keep original downloaded FITS files immutable. Store reconstructed data as new products.
- Use SHA256 manifests for transferring datasets, checkpoints, prediction arrays and experiment archives.
- Follow upstream data terms; the repository's software license does not grant permission to redistribute HAGS/MAST files.

## 8. Derived and reconstructed FITS products

A future full-observation export should write to a new FITS file and retain the original HDUs and headers. Reconstructed values must be identifiable as derived data and must never silently overwrite measured SCI values.

The planned receiver semantics are:

| State | Output treatment |
|---|---|
| Originally valid and received | Preserve original SCI value exactly. |
| Originally valid and missing | Insert reconstructed value and mark it as reconstructed. |
| Originally invalid | Keep invalid; do not synthesize a sky measurement. |

A future writer should document the added extension names, units, WCS, provenance, checkpoint identifier, normalization and mask semantics. Full-image tiled inference and a validated FITS writer are not yet complete.

## 9. External datasets and generalization

Potential future sources include other HST instruments/filters, JWST products, radio astronomy and other scientific imaging domains. Each requires a separate review of its data product, calibration, masking/quality flags, units, observation grouping, licensing and appropriate scientific metrics.

Do not mix generic photographic datasets such as RealBlur into the HAGS astronomical benchmark as if they were equivalent scientific observations. They may be useful for a separate computer-vision experiment, but must have their own protocol and claims.

## 10. HAGS source and citation

The Hubble Arp Galaxy Survey release is hosted as a MAST High-Level Science Product. The full release describes 216 new optical F606W images; this project uses a selected 164-observation subset. Refer to the official [MAST HAGS page](https://archive.stsci.edu/hlsp/hags) for the primary paper, source-data DOI, product details and current terms. The HAGS page lists data DOI `10.17909/htjd-bj10` and primary publication DOI `10.17909/176w-p735`, and currently identifies the data products as CC BY 4.0. Verify the terms and follow the required attribution when publishing or redistributing data. Cite the HAGS publication and data DOI in any publication using these observations.
