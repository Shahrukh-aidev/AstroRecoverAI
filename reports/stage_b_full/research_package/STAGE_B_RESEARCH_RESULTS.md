# AstroRecoverAI: Stage B scientific evaluation

**Status:** completed and post-processing audit passed
**Frozen test observations:** 25
**Detected reference sources:** 41,525
**Protocol SHA-256:** `b9be3e9bebe455d5a3696e804f55885a22a82b2c36ce02018184abbd0527173a`
**Research-package builder:** v1.0.0
**Generated (UTC):** 2026-11-24T14:15:54+00:00

## Executive summary

Stage B photometric evaluation completed on all 25 frozen test observations, producing 41,525 reference-source records. Each observation has its own original-image background model, source detection catalogue, segmentation map and fixed photometric reference geometry. The three reconstruction architectures were evaluated at the same reference source locations and under the same Stage A received/missing-pixel masks.

Across the current measurements, Restormer is the strongest overall candidate, especially for Kron-aperture photometry and sources with zero received coverage. U-Net remains competitive with Restormer for partially received segment footprints. The results do not support a universal architecture winner for every geometry and coverage regime.

## Dataset and integrity

- Frozen observations in `data/splits/test.txt`: 25
- Completion markers with matching protocol identifiers: 25/25
- Per-observation source rows summed: 41,525
- Aggregate source rows: 41,525
- Unique `(observation, label)` identifiers: 41,525
- Failed observations recorded in run state: 0
- Protocol SHA-256: `b9be3e9bebe455d5a3696e804f55885a22a82b2c36ce02018184abbd0527173a`

The post-processing script verifies these conditions before writing the report. It also verifies agreement between summed per-observation coverage populations and the aggregate coverage summary.

## Measurement protocol

The source catalogue and measurement geometry are built independently for each original observation. The frozen configuration in `run_state.json` specifies Background2D boxes of 64×64 pixels, a 3×3 filter, 30% exclusion percentile, sigma clipping at 3 with up to 10 iterations, a 5×5 Gaussian detection kernel with 1-pixel standard deviation, a threshold of 3 times the local background RMS, a 10-pixel minimum connected footprint, and deblending with 32 levels and contrast 0.001. Kron parameters are (2.5, 1.4, 0.0).

A valid original pixel is defined by `finite(SCI) & finite(WHT) & (WHT > 0)`. WHT is used only for the validity mask; no inverse-variance weighting or uncertainty estimate is inferred from it. The SCI unit is electrons/s. Measurements are background-subtracted isophotal segmentation flux and fixed-reference Kron-aperture flux. These are not aperture-corrected total astrophysical fluxes or magnitude errors. The damaged condition retains only received valid pixels; missing pixels are not treated as zero and coverage is not used to scale up damaged flux.

All model results are evaluated against fixed reference geometry derived from the original observation. Restored images are not redetected to create new source catalogues.

## Pooled source-level comparison

The table below reports the aggregate source-level metrics. Pooled summaries weight sources equally, so fields with more detections contribute more heavily.

| Condition | Measurement | Reference-valid | Measured-valid | Mean absolute error | P90 absolute error | Flux-weighted absolute error | Signed flux bias |
|---|---|---:|---:|---:|---:|---:|---:|
| damaged | segment | 41525 | 32881 | 10.70% | 54.47% | 31.66% | -31.66% |
| damaged | kron | 41525 | 32821 | 12.47% | 52.21% | 31.40% | -31.40% |
| unet | segment | 41525 | 41525 | 25.01% | 97.82% | 33.80% | -18.36% |
| unet | kron | 41525 | 41525 | 26.62% | 95.41% | 32.71% | -19.75% |
| nafnet | segment | 41525 | 41525 | 25.41% | 99.57% | 26.50% | -26.06% |
| nafnet | kron | 41525 | 41525 | 23.56% | 98.46% | 22.91% | -20.69% |
| restormer | segment | 41525 | 41525 | 24.21% | 97.64% | 22.54% | -20.36% |
| restormer | kron | 41525 | 41525 | 21.11% | 92.68% | 18.94% | -14.31% |

The pooled segment median absolute error can be zero because a large fraction of segment footprints are fully received and Stage A preserves those pixels. It must not be interpreted as evidence that the models perfectly reconstruct damaged sources. Coverage-stratified and observation-level analyses are therefore essential.

## Equal-weighted observation comparison

Each astronomical observation contributes one field-level mean, rather than allowing crowded fields to dominate. The reported field summary is the mean across observations of each field's own mean absolute percentage error.

| Measurement | Coverage | Model | Fields | Mean field mean-AE (%) | Mean field median-AE (%) |
|---|---|---|---:|---:|---:|
| segment | PARTIAL | UNET | 25 | 29.19 | 28.60 |
| segment | PARTIAL | NAFNET | 25 | 31.71 | 32.47 |
| segment | PARTIAL | RESTORMER | 25 | 29.49 | 29.57 |
| segment | ZERO | UNET | 25 | 93.89 | 93.33 |
| segment | ZERO | NAFNET | 25 | 93.16 | 93.79 |
| segment | ZERO | RESTORMER | 25 | 88.88 | 89.04 |
| kron | PARTIAL | UNET | 25 | 31.16 | 30.16 |
| kron | PARTIAL | NAFNET | 25 | 28.53 | 28.66 |
| kron | PARTIAL | RESTORMER | 25 | 25.60 | 25.93 |
| kron | ZERO | UNET | 25 | 107.53 | 100.57 |
| kron | ZERO | NAFNET | 25 | 98.85 | 98.81 |
| kron | ZERO | RESTORMER | 25 | 89.40 | 89.12 |

## Paired statistical comparisons

For each observation and subgroup, define the paired difference as `MAE(model A) − MAE(model B)`. Positive differences favor model B. The bootstrap intervals are percentile 95% intervals obtained by resampling the 25 observation-level paired differences (seed fixed in the script). Wilcoxon signed-rank p-values are corrected across the 12 planned comparisons using Holm's step-down procedure. The observation, not the individual source, is the paired experimental unit.

| Measurement | Coverage | Comparison | Mean difference A−B, 95% bootstrap CI (pp) | Wilcoxon p | Holm p | Field wins A−B−ties |
|---|---|---|---:|---:|---:|---:|
| segment | PARTIAL | UNET vs RESTORMER | -0.30 [-1.67, 0.95] | 0.9578 | 1 | 12-13-0 |
| segment | PARTIAL | NAFNET vs RESTORMER | 2.22 [1.71, 2.75] | 1.192e-07 | 1.073e-06 | 1-24-0 |
| segment | PARTIAL | UNET vs NAFNET | -2.52 [-3.68, -1.43] | 0.0001399 | 0.0006995 | 20-5-0 |
| segment | ZERO | UNET vs RESTORMER | 5.01 [2.93, 7.47] | 6.557e-06 | 3.934e-05 | 3-22-0 |
| segment | ZERO | NAFNET vs RESTORMER | 4.27 [3.32, 5.32] | 5.96e-08 | 7.153e-07 | 0-25-0 |
| segment | ZERO | UNET vs NAFNET | 0.74 [-0.76, 2.61] | 0.6915 | 1 | 17-8-0 |
| kron | PARTIAL | UNET vs RESTORMER | 5.56 [3.57, 7.80] | 1.132e-06 | 9.06e-06 | 2-23-0 |
| kron | PARTIAL | NAFNET vs RESTORMER | 2.93 [2.44, 3.49] | 5.96e-08 | 7.153e-07 | 0-25-0 |
| kron | PARTIAL | UNET vs NAFNET | 2.63 [1.02, 4.47] | 0.01051 | 0.04204 | 8-17-0 |
| kron | ZERO | UNET vs RESTORMER | 18.13 [9.87, 27.86] | 1.49e-06 | 1.043e-05 | 3-22-0 |
| kron | ZERO | NAFNET vs RESTORMER | 9.45 [7.84, 11.15] | 5.96e-08 | 7.153e-07 | 0-25-0 |
| kron | ZERO | UNET vs NAFNET | 8.69 [1.88, 17.08] | 0.173 | 0.5189 | 11-14-0 |

### Interpretation

- **Partial segment:** No statistically significant difference was detected between U-Net and Restormer in the 25-field paired comparison (mean paired difference A-B = -0.30 percentage points; 95% bootstrap CI [-1.67, 0.95]; Wilcoxon p = 0.9578; Holm-adjusted p = 1.0). This is not an equivalence test, so statistical equivalence is not established. Both models outperformed NAFNet in this comparison.
- **Zero-coverage segment:** the paired results provide evidence for a Restormer advantage over both alternatives.
- **Partial Kron:** the paired results provide evidence for a Restormer advantage over both alternatives.
- **Zero-coverage Kron:** the paired results provide evidence for a Restormer advantage over both alternatives.
- **U-Net versus NAFNet in zero-coverage Kron:** inspect the mean, median, trimmed mean, field wins, Wilcoxon and sign test together. A difference in the mean alone is not evidence of a consistent advantage.

The exact p-values and effect estimates are in `research_paired_statistics.csv`. The package also preserves the source-generated pooled and per-observation model, coverage, brightness and flag-stratified summaries as supplementary CSV files.

## Influential-field sensitivity: zero-coverage Kron, U-Net versus NAFNet

A positive U-Net-minus-NAFNet difference means NAFNet has lower mean error. The following are the five fields with the largest absolute paired differences. They remain in the primary analysis; this table is a sensitivity diagnostic, not a basis for exclusion.

| Observation | U-Net mean-AE (%) | NAFNet mean-AE (%) | Restormer mean-AE (%) | U-Net−NAFNet (pp) |
|---|---:|---:|---:|---:|
| hlsp_hags_hst_acs_arp-madore0409-563_f606w_v1_drz | 171.25 | 101.92 | 80.80 | 69.33 |
| hlsp_hags_hst_acs_arp-madore2254-373_f606w_v1_drz | 150.13 | 97.42 | 82.70 | 52.71 |
| hlsp_hags_hst_acs_arp200_f606w_v1_drz | 139.18 | 97.22 | 84.31 | 41.95 |
| hlsp_hags_hst_acs_arp-madore1705-773_f606w_v1_drz | 125.93 | 98.00 | 87.07 | 27.93 |
| hlsp_hags_hst_acs_arp279_f606w_v1_drz | 129.13 | 101.24 | 84.36 | 27.89 |

Across 25 paired fields, the mean U-Net-minus-NAFNet difference is 8.69 pp, the median is 1.88 pp, and the 10% trimmed mean is 5.20 pp. U-Net wins 11 fields and NAFNet wins 14. These diagnostics show why a mean difference can be sensitive to a small number of difficult observations; do not claim robust NAFNet superiority over U-Net in this subgroup unless the rank/sign evidence supports it.

## Figures

![fig01_equal_field_mean_mae.png](fig01_equal_field_mean_mae.png)
![fig02_paired_field_differences.png](fig02_paired_field_differences.png)
![fig03_coverage_population.png](fig03_coverage_population.png)
![fig04_zero_kron_unet_vs_nafnet_fields.png](fig04_zero_kron_unet_vs_nafnet_fields.png)

## Limitations

1. The source catalogue is defined by a fixed threshold/deblending configuration; it is not a complete or independently validated census of all astrophysical objects.
2. Segment flux is isophotal flux over the reference segmentation footprint. Kron flux is measured with fixed reference geometry. Neither is an aperture-corrected total flux or a magnitude measurement.
3. WHT semantics were not validated for uncertainty propagation. No photometric error bars or formal signal-to-noise ratios are claimed.
4. A high relative error for a faint source can correspond to a modest absolute flux difference. Flux percentages should be interpreted alongside reference flux distributions.
5. Zero received coverage means no valid received pixels within the relevant reference footprint/aperture. It is a particularly difficult inference setting and high model error remains even for the best model.
6. Source rows within an observation are not treated as independent replicates for model-comparison significance tests. Field-level paired tests use the 25 observations as experimental units, assuming the fields are independent sampling units.
7. Bootstrap intervals are percentile intervals over observations. They are not BCa intervals and are not adjusted for multiplicity; Holm adjustment is applied to the Wilcoxon p-values.
8. The results compare the three evaluated checkpoints under this dataset, filter, degradation pattern and protocol. They do not establish universal superiority across other instruments, filters, corruption patterns or astronomical domains.

## Reproducibility and outputs

This package is derived from the completed Stage B CSV and JSON outputs. It does not rerun inference, alter FITS products, retrain models, or modify the frozen test split. The generated `research_package_manifest.json` records input hashes and output files. Keep the original Stage B outputs unchanged as the primary experimental record.
