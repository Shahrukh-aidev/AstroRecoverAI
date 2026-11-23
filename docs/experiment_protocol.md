# AstroRecoverAI experiment protocol

## 1. Research question

The current experiment studies whether compact neural restoration models can reconstruct originally valid astronomical SCI pixels missing under a controlled application-level chunk-loss simulation, while retaining received values and excluding originally invalid pixels.

The comparison includes U-Net, NAFNet and Restormer. The test protocol is sampled-patch evaluation, not exhaustive full-observation evaluation.

## 2. Dataset and splits

The Hubble Arp Galaxy Survey (HAGS) release describes 216 F606W images. The current project uses a selected subset of 164 observations. The frozen observation-level split is:

| Split | Observations |
|---|---:|
| Train | 115 |
| Validation | 24 |
| Test | 25 |

The split is by original observation before patch sampling. The same test observations are used for all three models.

The current evaluation configuration samples two deterministic 256 × 256 patches per test observation: 50 patches in total. The three sample CSVs were checked using observation filename, crop origin `(origin_y, origin_x)` and sample index. All 50 patch keys matched across the three models. Valid-pixel counts, missing-valid counts and zero-filled baseline metrics also matched.

## 3. Preprocessing and simulated degradation

### Original validity

\[
V=\operatorname{finite}(SCI)\land\operatorname{finite}(WHT)\land(WHT>0).
\]

### Normalization

\[
X=\operatorname{asinh}(SCI/s),\qquad SCI=s\sinh(X),
\]

with `s = 0.01584292672164738` for the current experiment. The configured unit is `ELECTRONS/S`.

### Transmission simulation

- Patch size: 256 × 256.
- Chunk size: 32 × 32.
- Configured loss ratio: 0.30.
- A deterministic mask seed is generated for each sampled patch.
- Original validity `V` is delivered through the configured reliable bit-packed metadata side-channel.
- `R=1` identifies received pixels.

The model sees `[Y,R,V]`; the target is one-channel normalized SCI. The loss/evaluation mask is `M=V(1-R)`.

## 4. Models and training

| Model | Configuration summary | Completed epochs | Best epoch | Best validation missing L1 |
|---|---|---:|---:|---:|
| U-Net | 3 input channels, 1 output channel, base channels 8 | 20 | 14 | 0.5883338572 |
| NAFNet | width 16; encoder `[1,1,1]`; middle 1; decoder `[1,1]`; 3→1 channels | 20 | 20 | 0.5240463024 |
| Restormer | dim 16; four levels; blocks `[1,1,1,1]`; heads `[1,2,4,8]`; refinement 1; 3→1 channels | 20 | 14 | 0.5201988777 |

All three models use the same data contract and missing-valid-pixel masked L1 objective. The best checkpoint is selected using validation missing-region L1. The test split is not used for checkpoint selection.

Model implementations are compact adaptations configured for 256 × 256 HAGS patches; the NAFNet and Restormer experiments should not be described as exact replications of the full original benchmark training recipes.

## 5. Baseline and metrics

The primary baseline in the current evaluation is zero-filling at missing positions. The model and baseline are evaluated on the same missing-valid pixel mask.

### Aggregation

- MAE and RMSE are pixel-weighted across all scored missing-valid pixels.
- PSNR uses the common normalized asinh data range `13.355051755905151`, defined as max minus min of originally valid normalized target pixels over the evaluated test patches.
- SSIM is the mean of SSIM-map values at missing-valid pixel centers. It is not a whole-image SSIM over exhaustive observations.
- Original-SCI MAE/RMSE/bias are calculated after inverse asinh transformation.
- Per-patch baseline wins count patches where the model's normalized asinh MAE is lower than zero-filled MAE.

### Pooled test scope

| Quantity | Value |
|---|---:|
| Held-out observations | 25 |
| Sampled patches | 50 |
| Patch dimensions | 256 × 256 |
| Missing-valid pixels scored | 963,986 |
| Valid pixels seen in sampled patches | 3,252,906 |
| Received pixel values checked | 2,304,000 |
| Originally invalid pixels checked | 23,894 |

## 6. Current results

### Normalized asinh-space metrics on missing-valid pixels

| Metric | Zero-filled | U-Net | NAFNet | Restormer |
|---|---:|---:|---:|---:|
| MAE ↓ | 0.812641 | 0.565466 | 0.520344 | **0.509307** |
| RMSE ↓ | 1.088813 | 0.710172 | 0.655928 | **0.645524** |
| PSNR (dB) ↑ | 21.773845 | 25.485643 | 26.175783 | **26.314664** |
| SSIM ↑ | 0.172281 | 0.250195 | 0.309416 | **0.317416** |

### Original SCI-unit metrics on missing-valid pixels

| Metric | Zero-filled | U-Net | NAFNet | Restormer |
|---|---:|---:|---:|---:|
| MAE ↓ | 0.023204 | 0.015454 | 0.013131 | **0.012386** |
| RMSE ↓ | 0.071285 | 0.054548 | 0.049998 | **0.048751** |
| Mean bias | -0.015350 | -0.002514 | -0.002472 | **-0.000136** |

### Pooled missing-region SCI sum diagnostic

The evaluator reports the following sums over scored missing-valid pixels in the sampled patches:

| Model | Target SCI sum | Predicted SCI sum | Relative sum error |
|---|---:|---:|---:|
| U-Net | 14,796.780651 | 12,373.547515 | 16.3768% |
| NAFNet | 14,796.780651 | 12,413.597267 | 16.1061% |
| Restormer | 14,796.780651 | 14,666.107485 | 0.8831% |

This pooled pixel-sum diagnostic is not a validated aperture-photometry result and must not be presented as proof of recovered astrophysical flux. Proper photometric validation remains pending.

### Per-patch wins over zero-filling

| Model | Patches with lower MAE than zero-fill |
|---|---:|
| U-Net | 28 / 50 (56%) |
| NAFNet | 49 / 50 (98%) |
| Restormer | 50 / 50 (100%) |

A model can lose to zero-filling on individual patches even when its pooled metric is better. Report aggregate and per-patch behavior together.

## 7. Integrity checks

The evaluation outputs report that:

- Received pixel values were preserved exactly for 2,304,000 checked values.
- 23,894 originally invalid pixels remained zero/excluded in the normalized patch prediction artifacts.

These checks validate the evaluated receiver assembly path. They do not prove that reconstructed values are astrophysically correct.

## 8. Reproducibility artifacts

For every experiment, retain:

- Git commit and working-tree state.
- Exact YAML configuration and its checksum.
- Dataset/manifest version and split files/checksums.
- Training history and best/latest checkpoints.
- Evaluation summary JSON, per-patch CSV and prediction NPZ.
- Model source and evaluation script.
- Device, driver/runtime and package versions where available.
- SHA256 manifest for preserved experiment archives.

Large FITS data, checkpoints and prediction arrays are excluded from ordinary Git commits and preserved in external research storage with checksums.

## 9. Current limitations and required next experiments

The current results are based on one trained run per architecture and 50 sampled patches. Before strong publication claims:

1. Implement overlapping tiled inference for complete observations.
2. Evaluate all held-out observations exhaustively or use a predeclared representative full-image protocol.
3. Add stronger astronomy-specific and classical inpainting baselines.
4. Run multiple training seeds and report variability/confidence intervals.
5. Perform ablations for validity side-channel, input channels, chunk sizes, loss patterns and loss ratios.
6. Evaluate aperture photometry, source detection/centroid, morphology and PSF/resolution effects.
7. Test other surveys/instruments for generalization.
8. Measure real sender/receiver behavior before making network throughput, latency or retransmission-saving claims.

The research-gap and novelty statements remain hypotheses until supported by a documented systematic literature review and these additional experiments.

## 10. HAGS reference

The Hubble Arp Galaxy Survey (HAGS) is a MAST High-Level Science Product. The release describes 216 F606W images; the current project uses 164 selected observations. Consult the [official MAST HAGS product page](https://archive.stsci.edu/hlsp/hags) and cite the listed primary publication and data DOI in publications.
