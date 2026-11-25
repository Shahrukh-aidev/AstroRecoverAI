# AstroRecoverAI

**Validity-aware reconstruction of astronomical images under simulated application-level chunk loss**

AstroRecoverAI is a scientific-image reconstruction research system designed to recover originally valid astronomical image pixels lost through simulated application-level chunk transmission loss.

The project uses selected Hubble Arp Galaxy Survey (HAGS) F606W observations from the Hubble Space Telescope Advanced Camera for Surveys Wide Field Channel (HST/ACS-WFC).

It combines FITS processing, validity-aware transmission simulation, deep-learning reconstruction, full-observation inference, astronomical source-level evaluation, and experimental model-disagreement quality control.

## Research status

| Stage | Research objective | Status | Evaluation split |
|---|---|---|---|
| Stage A | Full-observation reconstruction | Complete | Frozen test |
| Stage B | Scientific source-level evaluation | Complete | Frozen test |
| Stage C | Model disagreement and quality control | Complete | Validation |
| Interactive research dashboard | Integrated FITS and model workflow | In development | Not yet validated |

The three evaluated restoration models are **U-Net, NAFNet, and Restormer**.

The selected fixed reconstruction baseline is compact Restormer with 256 × 256 inference tiles and 64-pixel overlap.

## 1. Research objective

The project investigates:

> When originally valid astronomical image pixels become unavailable because of simulated application-level chunk loss, can a receiver reconstruct those values while preserving received science measurements and distinguishing transmission loss from original invalidity?

This is not ordinary image denoising. AstroRecoverAI distinguishes three pixel states:

1. **Originally valid and received:** preserve the received SCI value exactly.
2. **Originally valid and missing:** reconstruct the unavailable science value.
3. **Originally invalid:** retain its invalid status and do not invent an astronomical measurement.

The transmission process is simulated. The project does not claim measured performance over a deployed network or demonstrated savings from a real selective-retransmission protocol.

## 2. Dataset and scientific data contract

The current experiment uses 164 selected HAGS F606W observations.

| Split | Observations |
|---|---:|
| Training | 115 |
| Validation | 24 |
| Test | 25 |
| Total | 164 |

Splits are performed at the observation level and stored under `data/splits/`.

The test split is frozen for final evaluation. Stage C experiments use the separate validation split.

### FITS data

The system uses:

- `SCI`: astronomical science image.
- `WHT`: original pixel-validity information.

Original validity is defined as:

\[
V = \operatorname{finite}(SCI)
\land \operatorname{finite}(WHT)
\land (WHT>0)
\]

WHT is used for validity determination. It is not treated as an inverse-variance map or a reconstructed uncertainty estimate.

### Normalization

Valid SCI measurements are transformed using:

\[
X=\operatorname{asinh}(SCI/s)
\]

The inverse transform is:

\[
SCI=s\sinh(X)
\]

Configured scale:

`0.01584292672164738`

Physical unit:

`ELECTRONS/S`

### Receiver input

The models receive three channels:

\[
[Y,R,V]
\]

- `Y`: normalized SCI values available at the receiver.
- `R`: received-pixel mask.
- `V`: original SCI/WHT validity mask.

Missing and invalid input locations are zero-filled in the normalized image channel, while the separate masks preserve their distinct meanings.

The model predicts one normalized SCI output channel.

Training uses a missing-valid mask:

\[
M=V(1-R)
\]

and masked L1 reconstruction loss:

\[
L=
\frac{\sum M|\hat X-X|}{\sum M}
\]

Only originally valid missing pixels contribute to the reconstruction loss.

## 3. Restoration architectures

### U-Net

A convolutional encoder-decoder architecture with skip connections. It provides a multiscale CNN restoration baseline.

Implementation: `src/astrorecover/models/unet.py`

### NAFNet

A compact restoration architecture using simplified restoration blocks, depth-wise convolutions, SimpleGate transformations, channel attention and residual connections.

Implementation: `src/astrorecover/models/nafnet.py`

The evaluated HAGS implementation is a compact NAFNet-style adaptation.

### Restormer

A compact four-level Transformer-based restoration architecture.

Its main components are:

- **MDTA:** Multi-Dconv Head Transposed Attention, which models channel relationships efficiently.
- **GDFN:** Gated-Dconv Feed-Forward Network, which combines convolutional processing with gated feature transformations.

Evaluated configuration:

| Parameter | Value |
|---|---:|
| Initial dimension | 16 |
| Input channels | 3 |
| Output channels | 1 |
| Block counts | [1, 1, 1, 1] |
| Attention heads | [1, 2, 4, 8] |
| Refinement blocks | 1 |
| FFN expansion | 2.0 |
| Parameters | 727,208 |

This is a compact adaptation, not the full-width original Restormer benchmark architecture.

Implementation: `src/astrorecover/models/restormer.py`

All three architectures use the same HAGS input contract and missing-valid-pixel training objective.

## 4. Implemented reconstruction pipeline

The main processing sequence is:

```mermaid
flowchart TD
    A["HAGS FITS observations"] --> B["SCI / WHT loading"]
    B --> C["Original validity mask"]
    C --> D["Asinh normalization"]
    D --> E["Validity metadata encoding"]
    E --> F["32x32 chunk-loss simulation"]
    F --> G["Receiver input: Y, R, V"]
    G --> H["U-Net / NAFNet / Restormer"]
    H --> I["Full-observation tiled inference"]
    I --> J["Overlap blending"]
    J --> K["Inverse normalization"]
    K --> L["Validity-aware SCI reconstruction"]
    L --> M["Recovered FITS product"]
    M --> N["Stage A: image evaluation"]
    M --> O["Stage B: source photometry"]
    H --> P["Stage C: disagreement analysis"]
    P --> Q["Chunk-level QC"]
```

### Chunk-loss simulation

The experiment uses:

- Application chunk size: 32 × 32 pixels.
- Requested missing-chunk ratio: 30%.
- Deterministic missing-chunk generation.
- Global observation-level chunk geometry for full-observation recovery.

This is simulated application-level chunk loss, not real transport-layer packet loss.

### Validity metadata

Original validity is serialized using the versioned `bitpacked_crc32_v1` format.

The metadata carries observation identity and dimensions, packed validity information, payload length and CRC32 integrity validation.

CRC32 detects accidental corruption; it is not cryptographic authentication.

### Full-observation tiled inference

The full-observation inference implementation uses overlapping tiles because astronomical FITS observations can be larger than training patches.

Selected configuration:

| Parameter | Value |
|---|---:|
| Tile size | 256 × 256 |
| Overlap | 64 pixels |
| Stride | 192 pixels |
| Chunk size | 32 pixels |

Overlapping predictions are blended using a positive Hann weighting window.

Only originally valid missing pixels receive reconstructed values.

### FITS reconstruction

The recovery pipeline creates a new FITS file while retaining copies of the original HDUs.

Additional extensions:

| Extension | Purpose |
|---|---|
| `SCI_DAMAGED` | Simulated received science image |
| `SCI_RECOVERED` | Reconstructed science image |
| `CHUNK_RECEIVED` | Received-chunk mask |
| `RECOVERY_MASK` | Originally valid pixels reconstructed by the model |

Original SCI and WHT data are retained. No WHT values are invented for reconstructed pixels.

The main implementation is under `src/astrorecover/inference/`.

## 5. Stage A — Full-observation reconstruction

Stage A evaluated three restoration architectures across the 25 frozen test observations.

| Item | Result |
|---|---:|
| Test observations | 25 |
| Models evaluated | 3 |
| Recovered FITS products | 75 |
| Independent integrity audit | Passed |

Each model received the same observation-level chunk-loss pattern for a given observation.

The evaluation preserves received pixels and reconstructs only originally valid missing pixels.

The selected fixed inference configuration is:

**Restormer — 256 × 256 tiles, 64-pixel overlap, 192-pixel stride.**

Implementation:

`scripts/recover_hags_observation.py`

Documentation:

[`docs/stage_a_full_observation.md`](docs/stage_a_full_observation.md)

## 6. Historical sampled-patch benchmark

An earlier experiment compared the three trained models on 50 deterministic sampled test patches, two per observation.

These are patch-level results, not exhaustive full-observation metrics.

### Missing-valid pixel metrics

MAE and RMSE are lower-is-better. PSNR and SSIM are higher-is-better.

| Metric | U-Net | NAFNet | Restormer |
|---|---:|---:|---:|
| Normalized asinh MAE | 0.565466 | 0.520344 | **0.509307** |
| Normalized asinh RMSE | 0.710172 | 0.655928 | **0.645524** |
| PSNR (dB) | 25.485643 | 26.175783 | **26.314664** |
| SSIM at missing-pixel centers | 0.250195 | 0.309416 | **0.317416** |
| Original-SCI MAE | 0.015454 | 0.013131 | **0.012386** |
| Original-SCI RMSE | 0.054548 | 0.049998 | **0.048751** |

### Comparison with zero-filling

| Metric | Zero-filled baseline |
|---|---:|
| Normalized asinh MAE | 0.812641 |
| Normalized asinh RMSE | 1.088813 |
| PSNR (dB) | 21.773845 |
| SSIM at missing-pixel centers | 0.172281 |
| Original-SCI MAE | 0.023204 |
| Original-SCI RMSE | 0.071285 |

By normalized asinh MAE, the number of patches outperforming zero-filling was:

| Model | Better than zero-fill |
|---|---:|
| U-Net | 28 / 50 |
| NAFNet | 49 / 50 |
| Restormer | 50 / 50 |

These findings describe the sampled-patch benchmark only. They do not replace Stage A's full-observation evaluation.

## 7. Stage B — Scientific source-level evaluation

Stage B extends image-pixel evaluation to astronomical source measurements.

It evaluates source photometry at fixed reference geometry derived independently from each original observation.

### Evaluation scope

| Item | Result |
|---|---:|
| Frozen test observations | 25 |
| Detected reference sources | 41,525 |
| Completion markers passing protocol checks | 25 / 25 |
| Failed observations | 0 |

### Measurement methodology

The reference catalogue and source geometry are generated using the original observations.

The measurement workflow includes:

- Background estimation using Background2D.
- Source detection using a fixed threshold and convolution kernel.
- Segmentation and deblending.
- Fixed-reference segmentation flux.
- Fixed-reference Kron-aperture flux.
- Measurement of damaged and recovered images at the same source locations.

Restored images are not redetected to create new reference catalogues.

WHT is used for validity determination only. The reported measurements are not aperture-corrected total astrophysical fluxes or formal photometric error estimates.

### Pooled source-level results

The following are pooled source-level comparisons. Fields with more detections contribute more sources.

| Condition | Measurement | Mean absolute error | Flux-weighted absolute error |
|---|---|---:|---:|
| Damaged | Segment | 10.70% | 31.66% |
| Damaged | Kron | 12.47% | 31.40% |
| U-Net | Segment | 25.01% | 33.80% |
| NAFNet | Segment | 25.41% | 26.50% |
| Restormer | Segment | 24.21% | **22.54%** |
| U-Net | Kron | 26.62% | 32.71% |
| NAFNet | Kron | 23.56% | 22.91% |
| Restormer | Kron | **21.11%** | **18.94%** |

Pooled summaries must be interpreted alongside coverage-stratified and observation-level analysis.

### Equal-weighted field-level comparison

Each observation contributes one field-level mean.

| Measurement | Coverage | U-Net | NAFNet | Restormer |
|---|---|---:|---:|---:|
| Segment | Partial | 29.19% | 31.71% | 29.49% |
| Segment | Zero | 93.89% | 93.16% | **88.88%** |
| Kron | Partial | 31.16% | 28.53% | **25.60%** |
| Kron | Zero | 107.53% | 98.85% | **89.40%** |

### Paired statistical findings

The observation is the paired experimental unit, not each individual source.

- **Partial segment:** U-Net and Restormer were not statistically distinguishable in the 25-field paired comparison. The mean paired difference was -0.30 percentage points, with a 95% bootstrap interval of [-1.67, 0.95] and Holm-adjusted p = 1.0. This is not an equivalence test.
- **Zero-coverage segment:** paired comparisons supported a Restormer advantage over both alternatives.
- **Partial Kron:** paired comparisons supported a Restormer advantage over both alternatives.
- **Zero-coverage Kron:** paired comparisons supported a Restormer advantage over both alternatives.

### Stage B conclusion

Restormer is the strongest overall candidate in the completed source-level evaluation, especially for Kron-aperture measurements and zero-coverage sources.

U-Net remains competitive with Restormer for partially received segment footprints.

The results do not establish a universal architecture winner for every source geometry or coverage regime.

Full report and supporting tables:

[`reports/stage_b_full/research_package/STAGE_B_RESEARCH_RESULTS.md`](reports/stage_b_full/research_package/STAGE_B_RESEARCH_RESULTS.md)

## 8. Stage C — Model disagreement and quality control

Stage C uses the separate 24-observation validation split.

It investigates whether disagreement between U-Net, NAFNet and Restormer predictions can help identify regions that deserve additional reconstruction-quality review.

### Pixel-level disagreement

The mean population standard deviation across model predictions was evaluated against known validation reconstruction errors.

Results:

- Mean Spearman correlation: -0.02273.
- Mean ROC-AUC: 0.5021.
- Mean precision in the highest uncertainty decile: approximately 9.2%.

Pixel-level disagreement was not useful as a per-pixel error indicator.

### Chunk-level disagreement

Disagreement was aggregated over original 32 × 32 transmission chunks.

| Disagreement score | Ensemble-error ROC-AUC | Individual-model-error ROC-AUC |
|---|---:|---:|
| Mean disagreement | 0.6000 | 0.6263 |
| P90 disagreement | 0.6107 | 0.6363 |

This indicates modest chunk-level ranking ability, not calibrated uncertainty.

### Model-specific results

Mean disagreement ROC-AUC for ranking model-specific chunk errors:

| Target | Mean ROC-AUC |
|---|---:|
| U-Net | 0.70836 |
| NAFNet | 0.60942 |
| Restormer | 0.59232 |
| Ensemble | 0.59998 |

The strongest association was with U-Net errors.

### Adaptive routing

Disagreement-guided replacement of U-Net predictions with Restormer predictions improved upon the all-U-Net baseline.

However, adaptive routing did not outperform fixed Restormer.

Therefore, fixed Restormer remains the selected reconstruction baseline.

### Expanded-context inference

The existing frozen Restormer checkpoint was evaluated with larger inference tiles.

| Configuration | Mean SCI MAE reduction | Observations improved |
|---|---:|---:|
| 256 / 64 | Reference | Reference |
| 384 / 96 | -2.319162% | 3 / 24 |
| 512 / 128 | -4.014043% | 1 / 24 |

Larger inference tiles worsened validation reconstruction on nearly all observations.

The 256 / 64 configuration remains selected for the existing checkpoint.

### Operational QC export

The Stage C operational quality-control export contains:

- 24 validation observations.
- 119,865 eligible chunks.
- 11,998 priority chunks in the per-observation top 10%.
- 29,973 review chunks in the per-observation top 25%.

Files:

- `qc_chunks_ranked.csv`
- `qc_observation_summary.csv`
- `qc_summary.json`

Location:

`reports/stage_c_uncertainty/quality_control_v1/`

QC ranking uses model disagreement, not validation ground-truth error columns.

These flags are relative review-priority indicators. They are not calibrated probabilities, verified errors or automatic instructions to modify reconstructed pixels.

Full report:

[`reports/stage_c_uncertainty/STAGE_C_FINAL_REPORT.md`](reports/stage_c_uncertainty/STAGE_C_FINAL_REPORT.md)

## 9. Installation

Python 3.10 or newer is required. Use a virtual environment.

### Linux (including Arch Linux)

```bash
git clone https://github.com/Shahrukh-aidev/AstroRecoverAI.git
cd AstroRecoverAI

python -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -e ".[all]"
```

### Windows PowerShell

```powershell
git clone https://github.com/Shahrukh-aidev/AstroRecoverAI.git
cd AstroRecoverAI

python -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -e ".[all]"
```

For GPU execution, install a PyTorch build compatible with the operating system, NVIDIA driver and GPU.

The exact software environment and hardware should be recorded when reproducing the reported results.

## 10. Data setup

Raw HAGS FITS observations and trained checkpoints are not stored in the Git repository.

The primary configuration expects:

| Resource | Location |
|---|---|
| Raw images | `data/raw/HAGS/images/` |
| Usable manifest | `data/processed/HAGS/hags_usable_manifest.csv` |
| Training split | `data/splits/train.txt` |
| Validation split | `data/splits/val.txt` |
| Test split | `data/splits/test.txt` |
| Validity metadata manifest | `data/processed/HAGS/validity_metadata/manifest.csv` |

Expected local checkpoints:

- `checkpoints/hags_v2_unet_best.pt`
- `checkpoints/hags_v2_nafnet_best.pt`
- `checkpoints/hags_v2_restormer_best.pt`

Follow [`docs/dataset_policy.md`](docs/dataset_policy.md) for dataset provenance, storage, validity and handling rules.

## 11. Running and testing

### Automated tests

Run from the repository root:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The latest recorded result was 42 passed tests, with one expected PSNR divide-by-zero warning for a perfect-match test.

### Full-observation recovery

The authoritative Stage A recovery entry point is:

`scripts/recover_hags_observation.py`

Example: run all three models on the first frozen test observation, writing to a separate demonstration directory:

```powershell
.\.venv\Scripts\python.exe .\scripts\recover_hags_observation.py `
    --model all `
    --tile-batch-size 2 `
    --output-dir .\outputs\demo_reproduction
```

To process the complete frozen test split, use `--all-test` with a new output directory.

Existing recovery products must not be overwritten.

### Training

Training entry points:

- U-Net: `src/astrorecover/training/train_hags_unet.py`
- NAFNet: `scripts/train_hags_nafnet.py`
- Restormer: `scripts/train_hags_restormer.py`

Configurations are stored under `configs/`.

Do not retrain models simply to reproduce the completed evaluation. The reported experiments use the corresponding selected checkpoints.

### Research evaluation

Stage B implementation:

- `scripts/run_stage_b_full_evaluation.py`
- `scripts/build_stage_b_research_package.py`

Stage C analysis scripts:

- `scripts/build_stage_c_uncertainty.py`
- `scripts/analyze_stage_c_chunk_uncertainty.py`
- `scripts/analyze_stage_c_model_specific_errors.py`
- `scripts/analyze_stage_c_leave_one_out.py`
- `scripts/evaluate_stage_c_targeting_budgets.py`
- `scripts/evaluate_stage_c_selective_routing.py`
- `scripts/compare_stage_c_fixed_vs_adaptive.py`
- `scripts/export_stage_c_quality_control.py`

Refer to the corresponding research protocols and reports before rerunning experiments. The frozen test split must remain evaluation-only.

## 12. Repository structure

```text
AstroRecoverAI/
├── configs/                  # Dataset and model configurations
├── data/                     # Local HAGS data, manifests and splits
├── docs/                     # Architecture and research protocols
├── reports/
│   ├── stage_b_full/          # Stage B scientific research package
│   ├── stage_c_uncertainty/   # Stage C diagnostics and QC exports
│   └── stage_a/               # Stage A documentation and results
├── scripts/                  # Training, recovery and research workflows
├── src/astrorecover/
│   ├── app/                   # Early Streamlit scaffold
│   ├── data/                  # FITS loading and HAGS dataset
│   ├── degradation/           # Corruption and chunk masks
│   ├── inference/              # Checkpoint loading, tiled inference, FITS recovery
│   ├── metrics/                # Image and communication metrics
│   ├── models/                 # U-Net, NAFNet, Restormer
│   ├── recovery/               # Validity-aware reconstruction
│   ├── training/               # Training objectives and optimization
│   ├── transmission/           # Chunk geometry and validity metadata
│   ├── uncertainty/            # Uncertainty-related utilities
│   └── visualization/          # Plotting functions
├── tests/                     # Automated tests
├── checkpoints/               # Local checkpoints, not committed
└── outputs/                   # Local recovery outputs, not committed
```

## 13. Limitations and future work

The following areas remain open research or integration work:

1. A fully integrated multi-page Streamlit dashboard for trained-model inference and FITS exploration.
2. Further independent scientific validation and external instrument/survey generalization.
3. Formal uncertainty calibration against independent error observations.
4. Hallucination and source-structure preservation analysis.
5. Additional morphology, PSF and resolution validation.
6. Real sender/receiver network experiments and measured transport performance.
7. Additional training experiments justified by validation evidence.

The present evidence does not establish universal astronomical reconstruction quality.

The source-level results are specific to the evaluated HAGS observations, F606W filter, reference catalogue, degradation configuration and photometry protocol.

## 14. Research integrity

- Keep training, validation and test observations disjoint.
- Use validation data for checkpoint selection and experimental development.
- Do not tune using frozen test results.
- Evaluate architectures using consistent masks, source geometry and metrics.
- Preserve original SCI and WHT data.
- Distinguish received, reconstructed and originally invalid pixels.
- Do not interpret WHT as reconstructed uncertainty.
- Do not describe disagreement as calibrated confidence.
- Do not claim adaptive routing outperforms fixed Restormer.
- Report evaluation scope and aggregation method alongside every metric.
- Preserve failed cases and limitations as part of the research record.

## 15. Documentation and research reports

| Document | Contents |
|---|---|
| [`docs/architecture.md`](docs/architecture.md) | Implemented system architecture |
| [`docs/dataset_policy.md`](docs/dataset_policy.md) | Dataset and data integrity rules |
| [`docs/experiment_protocol.md`](docs/experiment_protocol.md) | Experimental protocol |
| [`docs/stage_a_full_observation.md`](docs/stage_a_full_observation.md) | Full-observation recovery |
| [`reports/stage_b_full/research_package/STAGE_B_RESEARCH_RESULTS.md`](reports/stage_b_full/research_package/STAGE_B_RESEARCH_RESULTS.md) | Scientific source-level evaluation |
| [`reports/stage_c_uncertainty/STAGE_C_FINAL_REPORT.md`](reports/stage_c_uncertainty/STAGE_C_FINAL_REPORT.md) | Disagreement and QC experiments |

## 16. Dataset attribution

The Hubble Arp Galaxy Survey (HAGS) is distributed as a Mikulski Archive for Space Telescopes (MAST) High-Level Science Product.

Consult the MAST release page for the current attribution and data-use terms.

- [MAST HAGS product page](https://archive.stsci.edu/hlsp/hags)
- HAGS data DOI: `10.17909/htjd-bj10`
- Primary publication DOI: `10.17909/176w-p735`

The repository license does not grant rights to redistribute external HAGS/MAST data.

## 17. License

See [`LICENSE`](LICENSE).
