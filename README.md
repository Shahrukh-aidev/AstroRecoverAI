# AstroRecoverAI

**Validity-aware recovery of astronomical image data under simulated application-level chunk loss**

AstroRecoverAI is a research prototype for studying how scientifically valid pixels can be reconstructed when portions of an astronomical image are unavailable at the receiver. The current experiment uses selected Hubble Arp Galaxy Survey (HAGS) F606W FITS observations from the Hubble Space Telescope Advanced Camera for Surveys/Wide Field Camera (HST/ACS-WFC), an explicit SCI/WHT-derived validity mask, a bit-packed validity metadata side-channel, and three compact deep-learning restoration models.

> **Current status:** U-Net, NAFNet and compact Restormer training and sampled-patch test evaluation are complete. The three models were evaluated on the same 50 deterministic test patches from 25 held-out observations. Full-observation tiled reconstruction, comprehensive astrophysical validation, a fully integrated GUI and real-network testing remain future work.

## Research objective

The project investigates the following problem:

> When valid astronomical image pixels are lost during application-level chunk transmission, can a receiver reconstruct those missing values while preserving received values exactly and keeping originally invalid pixels distinct from transmission losses?

This is not ordinary denoising. The experiment distinguishes three pixel states:

1. **Originally valid and received:** retain the received SCI value unchanged.
2. **Originally valid and missing:** predict a replacement value.
3. **Originally invalid:** do not infer a sky value; keep it identified as invalid.

The current transmission process is simulated. The project does not yet demonstrate savings over a deployed selective-retransmission protocol or performance over a real network.

## Current experimental snapshot

| Item | Current experiment |
|---|---:|
| Selected HAGS observations | 164 |
| Training observations | 115 |
| Validation observations | 24 |
| Held-out test observations | 25 |
| Test patches | 50 (2 per observation) |
| Patch size | 256 × 256 |
| Chunk size | 32 × 32 pixels |
| Configured chunk-loss ratio | 0.30 |
| Missing-valid pixels scored | 963,986 |
| Normalization | `asinh(SCI / scale)` |
| Asinh scale | `0.01584292672164738` |

The split is by observation, before patch sampling. The 50 test patches are deterministic sampled patches, not exhaustive full-image coverage of the 25 test FITS observations.

## Scientific data contract

For a FITS observation, the original-validity mask is derived from the science (`SCI`) and weight (`WHT`) arrays:

\[
V = \operatorname{finite}(SCI) \land \operatorname{finite}(WHT) \land (WHT > 0).
\]

Valid SCI pixels are transformed as:

\[
X = \operatorname{asinh}(SCI/s), \qquad SCI = s\sinh(X),
\]

where `s = 0.01584292672164738` for the current experiment.

The receiver/model input is `[Y, R, V]`:

- `Y`: received, normalized SCI image (missing positions are zero-filled in the model input).
- `R`: received-pixel mask (`1` means received).
- `V`: original-validity mask supplied through the validity metadata path.

The model predicts one normalized SCI channel, `X_hat`. The training objective is calculated only over originally valid but missing pixels:

\[
M = V(1-R), \qquad
L_{missing} = \frac{\sum M|\hat X-X|}{\sum M}.
\]

The receiver assembly rule is to preserve received valid values exactly, fill only missing valid positions, and leave originally invalid positions invalid. The current evaluation artifacts check that received pixel values are unchanged and invalid pixels remain zero in the normalized patch output.

The validity side-channel uses the versioned `bitpacked_crc32_v1` encoding. CRC32 detects accidental corruption; it is not cryptographic authentication.

## Model comparison

All three models use the same dataset contract, train/validation/test split, sampled test patches, missing-valid-pixel objective and evaluation protocol.

### Test metrics on missing-valid pixels

MAE and RMSE are lower-is-better; PSNR and SSIM are higher-is-better.

| Metric | U-Net | NAFNet | Restormer |
|---|---:|---:|---:|
| Normalized asinh MAE ↓ | 0.565466 | 0.520344 | **0.509307** |
| Normalized asinh RMSE ↓ | 0.710172 | 0.655928 | **0.645524** |
| PSNR (dB) ↑ | 25.485643 | 26.175783 | **26.314664** |
| SSIM at missing-pixel centers ↑ | 0.250195 | 0.309416 | **0.317416** |
| Original-SCI MAE ↓ | 0.015454 | 0.013131 | **0.012386** |
| Original-SCI RMSE ↓ | 0.054548 | 0.049998 | **0.048751** |
| Original-SCI mean bias (prediction − target) | -0.002514 | -0.002472 | **-0.000136** |

### Zero-filled baseline

| Metric | Zero-filled baseline |
|---|---:|
| Normalized asinh MAE | 0.812641 |
| Normalized asinh RMSE | 1.088813 |
| PSNR (dB) | 21.773845 |
| SSIM at missing-pixel centers | 0.172281 |
| Original-SCI MAE | 0.023204 |
| Original-SCI RMSE | 0.071285 |
| Original-SCI mean bias | -0.015350 |

### Per-patch comparison against zero-filling

By normalized asinh MAE, each model outperformed zero-filling on:

| Model | Patches better than zero-fill |
|---|---:|
| U-Net | 28 / 50 (56%) |
| NAFNet | 49 / 50 (98%) |
| Restormer | 50 / 50 (100%) |

The per-patch result is distinct from the pooled, pixel-weighted metrics. These win counts do not establish performance on every possible HAGS observation or loss pattern.

### Receiver-integrity checks

The evaluation scripts reported:

- 2,304,000 received pixel values checked and preserved exactly.
- 23,894 originally invalid pixels checked and kept zero in the normalized patch artifact.

These are implementation-integrity checks for the evaluated patch artifacts. They are not a measurement of astrophysical truth or a guarantee that predicted missing values are free of hallucinated structure.

## Metric definitions and interpretation

- **MAE/RMSE:** pixel-weighted across all scored missing-valid pixels.
- **PSNR:** calculated in normalized asinh space using a common data range of `13.355051755905151`, defined as the maximum minus minimum of originally valid normalized target pixels across the evaluated patches.
- **SSIM:** the mean of SSIM-map values at missing-valid pixel centers. It is not a full-image SSIM computed on exhaustive observations.
- **Original-SCI errors:** predictions and targets are inverse-transformed with `s * sinh(x)` before errors are calculated.
- **SCI sum diagnostic:** pooled sums over the scored missing-valid patch pixels are reported by the evaluator. This is not a substitute for aperture photometry or a calibrated astrophysical flux validation.

The test set was not used for model selection. The best checkpoints were chosen using validation missing-region L1:

| Model | Best epoch | Best validation missing L1 |
|---|---:|---:|
| U-Net | 14 | 0.588334 |
| NAFNet | 20 | 0.524046 |
| Restormer | 14 | 0.520199 |

## Repository structure

```text
AstroRecoverAI/
├── configs/                     # HAGS and model experiment configurations
├── data/                        # Local data locations; large source data is not committed
├── docs/                        # Architecture, dataset and experiment protocols
├── reports/
│   ├── dataset_versions/        # Versioned dataset audit metadata and split records
│   ├── demo/                    # Small demonstration figures and records
│   └── final_comparison/        # Three-model comparison CSV files
├── scripts/                     # Dataset, training, smoke-test and evaluation commands
├── src/astrorecover/
│   ├── app/                      # Existing Streamlit application module; integration is ongoing
│   ├── data/                     # FITS/HAGS dataset and split handling
│   ├── degradation/              # Image and chunk degradation utilities
│   ├── metrics/                  # Image and communication metrics
│   ├── models/                   # U-Net, NAFNet, Restormer and model factory
│   ├── recovery/                  # Receiver assembly and recovery policy utilities
│   ├── training/                  # HAGS U-Net trainer and training utilities
│   ├── transmission/              # Chunk and validity metadata handling
│   ├── uncertainty/               # Initial uncertainty-related components
│   └── visualization/             # Plotting utilities
├── tests/                        # Automated tests
├── checkpoints/                  # Local model checkpoints (ignored by Git)
└── outputs/                      # Local predictions/evaluation artifacts (ignored by Git)
```

## Installation

Python 3.10 or newer is required. Use a virtual environment.

### Linux (including Arch Linux)

```bash
cd AstroRecoverAI
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[all]"
```

### Windows PowerShell

```powershell
cd C:\AstroRecoverAI
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[all]"
```

For GPU training, install a PyTorch build compatible with the target operating system, GPU and NVIDIA driver. The model smoke tests can also be run on CPU, though more slowly. Exact package versions and hardware should be recorded for strict reproduction; the project dependency ranges are not a fully locked environment.

## Data setup

The raw HAGS FITS observations are intentionally not stored in Git. Place the selected images and generated metadata at the paths expected by the active HAGS configuration. The current primary configuration expects:

- Images: `data/raw/HAGS/images/`
- Usable manifest: `data/processed/HAGS/hags_usable_manifest.csv`
- Splits: `data/splits/train.txt`, `data/splits/val.txt`, `data/splits/test.txt`
- Validity metadata manifest: `data/processed/HAGS/validity_metadata/manifest.csv`

Versioned audit metadata and split records are retained under `reports/dataset_versions/`. Keep the original downloaded FITS files unchanged. Follow [the dataset policy](docs/dataset_policy.md) for provenance, storage, validity and handling rules.

## Smoke tests and validation

Run from the repository root after installation and data setup:

```bash
python -m pytest -q
python -m pip check
python scripts/smoke_test_hags.py
python scripts/smoke_test_nafnet.py
python scripts/smoke_test_restormer.py
```

The U-Net training module also supports a CPU smoke/training path through its `--cpu` option. The NAFNet and Restormer smoke tests perform a real HAGS batch forward/backward/optimizer step when the dataset is available; they do not train a complete model.

## Training and evaluation commands

Do not rerun training simply to reproduce the GUI. The best checkpoints are local experiment artifacts and are not stored in this repository.

```bash
# U-Net (HAGS validity-side-channel experiment)
python -m astrorecover.training.train_hags_unet \
  --config configs/hags_v2_validity_sidechannel.yaml

# NAFNet
python scripts/train_hags_nafnet.py \
  --config configs/hags_v2_nafnet.yaml

# Restormer
python scripts/train_hags_restormer.py \
  --config configs/hags_v2_restormer.yaml
```

Evaluate existing best checkpoints:

```bash
python scripts/evaluate_hags_unet.py
python scripts/evaluate_hags_nafnet.py
python scripts/evaluate_hags_restormer.py
```

Expected local checkpoint names:

- `checkpoints/hags_v2_unet_best.pt`
- `checkpoints/hags_v2_nafnet_best.pt`
- `checkpoints/hags_v2_restormer_best.pt`

Evaluation outputs are written below `outputs/evaluation/`. Training and evaluation commands require the corresponding data files and checkpoints to be present locally.

## Current limitations and next work

The following are **not yet complete** and must not be represented as completed results:

1. Full-observation tiled inference and reconstructed FITS product export across the held-out observations.
2. Comprehensive astrophysical validation (for example, aperture photometry, source detection/centroid and morphology analysis, and PSF/resolution checks).
3. Multi-seed training and confidence intervals or other statistical uncertainty estimates.
4. Broader comparisons with strong classical and astronomy-specific inpainting baselines.
5. Ablations isolating the effect and byte cost of validity side-channel metadata.
6. Real sender/receiver network experiments, measured throughput/latency, and validated selective-retransmission savings.
7. A fully integrated multi-page GUI. A Streamlit application module exists, but the complete FITS exploration, transmission, restoration, comparison and export workflow is still under development.
8. Validation on independent astronomical instruments/surveys to test generalization.

The current evidence supports a **sampled-patch benchmark result under the defined simulation**, not a claim of universal astronomical recovery quality. Visual similarity metrics alone do not establish scientific fidelity. Any research novelty claim must be supported by a systematic literature review and appropriate baselines.

## Dataset reference and attribution

The Hubble Arp Galaxy Survey (HAGS) data are distributed as a Mikulski Archive for Space Telescopes (MAST) High-Level Science Product. The current project uses a selected subset of the survey observations; the full release describes 216 F606W images. The HAGS release page records the primary reference and data DOI and currently identifies the data products as CC BY 4.0. Consult the MAST page for required attribution and current data-use terms before redistributing data or publishing results.

- MAST HAGS product page: <https://archive.stsci.edu/hlsp/hags>
- HAGS data DOI: `10.17909/htjd-bj10`
- Primary publication DOI: `10.17909/176w-p735`

## Research integrity

- Keep train, validation and test observations disjoint.
- Use validation data for checkpoint selection; do not tune using test results.
- Use identical test patches, masks and metric definitions for architecture comparisons.
- Report the evaluation scope and aggregation method with every metric table.
- Preserve originals and distinguish received, reconstructed and originally invalid pixels.
- Record configuration, code revision, dataset/split identity, hardware and checkpoint provenance.
- Retain failed cases and limitations alongside favorable examples.
- Do not describe simulated chunk loss as real network performance.

## License

See [LICENSE](LICENSE). Check source dataset terms separately; the repository license does not grant rights to redistribute external HAGS/MAST data.
