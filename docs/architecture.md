# AstroRecoverAI — System Architecture

**Dataset:** HAGS Hubble ACS F606W  
**Models:** U-Net, NAFNet, Restormer  
**Selected reconstruction baseline:** Restormer  
**Inference configuration:** 256 × 256 tiles, 64-pixel overlap  
**Research stages:** Stage A, Stage B and Stage C

---

## 1. Project Overview

AstroRecoverAI is a deep-learning-based scientific-image reconstruction system designed to recover originally valid astronomical image pixels lost through simulated application-level chunk transmission loss.

The project uses Hubble Advanced Camera for Surveys (ACS) F606W FITS observations from the HAGS dataset.

The system combines:

- Scientific FITS ingestion and validity handling.
- Deterministic application-level chunk-loss simulation.
- Versioned validity-metadata transmission.
- Deep-learning reconstruction using U-Net, NAFNet and Restormer.
- Full-observation tiled inference.
- FITS reconstruction while preserving original HDUs.
- Source-level astronomical photometry.
- Model-disagreement diagnostics and quality-control prioritization.

### Research stages

| Stage | Objective | Evaluation split |
|---|---|---|
| A | Full-observation reconstruction | Frozen test |
| B | Scientific source-level evaluation | Frozen test |
| C | Model disagreement and QC analysis | Validation |

Stage A and Stage B evaluate the frozen test observations. Stage C uses the separate validation split. The test split is not used for Stage C experimental tuning.

## 2. End-to-End Architecture

```mermaid
flowchart TD
    A["HAGS FITS observations"] --> B["SCI / WHT loading"]
    B --> C["Original validity mask"]
    C --> D["Asinh normalization"]
    D --> E["Validity metadata encoding"]
    E --> F["32x32 chunk-loss simulation"]
    F --> G["Receiver input: Y, R, V"]
    G --> H["U-Net / NAFNet / Restormer"]
    H --> I["Tiled inference and overlap blending"]
    I --> J["Inverse asinh transformation"]
    J --> K["Validity-aware reconstruction"]
    K --> L["Recovered FITS product"]
    L --> M["Stage A: Image evaluation"]
    L --> N["Stage B: Source photometry"]
    H --> O["Stage C: Model disagreement"]
    O --> P["Chunk-level QC prioritization"]
```

Training is patch-based, while full-observation recovery uses sliding-window tiled inference.

## 3. Dataset and Scientific Data Contract

### 3.1 Dataset split

The HAGS experiment uses 164 observations:

| Split | Observations |
|---|---:|
| Training | 115 |
| Validation | 24 |
| Test | 25 |
| Total | 164 |

The split definitions are stored under `data/splits/`.

The test split is frozen for final evaluation. It must not be used for model selection, adaptive-routing policy tuning or other experimental optimization.

### 3.2 FITS data and validity

The SCI HDU contains the science image. The WHT HDU is used to determine original pixel validity.

The original-validity mask is:

\[
V_{ij} =
\operatorname{finite}(SCI_{ij})
\land
\operatorname{finite}(WHT_{ij})
\land
(WHT_{ij}>0)
\]

Originally invalid pixels are excluded from reconstruction evaluation. The models must not invent astronomical measurements for these locations.

### 3.3 Normalization

The normalized SCI value is:

\[
X = \operatorname{asinh}\left(\frac{SCI}{s}\right)
\]

Inverse transformation:

\[
SCI = s\sinh(X)
\]

Configured normalization:

- Method: asinh
- Scale: `0.01584292672164738`
- Unit: `ELECTRONS/S`

Only originally valid SCI pixels participate in the normalized target. Invalid locations are zero-filled in normalized model tensors and excluded from the reconstruction loss.

## 4. Transmission and Validity Metadata

### 4.1 Chunk-loss simulation

The application-level transmission experiment uses:

- Chunk size: 32 × 32 pixels.
- Requested missing-chunk ratio: 0.30.
- Deterministic missing-chunk selection.
- A global observation-level chunk grid for full-observation recovery.

The experiment simulates application-level chunk loss. It does not measure real network throughput, congestion, latency or transport-layer packet loss.

### 4.2 Validity metadata

Original SCI/WHT validity is encoded using the versioned:

`bitpacked_crc32_v1`

metadata format.

The packet contains observation identity and dimensions, packed validity information, payload length and CRC32 integrity validation.

CRC32 detects accidental corruption; it is not cryptographic authentication.

The current experiment assumes reliable side-channel delivery of validity metadata and includes its byte cost in the configured communication accounting.

### 4.3 Receiver inputs

The restoration models receive a three-channel tensor:

\[
Input=[Y,R,V]
\]

Where:

- `Y`: normalized SCI values available at the receiver.
- `R`: received-pixel mask.
- `V`: original-validity mask decoded from validity metadata.

Missing input values are zero-filled. The received and validity channels distinguish unavailable measurements from originally invalid locations.

The models produce a one-channel normalized SCI prediction.

## 5. Dataset Preparation and Training

The primary HAGS dataset implementation is:

`src/astrorecover/data/hags_dataset.py`

It handles HAGS records, manifests, split validation, FITS patch loading, validity metadata, deterministic sampling and validity-aware target construction.

The primary Restormer configuration is stored in:

`configs/hags_v2_restormer.yaml`

Its principal settings include:

| Parameter | Value |
|---|---:|
| Training patch size | 256 × 256 |
| Chunk size | 32 × 32 |
| Requested loss ratio | 0.30 |
| Samples per image per epoch | 16 |
| Evaluation samples per image | 2 |
| Batch size | 1 |
| Epochs | 20 |
| Learning rate | 0.0001 |
| Seed | 42 |

### Reconstruction objective

Training uses masked L1 loss over originally valid missing pixels.

The loss mask is:

\[
M=V(1-R)
\]

The objective is:

\[
L =
\frac{
\sum_{ij}M_{ij}|\hat X_{ij}-X_{ij}|
}{
\sum_{ij}M_{ij}
}
\]

Only missing-valid pixels contribute to the reconstruction objective. Originally received pixels and originally invalid pixels are excluded.

The training implementation also records experiment configuration, dataset and source hashes, Git information, training history and checkpoint metadata.

## 6. Restoration Model Architectures

All three models use the same HAGS restoration interface:

- Three input channels: `[Y,R,V]`.
- One normalized SCI output channel.
- Masked missing-valid-pixel L1 objective.

### 6.1 U-Net

Implementation:

`src/astrorecover/models/unet.py`

U-Net is a convolutional encoder-decoder architecture.

Its main components are:

- Convolutional feature extraction.
- Progressive downsampling.
- Upsampling for spatial reconstruction.
- Skip connections between encoder and decoder stages.

Skip connections help retain spatial information across the network.

U-Net serves as a CNN reconstruction baseline.

### 6.2 NAFNet

Implementation:

`src/astrorecover/models/nafnet.py`

NAFNet is an image-restoration architecture built around simplified restoration blocks.

Its implementation includes:

- Channel-wise normalization.
- Depth-wise convolution.
- SimpleGate feature transformation.
- Simplified channel-attention operations.
- Feed-forward feature processing.
- Residual connections.

The HAGS model is a compact NAFNet-style adaptation rather than a reproduction of every original NAFNet benchmark configuration.

### 6.3 Restormer

Implementation:

`src/astrorecover/models/restormer.py`

Restormer is a Transformer-based image-restoration architecture.

Its two important components are:

**MDTA — Multi-Dconv Head Transposed Attention**

MDTA models channel relationships using transposed attention rather than constructing conventional full-resolution spatial attention matrices. Depth-wise convolutions provide local spatial information.

**GDFN — Gated-Dconv Feed-Forward Network**

GDFN combines convolutional feature processing with a gated feed-forward transformation.

The compact HAGS configuration uses:

| Parameter | Configuration |
|---|---|
| Initial dimension | 16 |
| Input channels | 3 |
| Output channels | 1 |
| Block counts | [1,1,1,1] |
| Attention heads | [1,2,4,8] |
| Refinement blocks | 1 |
| FFN expansion | 2.0 |
| Normalization | WithBias |
| Evaluated parameters | 727,208 |

This is a compact adaptation designed for the project's GPU constraints, not the full-width original Restormer benchmark architecture.

### 6.4 Architecture factory

Implementation:

`src/astrorecover/models/factory.py`

The `build_restoration_model()` factory constructs U-Net, NAFNet or Restormer from the selected model name and configuration.

This keeps architecture selection separate from dataset and training logic.

## 7. Full-Observation Tiled Inference

Implemented in:

- `src/astrorecover/inference/tiled_inference.py`
- `src/astrorecover/inference/checkpoint_loader.py`
- `src/astrorecover/inference/fits_recovery.py`

### 7.1 Tiled inference

Training uses 256 × 256 patches, but complete astronomical observations can be much larger.

The inference engine therefore divides each observation into overlapping tiles.

Selected configuration:

| Parameter | Value |
|---|---:|
| Tile size | 256 × 256 |
| Overlap | 64 pixels |
| Stride | 192 pixels |
| Chunk size | 32 pixels |
| Tile batch size | Configurable |

The stride is:

\[
Stride=TileSize-Overlap
\]

For the selected configuration:

\[
Stride=256-64=192
\]

Tile and stride alignment preserve the observation-level chunk geometry.

### 7.2 Input construction

For each tile, the engine constructs `[Y,R,V]`.

Missing and invalid SCI values are zero-filled in `Y`. The received and validity channels retain their respective information.

Pixels beyond the observation boundaries are zero-padded.

### 7.3 Overlap blending

Overlapping tiles can produce predictions for the same missing-valid pixel.

The inference implementation uses a positive Hann weighting window.

\[
\hat X_{ij} =
\frac{
\sum_k w_{k,ij}\hat X_{k,ij}
}{
\sum_k w_{k,ij}
}
\]

The weights combine predictions smoothly across overlapping regions.

Only originally valid missing pixels receive blended predictions. The implementation checks tile coverage, positive accumulated weights and finite output values.

### 7.4 Checkpoint loading

`checkpoint_loader.py` resolves the CPU/GPU execution device and loads trained checkpoints using the associated model configuration.

The full-observation recovery script supports U-Net, NAFNet, Restormer or all three models.

For the Stage A workflow, input filenames are restricted to the frozen test split.

## 8. FITS Reconstruction and Scientific Integrity

The principal implementation is:

`src/astrorecover/inference/fits_recovery.py`

### 8.1 Observation loading

`load_hags_observation()` loads the original FITS observation and the validity information required to construct the SCI/WHT validity mask.

### 8.2 Validity-aware reconstruction

The reconstruction process distinguishes three pixel states:

| Validity | Received | Behavior |
|---|---|---|
| Valid | Yes | Preserve original SCI value |
| Valid | No | Insert model prediction after inverse normalization |
| Invalid | Either | Preserve invalid status |

### 8.3 FITS writer

`write_recovered_fits()` creates a new FITS product while retaining copies of the original HDUs.

Additional extensions include:

| Extension | Purpose |
|---|---|
| `SCI_DAMAGED` | Simulated received science image |
| `SCI_RECOVERED` | Reconstructed science image |
| `CHUNK_RECEIVED` | Application-level received mask |
| `RECOVERY_MASK` | Originally valid missing pixels reconstructed by the model |

The recovery headers record:

- Model name.
- Random seed.
- Requested loss ratio.
- Tile size.
- Tile overlap.
- Asinh normalization scale.

The writer refuses to overwrite an existing recovery product and writes through a temporary file before moving it into the final output location.

Original SCI and WHT HDUs are retained. Reconstructed pixels do not receive invented WHT values.

## 9. Stage A — Full-Observation Reconstruction

Stage A evaluated all three models across 25 frozen test observations.

| Item | Result |
|---|---:|
| Test observations | 25 |
| Models | 3 |
| Recovered FITS products | 75 |
| Independent integrity audit | Passed |

The evaluated models were U-Net, NAFNet and Restormer.

The full-observation inference and FITS recovery entry point is:

`scripts/recover_hags_observation.py`

Existing Stage A products must remain unchanged.

## 10. Stage B — Scientific Source-Level Evaluation

Stage B evaluates reconstruction quality at the astronomical source level rather than relying exclusively on image-pixel metrics.

The completed workflow includes:

- Reference source detection and catalogue construction.
- Fixed source geometry.
- Source-level photometry.
- Per-observation comparisons.
- Subgroup and brightness-stratified analysis.
- Coverage and source-flag analysis.
- Comparison of original, damaged and recovered science measurements.

The reported evaluation covers 41,525 detected sources across the 25 frozen test observations.

Research report:

`reports/stage_b_research_package/STAGE_B_RESEARCH_RESULTS.md`

Stage B evaluates the frozen reconstruction results. It does not authorize model tuning against the test observations.

## 11. Stage C — Model Disagreement and Quality Control

Stage C uses the 24-observation validation split.

Its purpose is to investigate whether disagreement between models can help identify reconstruction regions that deserve additional review.

### 11.1 Pixel-level disagreement

Pixel disagreement is computed using the population standard deviation across U-Net, NAFNet and Restormer predictions.

Validation findings:

- Mean Spearman correlation with ensemble absolute error: -0.02273.
- Mean ROC-AUC: 0.5021.
- Mean precision in the highest uncertainty decile: approximately 9.2%.

This result does not support pixel-level disagreement as a useful per-pixel error indicator.

### 11.2 Chunk-level disagreement

Pixel disagreement is aggregated over original 32 × 32 transmission chunks.

Mean disagreement:

- Ensemble-error ROC-AUC: 0.6000.
- Mean individual-model-error ROC-AUC: 0.6263.

P90 disagreement:

- Ensemble-error ROC-AUC: 0.6107.
- Mean individual-model-error ROC-AUC: 0.6363.

This represents a modest chunk-level ranking signal, not calibrated uncertainty.

### 11.3 Model-specific analysis

Mean disagreement ROC-AUC:

| Target model | Mean ROC-AUC |
|---|---:|
| U-Net | 0.70836 |
| NAFNet | 0.60942 |
| Restormer | 0.59232 |
| Ensemble | 0.59998 |

The strongest association is with U-Net reconstruction errors.

### 11.4 Selective routing

Disagreement-guided replacement of U-Net predictions with Restormer predictions improved upon the all-U-Net baseline.

However, adaptive routing did not outperform fixed Restormer.

Fixed Restormer remains the selected reconstruction baseline.

### 11.5 Expanded-context inference

The frozen Restormer checkpoint was evaluated with larger inference tiles.

| Tile / overlap | Mean SCI MAE reduction | Observations improved |
|---|---:|---:|
| 256 / 64 | Reference | Reference |
| 384 / 96 | -2.319162% | 3 / 24 |
| 512 / 128 | -4.014043% | 1 / 24 |

Both larger configurations generally worsened validation reconstruction.

The 256 / 64 configuration remains selected for the existing checkpoint.

### 11.6 Operational QC export

QC outputs are stored under:

`reports/stage_c_uncertainty/quality_control_v1/`

Files:

- `qc_chunks_ranked.csv`
- `qc_observation_summary.csv`
- `qc_summary.json`

The export includes:

- 24 validation observations.
- 119,865 eligible chunks.
- 11,998 priority chunks.
- 29,973 review chunks.

Chunks are ranked independently within each observation using mean three-model disagreement.

The ranking does not use ground-truth error columns.

QC flags are relative review-priority indicators. They are not calibrated probabilities, verified errors or automatic instructions to replace reconstructed pixels.

Full report:

`reports/stage_c_uncertainty/STAGE_C_FINAL_REPORT.md`

## 12. Repository Structure

| Module | Responsibility |
|---|---|
| `data/` | FITS loading, manifests, datasets and split validation |
| `degradation/` | Image corruption and missing-chunk masks |
| `transmission/` | Chunk geometry and validity metadata |
| `models/` | U-Net, NAFNet, Restormer and architecture factory |
| `training/` | Training objectives and optimization |
| `inference/` | Checkpoint loading, tiled inference and FITS recovery |
| `recovery/` | Validity-aware reconstruction and assembly |
| `metrics/` | Image metrics and communication accounting |
| `uncertainty/` | Disagreement-related utilities |
| `visualization/` | Reusable visualization functions |
| `app/` | Early Streamlit application scaffold |

Other important directories:

- `configs/`: experiment configurations.
- `scripts/`: training, recovery and evaluation entry points.
- `tests/`: automated tests.
- `reports/`: scientific research results.
- `checkpoints/`: trained model checkpoints.

## 13. Application and Demonstration Status

The core reconstruction and research pipeline is implemented.

However, `src/astrorecover/app/streamlit_app.py` remains an early Streamlit scaffold. It is not yet an integrated dashboard for trained-model full-observation recovery.

`scripts/astrorecover_single_patch_demo.py` is an intentionally overfit single-patch U-Net demonstration. It must not be presented as the primary trained-checkpoint inference pipeline or as scientific validation performance.

The authoritative full-observation recovery entry point is:

`scripts/recover_hags_observation.py`

A complete integrated multi-page research dashboard remains future work.

## 14. Reproducibility and Research Integrity

The project uses configuration-driven experiments, deterministic seeds, frozen split files and experiment metadata.

The latest recorded automated test result is:

- 42 tests passed.
- One expected PSNR divide-by-zero warning for a perfect-match test.

Run the test suite using:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Research rules:

1. Do not modify frozen Stage A outputs.
2. Do not tune using the frozen test split.
3. Do not treat missing SCI values as genuine zero measurements.
4. Do not reconstruct originally invalid pixels.
5. Do not invent WHT values.
6. Do not describe disagreement as calibrated uncertainty.
7. Do not claim adaptive routing outperforms fixed Restormer.
8. Preserve original FITS data and metadata.
9. Distinguish measured findings from hypotheses and future work.

## 15. Limitations and Future Work

Remaining development opportunities include:

- Full Streamlit integration with trained-model inference.
- Interactive FITS visualization and recovery controls.
- Further independent scientific validation.
- Calibration of uncertainty estimates.
- Hallucination and source-structure preservation analysis.
- Real sender/receiver network experiments.
- Additional training experiments justified by validation evidence.

These are future extensions, not currently validated capabilities.

## 16. Research Conclusion

AstroRecoverAI combines validity-aware astronomical image reconstruction with source-level scientific evaluation and experimental disagreement-based quality control.

Stage A established full-observation reconstruction across the frozen test observations.

Stage B evaluated the scientific reliability of reconstructed source measurements.

Stage C investigated disagreement-based error ranking, selective routing and expanded-context inference. It found a modest chunk-level ranking signal but did not establish calibrated uncertainty or improvement over fixed Restormer.

The selected reconstruction baseline remains compact Restormer with 256 × 256 inference tiles and 64-pixel overlap.

AstroRecoverAI is therefore a reproducible scientific-image reconstruction research system with an implemented full-observation FITS recovery pipeline and a separate experimental quality-control layer.
