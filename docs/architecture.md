# AstroRecoverAI architecture

## 1. Scope and implemented pipeline

AstroRecoverAI studies receiver-side recovery of originally valid astronomical image pixels that are missing after simulated application-level chunk loss. The current scientific experiment uses selected HAGS Hubble ACS F606W FITS observations.

The implemented research path is:

1. **Load:** read HAGS FITS observations and their SCI/WHT arrays.
2. **Determine original validity:** derive `V` from finite SCI, finite WHT and positive WHT.
3. **Normalize:** apply the documented asinh transform to originally valid SCI pixels.
4. **Prepare validity metadata:** encode the validity mask using the versioned `bitpacked_crc32_v1` side-channel packet format.
5. **Simulate transmission loss:** partition the patch into application-level chunks and generate a deterministic missing-chunk pattern.
6. **Receive:** construct the received image `Y`, received mask `R`, and original-validity map `V`.
7. **Restore:** apply one of the compact U-Net, NAFNet or Restormer models.
8. **Assemble and assess:** preserve received values, predict missing valid values, keep originally invalid pixels excluded, and calculate metrics only on the declared evaluation mask.

The current evaluated path is patch-based (256 × 256 patches). Full-observation tiled inference and complete reconstructed FITS output are future work.

## 2. Scientific data contract

Let `SCI` denote the science array and `WHT` the weight array. The original-validity mask is:

\[
V_{ij}=\operatorname{finite}(SCI_{ij})\land\operatorname{finite}(WHT_{ij})\land(WHT_{ij}>0).
\]

The configured normalization is:

\[
X=\operatorname{asinh}(SCI/s), \qquad SCI=s\sinh(X),
\]

where the current experiment uses `s = 0.01584292672164738`. Only originally valid SCI pixels are transformed; invalid values are zero-filled in the normalized target tensor and excluded from the reconstruction loss.

### Receiver inputs

The primary model input is a three-channel tensor:

\[
[Y,R,V].
\]

- `Y`: normalized SCI values at received positions; unavailable values are zero-filled.
- `R`: received-pixel mask (`1` for received chunks/pixels).
- `V`: original-validity mask made available through the validity metadata path.

The output is a one-channel prediction `X_hat` in normalized asinh space.

### Reconstruction objective

The missing-valid mask is:

\[
M=V(1-R).
\]

The training loss is masked L1:

\[
L_{missing}=\frac{\sum_{ij}M_{ij}|\hat X_{ij}-X_{ij}|}{\sum_{ij}M_{ij}}.
\]

A batch with no missing-valid pixels is rejected. This objective does not train the model to invent values for originally invalid pixels.

### Receiver assembly rules

| Pixel state | Required behavior |
|---|---|
| `V=1, R=1` | Preserve the received SCI value exactly. |
| `V=1, R=0` | Insert the model prediction after inverse normalization. |
| `V=0` | Keep the pixel marked invalid; do not infer a sky value. |

The evaluation scripts check exact preservation for received pixels and zero/excluded treatment for invalid pixels in their normalized patch artifact. A production FITS writer still needs to preserve source HDUs and metadata explicitly.

## 3. Validity metadata side-channel

The validity metadata format is versioned and bit-packed (`bitpacked_crc32_v1`). Its packet includes observation identity and dimensions, payload length and CRC32 validation. The receiver decodes the packet to recover `V` and checks that it agrees with the SCI/WHT-derived validity mask for the sampled crop.

CRC32 detects accidental corruption; it is not authentication or protection against malicious modification. A deployed system would need authenticated identity and a protected communication channel.

The current experiment treats the validity side-channel as reliable and includes its byte cost in the communication accounting configuration. A full-observation communication study must serialize one full-resolution validity mask per observation, not charge one full-observation packet for every training patch.

## 4. Chunk-loss simulation

The current patch experiment uses:

- Patch size: 256 × 256 pixels.
- Application chunk size: 32 × 32 pixels.
- Configured loss ratio: 0.30.
- Deterministic sample/mask seeds derived from the experiment seed, epoch policy and sample index.

A 256 × 256 patch contains 8 × 8 = 64 chunks. The generator selects 19 missing chunks in the configured example, an actual ratio of 19/64 = 29.6875%.

This is application-level chunk loss simulation. It is not a real transport-layer packet-loss experiment and does not measure throughput, latency, congestion or retransmission behavior on a live network.

## 5. Restoration models

All models implement the same HAGS interface: three input channels `[Y,R,V]`, one normalized SCI output channel, and the same missing-valid-pixel masked L1 objective.

### U-Net

A compact encoder-decoder CNN with skip connections. The HAGS experiment uses `base_channels=8`.

### NAFNet

A compact NAFNet-style restoration model. The current HAGS configuration uses width 16, encoder block counts `[1,1,1]`, one middle block and decoder block counts `[1,1]`. Its evaluated checkpoint contains 96,193 trainable parameters. It is a compact adaptation, not a claim to reproduce every configuration from the original NAFNet benchmark.

### Restormer

A compact four-level Restormer-style model with MDTA and GDFN components. The current HAGS configuration uses dimension 16, one block at each level, heads `[1,2,4,8]`, and one refinement block. Its evaluated checkpoint contains 727,208 trainable parameters. It is a reduced adaptation for 256 × 256 patches and an 8 GB GPU, not the full original benchmark configuration.

## 6. Module boundaries

- `data/`: FITS/HAGS loading, manifests, validity-aware patch dataset and split validation.
- `degradation/`: deterministic image degradation and chunk masks.
- `transmission/`: chunk geometry and validity metadata serialization/decoding.
- `models/`: model architectures and architecture factory; no dataset or GUI logic.
- `training/`: optimization, masked loss, validation and resumable checkpoint handling.
- `recovery/`: receiver assembly and recovery-policy utilities.
- `metrics/`: image-quality and communication byte-accounting functions.
- `visualization/`: reusable plotting helpers.
- `app/`: Streamlit interaction and display layer; scientific logic should remain in reusable modules.

## 7. Evaluation path and outputs

The three evaluation scripts load the best validation-selected checkpoint and evaluate the same deterministic test-patch set. Each writes a `summary.json`, `sample_metrics.csv` and `test_predictions.npz` under `outputs/evaluation/`.

The consolidated comparison is stored under `reports/final_comparison/`:

- `three_model_aggregate_comparison.csv`
- `three_model_sample_comparison.csv`
- `per_patch_baseline_wins.csv`

The exact patch keys (observation filename, origin coordinates and sample index) were checked across U-Net, NAFNet and Restormer. The baseline metrics, validity counts and missing-valid pixel counts also matched.

## 8. Not yet implemented or validated

- Sliding-window inference over complete FITS observations with overlap blending.
- A FITS product writer that adds reconstructed data/flags while preserving original HDUs, WCS and provenance.
- Comprehensive aperture-photometry, source-detection, morphology and PSF validation.
- Uncertainty calibration and hallucination detection.
- Real sender/receiver transport tests and measured network performance.
- Fully integrated multi-page GUI for FITS exploration, transmission simulation, restoration, evaluation and export.

These are planned development tasks, not completed capabilities.
