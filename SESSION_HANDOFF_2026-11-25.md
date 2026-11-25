# AstroRecoverAI — Current Project Handoff

Date: 25 November 2026
Repository: https://github.com/Shahrukh-aidev/AstroRecoverAI
Branch: main
Latest Stage C commit: 52d5772
Previous Stage B commit: a9ffb7f

## 1. Project Objective

AstroRecoverAI is a scientific-image reconstruction system for recovering
missing regions in Hubble Advanced Camera for Surveys (ACS) astronomical
images from the HAGS F606W dataset.

The project combines:
- Scientific FITS data processing.
- Deep-learning image reconstruction.
- Model comparison and evaluation.
- Source-level astronomical photometry.
- Experimental model-disagreement analysis.
- Quality-control prioritization.

## 2. Dataset and Scientific Data Contract

Dataset:
- 164 observations.
- Training: 115.
- Validation: 24.
- Test: 25.

Input format: FITS.

Important data conventions:
- SCI contains the science image.
- WHT is used for validity determination only.
- Validity requires finite SCI, finite WHT, and WHT > 0.
- Missing regions are represented by NaN in damaged SCI.
- Missing chunks are 32x32 pixels.
- The requested missing fraction is 30%.
- Chunk placement uses a deterministic seed and global row-major grid.
- Recovery is evaluated only on valid missing pixels.
- Original received SCI values must remain unchanged.
- Original invalid pixels must remain untouched.
- Do not invent reconstructed WHT values.

Normalization:
y = asinh(x / scale)
x = scale * sinh(y)

Scale: 0.01584292672164738
Physical unit: ELECTRONS/S.

The frozen test split must not be used for experimental tuning.

## 3. Models

Three reconstruction architectures:

1. U-Net
   - Encoder-decoder architecture.
   - Multiscale feature extraction and skip connections.

2. NAFNet
   - Image-restoration architecture.
   - Uses simplified activation-free building blocks.

3. Restormer
   - Efficient Transformer-based image-restoration architecture.
   - Uses MDTA and GDFN.
   - Compact four-level configuration.
   - 727,208 parameters in the evaluated checkpoint.

Selected fixed inference configuration:
- Model: Restormer.
- Tile size: 256.
- Overlap: 64.
- Stride: 192.

The existing checkpoint is frozen for the reported experiments.

## 4. Stage A — Reconstruction

Completed:
- 25 frozen test observations.
- U-Net, NAFNet, and Restormer evaluated.
- 75 reconstructed FITS products.
- Independent integrity audit passed.

Existing outputs must not be overwritten.

## 5. Stage B — Scientific Evaluation

Completed:
- Source detection and reference geometry.
- Source-level photometry.
- Comparison of reconstruction outputs.
- Per-observation and subgroup-level analysis.
- Scientific research package.

Evaluated 41,525 detected sources across the frozen test observations.

Research report:
reports/stage_b_full/research_package/STAGE_B_RESEARCH_RESULTS.md

Stage B is an evaluation of scientific reliability, not permission
to tune models against the frozen test observations.

## 6. Stage C — Uncertainty and Quality Control

Completed using the 24-observation validation split.

Main experiments:
- Pixel-level model disagreement.
- Original 32x32 chunk-level disagreement.
- Targeting-budget evaluation.
- Model-specific chunk-error analysis.
- Leave-one-model-out diagnostics.
- Selective model routing.
- Fixed-model versus adaptive comparison.
- Expanded-context Restormer inference.
- Operational QC export.

Important findings:

Pixel-level disagreement:
- Mean Spearman correlation: -0.02273.
- Mean ROC-AUC: 0.5021.
- Not useful as a per-pixel error estimator.

Chunk-level disagreement:
- Mean disagreement ensemble-error AUC: 0.6000.
- P90 disagreement ensemble-error AUC: 0.6107.
- Mean disagreement individual-model-error AUC: 0.6263.
- P90 disagreement individual-model-error AUC: 0.6363.

Model-specific mean disagreement AUC:
- U-Net: 0.70836.
- NAFNet: 0.60942.
- Restormer: 0.59232.
- Ensemble: 0.59998.

Adaptive routing:
- Improves over the weaker U-Net baseline.
- Does not outperform fixed Restormer.

Expanded-context inference:
- 384/96: mean SCI MAE change -2.319162%.
- 512/128: mean SCI MAE change -4.014043%.
- Larger tiles are rejected for the existing checkpoint.

Selected baseline remains Restormer 256/64.

### Stage C quality-control export

Directory:
reports/stage_c_uncertainty/quality_control_v1/

Files:
- qc_chunks_ranked.csv
- qc_observation_summary.csv
- qc_summary.json

Statistics:
- 24 validation observations.
- 119,865 eligible chunks.
- 11,998 priority chunks.
- 29,973 review chunks.

Interpretation:
Disagreement flags are relative review-priority indicators.
They are not calibrated probabilities or verified reconstruction errors.
They must not trigger automatic pixel replacement.

Full report:
reports/stage_c_uncertainty/STAGE_C_FINAL_REPORT.md

## 7. Testing and Reproducibility

Latest verification:
- 42 tests passed.
- Selected Stage C scripts passed py_compile.
- Stage C changes committed and pushed.

Test command:

python -m pytest -q

## 8. Repository Documentation

Existing documentation:
- README.md
- docs/architecture.md
- docs/dataset_policy.md
- docs/experiment_protocol.md
- docs/stage_a_full_observation.md
- docs/VALIDITY_METADATA_PROTOCOL.md
- docs/github_setup.md
- docs/git_workflow.md

Audit these documents against the final implementation before editing.
Avoid duplicate or contradictory documentation.

## 9. Hardware and Development Environment

Research/inference workstation:
- Windows 10.
- Two NVIDIA RTX 2080 SUPER GPUs.
- Python virtual environment under .venv.
- CUDA-enabled PyTorch.

Development laptop:
- Arch Linux KDE.

Project directory on workstation:
C:\AstroRecoverAI

## 10. Next Priorities

Priority 1 — Documentation:
- Audit architecture.md against actual source code.
- Update README.md with final Stage A/B/C status.
- Explain all three models and the actual inference pipeline.
- Document installation and reproducibility commands.
- Link the scientific research reports.

Priority 2 — Research presentation:
- Prepare the final research narrative.
- Create architecture and pipeline diagrams.
- Prepare comparative metrics and result visualizations.
- Clearly communicate experimental limitations.

Priority 3 — Demonstration:
- Inspect the existing application and inference interfaces first.
- Build a reliable demonstration workflow.
- Show original, damaged, and reconstructed FITS images.
- Compare the three model outputs.
- Show source-level scientific evaluation.
- Display QC flags without claiming calibrated uncertainty.

Priority 4 — Repository:
- Keep generated FITS and large temporary outputs out of Git.
- Preserve reports and reproducibility scripts.
- Keep the frozen test split untouched.
- Verify GitHub synchronization after every commit.

## 11. Non-Negotiable Research Rules

1. Never modify the frozen Stage A outputs.
2. Never tune using the frozen test split.
3. Never treat missing SCI values as genuine zero measurements.
4. Never interpret WHT as a reconstructed uncertainty map.
5. Never claim calibrated uncertainty without calibration evidence.
6. Never claim adaptive routing beats fixed Restormer.
7. Preserve reproducibility, source geometry, and experimental records.
8. Distinguish measured results from proposed future work.

## 12. Current Git Milestones

Stage B:
a9ffb7f feat: add Stage B scientific evaluation and research results

Stage C:
52d5772 feat: complete Stage C uncertainty and quality control

Both commits were pushed to origin/main.

The next session should focus on documentation, presentation,
and demonstration preparation, not unnecessary model experiments.

