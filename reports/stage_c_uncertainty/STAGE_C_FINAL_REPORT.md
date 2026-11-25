# AstroRecoverAI — Stage C Final Experimental Report

## 1. Objective

Investigate whether disagreement between U-Net, NAFNet, and Restormer can support uncertainty-aware reconstruction, selective refinement, or quality-control prioritization.

All experiments in this report use the 24-observation validation split. The frozen Stage A test split and its recovery products were not used or modified.

## 2. Experimental setup

- Dataset: HAGS Hubble F606W observations.
- Validation observations: 24.
- Models: U-Net, NAFNet, Restormer.
- Reconstruction baseline: Restormer, 256x256 tiles, 64-pixel overlap.
- Chunk size: 32x32 pixels.
- Minimum valid reconstructed pixels per eligible chunk: 128.
- Disagreement: population standard deviation across three model predictions in normalized asinh SCI space.
- No model retraining during the reported experiments.

## 3. Pixel-level disagreement

Pixel-level disagreement was evaluated against known validation reconstruction errors.

Results:
- Mean Spearman correlation with ensemble absolute error: -0.02273.
- Mean ROC-AUC for identifying the highest-error pixels: 0.5021.
- Mean precision in the highest uncertainty decile: 9.2%, approximately the random baseline.

Conclusion:

Pixel-level disagreement does not provide a useful per-pixel error indicator in this experiment. It is not suitable as calibrated pixel uncertainty.

## 4. Chunk-level disagreement

Disagreement was aggregated over original 32x32 transmission chunks.

Mean disagreement:
- Ensemble chunk-error ROC-AUC: 0.59998.
- Mean individual-model-error ROC-AUC: 0.62630.

P90 disagreement:
- Ensemble chunk-error ROC-AUC: 0.61068.
- Mean individual-model-error ROC-AUC: 0.63628.

The chunk-level ranking signal is better than pixel-level disagreement, but remains modest and inconsistent. It does not establish calibrated uncertainty.

## 5. Targeting-budget evaluation

At a 25% review budget, mean disagreement achieved:
- Ensemble-error precision: 15.51%.
- Recall of high-error ensemble chunks: 38.75%.
- Precision lift over the approximately 10% prevalence: 1.55x.
- Selected-to-overall mean error ratio: 0.943.
- 21 of 24 observations had precision lift above one.
- Only 4 of 24 observations had higher mean error in selected chunks than across all eligible chunks.

Conclusion:

Disagreement can prioritize some high-error chunks, but the selected chunks do not consistently have higher average error. It should be used as a review signal, not an automatic repair decision.

## 6. Model-specific disagreement

Mean disagreement ROC-AUC for ranking individual model errors:

| Target model | Mean ROC-AUC |
|---|---:|
| U-Net | 0.70836 |
| NAFNet | 0.60942 |
| Restormer | 0.59232 |
| Ensemble | 0.59998 |

The strongest disagreement signal is associated with U-Net errors. The signal is substantially weaker for NAFNet, Restormer, and ensemble errors.

Leave-one-model-out diagnostics also indicate that much of the full disagreement signal is associated with U-Net deviation from its peers. Peer-only disagreement is weaker.

## 7. Selective model routing

Disagreement-guided replacement of U-Net predictions with Restormer predictions outperformed random replacement.

At a 25% replacement budget:
- Guided SCI MAE reduction relative to all-U-Net: 16.075%.
- Random replacement SCI MAE reduction: 4.64%.
- Guided advantage over random: approximately 11.43 percentage points.
- Guided strategy beat the random average on all 24 observations.

However, comparison against fixed model baselines showed that adaptive routing did not beat fixed Restormer.

Fixed SCI MAE macro averages:
- U-Net: 0.02448244.
- NAFNet: 0.01969437.
- Restormer: 0.01900346.
- Peer mean: 0.01905907.
- Ensemble: 0.01979638.

The best inspected adaptive configuration was approximately 1.37% worse than fixed Restormer and did not beat it on any validation observation.

Conclusion:

Selective routing improves over a weaker U-Net baseline, but does not establish an improvement over the best fixed model.

## 8. Expanded-context Restormer inference

The existing frozen Restormer checkpoint was evaluated using larger inference tiles.

| Configuration | Mean SCI MAE reduction | Observations improved |
|---|---:|---:|
| 256 / 64 baseline | Reference | Reference |
| 384 / 96 | -2.319162% | 3 / 24 |
| 512 / 128 | -4.014043% | 1 / 24 |

Mean asinh MAE reductions:
- 384 / 96: -0.223765%.
- 512 / 128: -0.243157%.

Conclusion:

Larger inference tiles worsened reconstruction on nearly all validation observations. The existing 256 / 64 configuration remains the selected inference configuration.

This experiment does not establish that larger-context architectures are inherently worse. It only rejects changing inference tile size for the current checkpoint.

## 9. Quality-control export

Operational QC artifacts were generated under:

reports/stage_c_uncertainty/quality_control_v1/

Outputs:
- qc_chunks_ranked.csv
- qc_observation_summary.csv
- qc_summary.json

Export statistics:
- 24 validation observations.
- 119,865 eligible chunks.
- 11,998 priority chunks in the per-observation top 10%.
- 29,973 review chunks in the per-observation top 25%.

Ranking uses mean three-model disagreement. Validation ground-truth error columns are excluded from the operational ranking procedure.

Chunk coordinates use zero-based pixel coordinates with exclusive end bounds.

These flags are relative model-disagreement indicators. They are not calibrated probabilities, verified errors, or automatic instructions to alter reconstructed pixels.

## 10. Final Stage C decisions

1. Retain fixed Restormer as the primary reconstruction model.
2. Retain 256x256 inference tiles with 64-pixel overlap.
3. Reject expanded-context inference for the existing checkpoint.
4. Do not claim calibrated pixel-level or chunk-level uncertainty.
5. Retain chunk disagreement as an experimental quality-control prioritization signal.
6. Do not automatically replace reconstructed pixels based only on disagreement.
7. Preserve original SCI and WHT values and existing Stage A products.
8. Keep the frozen test split untouched until the final evaluation protocol is approved.

## 11. Overall conclusion

Stage C investigated model disagreement, error ranking, targeting budgets, selective model routing, and expanded-context inference.

The strongest result is a modest chunk-level error-ranking signal, particularly for identifying U-Net failures. However, adaptive refinement did not outperform fixed Restormer, and larger inference tiles degraded validation performance.

The practical outcome is a reproducible validation-derived quality-control export while retaining the strongest fixed reconstruction baseline.

Stage C is an experimental quality-control contribution, not a claim of calibrated uncertainty or universally improved reconstruction.
