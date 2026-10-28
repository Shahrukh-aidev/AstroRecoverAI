# Architecture and module boundaries

## Intended pipeline

1. **Load**: read a conventional image or, optionally, a calibrated FITS image.
2. **Prepare**: validate dimensions/ranges and document normalization.
3. **Degrade / transmit**: generate controlled corruption or divide the image into application-level chunks; select chunk IDs that are lost.
4. **Receive**: assemble available chunks while keeping a missing-data mask and chunk metadata.
5. **Restore**: initially use simple baselines and a small U-Net; later benchmark NAFNet and Restormer for suitable degradation tasks.
6. **Assess**: compute standard image metrics where a valid reference is available, per-region uncertainty, and task-specific scientific checks.
7. **Request**: select chunks according to a defined policy and explicit quality/budget target.
8. **Audit**: preserve input, model/policy version, requested chunk IDs, metrics and run configuration.

## Folder responsibilities

- `data/`: input readers and split/manifest utilities. Source files are not stored in Git.
- `degradation/`: synthetic corruption transforms only. Each transform must have deterministic behavior under a recorded seed.
- `transmission/`: chunk geometry, missing IDs and receiver assembly. Keep application image tiles separate from real network packets.
- `models/`: neural architectures only; avoid embedding dataset or GUI logic in a model class.
- `uncertainty/`: uncertainty estimates and calibration utilities. A missing-data mask is a marker of absent observation, not a calibrated probability by itself.
- `recovery/`: retransmission decision policies. Evaluation-only ground truth must never be used by a live policy.
- `metrics/`: pure functions for quality and cost calculations.
- `app/`: visualization and user interaction; no essential scientific logic should live only in the GUI.

## Important scientific limits

- Re-degrading a reconstruction and matching the received image is a useful consistency check, but not proof the reconstruction is unique or free from hallucinated details.
- PSNR, SSIM and perceptual metrics do not independently establish scientific fidelity.
- RGB photography benchmarks and calibrated astronomy FITS products are different domains and require separate evaluation protocols.
- Any proposed Scientific Fidelity Score must be defined, justified and tested against known errors before it is used as a headline result.
