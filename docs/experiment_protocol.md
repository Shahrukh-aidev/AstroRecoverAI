# Experiment protocol

## Every experiment must record

- Experiment ID, date, Git commit hash and owner.
- Dataset/source version and split manifest.
- Model and checkpoint identifier, if applicable.
- Image preprocessing and intensity ranges.
- Degradation type, severity, tile size and random seed.
- Evaluation metrics, number of evaluated images and hardware/runtime where relevant.
- Results, failure examples and known limitations.

## Baseline sequence

1. Verify chunk split/reassembly with zero loss; the reconstructed image must exactly match the input.
2. Simulate fixed-seed chunk loss and calculate the missing fraction.
3. Measure the incomplete placeholder image against the reference.
4. Request all missing chunks and verify exact recovery; this is a correctness baseline, not a savings result.
5. Add a documented image restoration baseline and evaluate only on held-out samples.
6. Add a reconstruction/uncertainty-driven policy; do not use ground truth in policy selection.
7. Sweep policy thresholds or retransmission budgets and report quality-versus-bytes curves.
8. Perform ablations and report failures alongside successful examples.

## Required reporting

Report PSNR and SSIM only when a valid aligned reference exists. Add other metrics where justified, but explain their limitations. For retransmission studies report at least: original image bytes, received bytes, requested bytes, retries/requests overhead if simulated, residual missing region, final quality and the chosen policy threshold/budget.

Retransmission reduction must be calculated against a declared baseline. Keep the same loss pattern and evaluation images across compared policies. A reduction claim is not meaningful if the final image quality is materially worse without acknowledging the trade-off.

## Research claims

The 60–80% retransmission reduction described as a stretch target is a hypothesis to test, not a result. Consistency checks do not guarantee hallucination-free reconstruction. The Scientific Fidelity Score needs a pre-declared definition and validation before strong claims are made.
