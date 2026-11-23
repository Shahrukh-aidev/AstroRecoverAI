# Stage A: Full-observation recovery

## Scope

This implementation promotes the existing HAGS-v2 patch models to full-observation inference. It does not retrain or alter model weights. It uses the frozen `data/splits/test.txt` manifest and the existing U-Net, NAFNet and Restormer best checkpoints.

## Observation-level corruption

A single row-major 32x32 chunk grid is generated over the entire SCI array. One fixed seed is used for every model on a given observation, so the architectures receive exactly the same loss pattern. Tile starts use a stride of 192 pixels (256 tile size minus 64 overlap), which is divisible by the 32-pixel application chunk size. This keeps the model's local chunk grid aligned with the observation-level chunk grid.

## Model input contract

Each tile receives `[Y, R, V]`:

- `Y`: normalized SCI values for received pixels; zero for missing or originally-invalid pixels.
- `R`: application-level chunk received mask, independent of original SCI/WHT validity.
- `V`: CRC/SHA-verified original SCI/WHT validity mask.

The target transform remains `asinh(SCI / 0.01584292672164738)`. The same full-observation validity packet is required for all three architectures and is checked against `finite(SCI) & finite(WHT) & (WHT > 0)`.

## Tiled inference

Tiles are 256x256, overlap by 64 pixels, and are blended with a positive Hann window. Image edges are zero-padded to complete a tile; padded pixels have `R=0` and `V=0`. Only originally-valid missing pixels are copied from blended model predictions.

## FITS output

The source FITS is never modified. The output keeps every original HDU and appends:

- `SCI_DAMAGED`: simulated receiver SCI with all lost-chunk pixels marked NaN.
- `SCI_RECOVERED`: original SCI copied, with only originally-valid missing pixels replaced by predictions.
- `CHUNK_RECEIVED`: uint8 mask, 1 for received chunks.
- `RECOVERY_MASK`: uint8 mask, 1 for pixels actually reconstructed.

Original SCI, WHT and other source HDUs remain present. WHT is not altered or fabricated for reconstructed pixels.

## Pilot command

Run one complete observation through all three models:

```powershell
python scripts/recover_hags_observation.py --model all --tile-batch-size 2
```

The default observation is the first entry in `data/splits/test.txt`. Use `--filename <exact-test-filename>` to choose another frozen test observation. Do not run `--all-test` until the pilot FITS products and integrity results have been inspected.

After the pilot passes:

```powershell
python scripts/recover_hags_observation.py --all-test --model all --tile-batch-size 2
```

## Current metric scope and limitations

The summary reports complete-observation MAE, RMSE, bias, PSNR and missing-region SCI-sum error, all scored only over originally-valid pixels in lost chunks. SSIM and Stage B source-level measurements are not included in this first implementation. The 25 held-out observations remain evaluation-only; they must not be used to tune model weights, preprocessing, or thresholds.
