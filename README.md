<div align="center">

# AstroRecover AI

### Recovering scientific imagery under simulated data loss

A research prototype for studying how image chunk loss, retransmission policies, and deep-learning-based restoration can work together when scientific images are degraded during transmission.

**Status: Early prototype · CPU-compatible · Research in progress**

</div>

---

## Why this project exists

Scientific images can be large, and transmission failures can leave parts of an image unavailable. AstroRecover AI provides an experimental environment to simulate missing image chunks, measure image-quality degradation, and test recovery strategies.

The central research question is:

> Can a recovery system preserve useful scientific image quality while requesting fewer bytes than simply retransmitting every missing chunk?

That question is still under investigation. The current baseline requests all missing chunks and verifies exact recovery after retransmission; it does **not** yet demonstrate retransmission savings.

## Current baseline

The first end-to-end smoke test uses a synthetic 256 × 256 RGB image and 32 × 32 pixel chunks.

| Measurement | Example run |
|---|---:|
| Random seed | `42` |
| Total chunks | `64` |
| Missing chunks | `19` |
| Actual missing-chunk ratio | `29.69%` |
| Missing payload | `58,368 bytes` |
| Missing payload requested again | `100%` |
| PSNR before retransmission | `14.90 dB` |
| SSIM before retransmission | `0.658` |
| Exact recovery after retransmission | `Yes` |

These values are from one reproducible smoke test, not a scientific benchmark. The infinite PSNR after exact recovery is expected when the image reconstruction has zero error.

## Research roadmap

- [x] Simulate image chunking and missing-chunk loss
- [x] Retransmit missing chunks and verify exact reconstruction
- [x] Add initial PSNR and SSIM measurements
- [x] Add a test suite for the baseline components
- [ ] Establish benchmark datasets and repeatable train/validation/test splits
- [ ] Train and evaluate the U-Net restoration baseline
- [ ] Implement and compare selective retransmission policies
- [ ] Evaluate the trade-off between image quality and retransmission bytes
- [ ] Validate on suitable scientific imagery, including astronomical data where appropriate
- [ ] Document experiments, limitations, and reproducible results

Checkboxes reflect the current project state and should be updated only when each item is actually verified.

## Project structure

```text
AstroRecoverAI/
├── configs/          # Default experiment configuration
├── data/             # Dataset locations; large datasets are not committed
├── docs/             # Architecture, dataset policy, and experiment protocol
├── outputs/          # Local experiment outputs (not source-controlled)
├── reports/          # Figures and generated reports
├── scripts/          # Runnable scripts, including the MVP smoke test
├── src/astrorecover/ # Project source code
│   ├── data/         # Image I/O, datasets, and splits
│   ├── degradation/  # Chunk-loss and image-corruption simulation
│   ├── metrics/      # Image-quality metrics
│   ├── models/       # Neural-network model components
│   ├── recovery/     # Recovery and retransmission policies
│   ├── training/     # Training code
│   ├── transmission/ # Chunking and transmission simulation
│   └── uncertainty/  # Initial uncertainty-related components
└── tests/            # Unit tests
```

## Setup on Linux

The commands below use the CPU-only PyTorch wheels, which avoid downloading the NVIDIA CUDA runtime stack. CPU mode is sufficient for smoke tests; deep-learning training will be slower than on a compatible GPU.

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate

# 2. Install CPU-only PyTorch first
python -m pip install --upgrade pip
python -m pip install torch torchvision \
  --index-url https://download.pytorch.org/whl/cpu

# 3. Install the remaining project and development dependencies
python -m pip install -r requirements.txt -r requirements-dev.txt

# 4. Install the project in editable mode
python -m pip install -e .
```

If PyTorch and Torchvision are already installed in CPU mode, do not reinstall them unless you need to recreate the environment.

## Run the baseline

```bash
python scripts/run_mvp.py --loss-ratio 0.30 --tile-size 32 --seed 42
```

The script prints a JSON summary including the number of missing chunks, payload sizes, image-quality metrics, requested chunk IDs, and whether exact recovery was achieved.

## Run tests

```bash
python -m pip check
python -m pytest -q
```

## Team workflow

1. Create a focused branch for each task instead of committing experiments directly to `main`.
2. Pull the latest `main` before starting work.
3. Keep commits small and descriptive.
4. Open a pull request for changes that affect shared interfaces, metrics, model behavior, or experiment methodology.
5. Record seeds, configuration, dataset splits, and results so experiments can be repeated.

Suggested initial ownership areas:

- **Model and integration:** U-Net, training loop, and end-to-end recovery integration.
- **Transmission:** chunk-loss simulation, retransmission policy, and payload accounting.
- **Data and evaluation:** dataset preparation, metrics, experiment records, and documentation.

Agree on interfaces before two people edit the same module. Git is a collaboration tool, not a telepathic merge-conflict resolver.

## Data and research integrity

- Do not commit private, licensed, or very large datasets unless their license explicitly permits it and the team has agreed to do so.
- Keep experiment outputs and trained checkpoints out of Git unless a small, intentional artifact is needed for reproducibility.
- Report baseline results separately from trained-model results.
- Compare against a clear baseline and disclose failure cases as well as improvements.
- Do not describe simulated results as validated performance on real telescope or scientific data.

## Limitations

AstroRecover AI is an early research prototype. The current smoke test demonstrates simulated chunk loss and exact recovery by retransmitting every missing chunk. It does not yet prove selective retransmission savings, scientific fidelity on real datasets, or improved restoration from a trained U-Net.

## License

See [`LICENSE`](LICENSE) for the project's license.

---

<div align="center">

Built for reproducible experimentation in scientific-image recovery.

</div>
