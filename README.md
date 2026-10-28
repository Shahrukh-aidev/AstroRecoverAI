# AstroRecover AI

**Deep Learning-Based Autonomous Recovery of Degraded Scientific Imagery**

AstroRecover AI is a research project investigating whether degradation-aware image restoration and uncertainty-guided, application-level retransmission can recover useful images while reducing the amount of data requested again.

> Research principle: never claim a reconstruction is scientifically trustworthy merely because it looks sharp.

## Current status

This repository is the **starter scaffold**. It contains a runnable chunk-loss simulation, baseline recovery path, metric utilities, a small U-Net architecture, tests, and project conventions. It does **not** yet contain trained weights, validated uncertainty calibration, NAFNet/Restormer integration, or experimental evidence for retransmission savings. These will be added and evaluated incrementally.

## MVP

The first MVP will:

1. Read a supported image (initially PNG/JPEG; FITS support is optional).
2. Split it into numbered application-level tiles.
3. Simulate a controlled tile-loss ratio using a fixed random seed.
4. Assemble the received image and document which tile IDs are missing.
5. Run a transparent baseline policy that requests missing chunks.
6. Report image quality before and after recovery and account for bytes requested.
7. Save the output image, a missing-tile mask, and a machine-readable JSON report.

The initial all-missing-chunks policy is a correctness baseline, **not** the final selective policy. It is expected to recover all missing chunks and therefore does not demonstrate retransmission reduction versus that same baseline. Later experiments must quantify the image-quality/retransmission trade-off.

## Repository layout

```text
AstroRecoverAI/
├── .github/workflows/tests.yml
├── configs/default.yaml
├── data/                         # datasets are not committed
│   ├── raw/ processed/ interim/
├── docs/                         # design and experiment records
├── outputs/                      # generated images/reports; not committed
├── scripts/run_mvp.py
├── src/astrorecover/
│   ├── app/                      # Streamlit UI (later stage)
│   ├── data/                     # image and FITS loading
│   ├── degradation/              # repeatable corruption functions
│   ├── metrics/                  # PSNR, SSIM and byte accounting
│   ├── models/                   # PyTorch architectures
│   ├── recovery/                 # retransmission policies
│   ├── transmission/             # chunking and loss simulation
│   ├── uncertainty/              # uncertainty interfaces and baselines
│   └── visualization/
└── tests/
```

## Setup on Arch Linux

Use a virtual environment rather than installing project dependencies into system Python.

```bash
sudo pacman -S --needed git python python-pip
cd ~/Projects
unzip ~/Downloads/AstroRecoverAI-starter.zip
cd AstroRecoverAI
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev,ml,ui,astro]'
```

If PyTorch is already working in a separate environment, install this project into that same environment instead of creating a second one. PyTorch installation availability depends on Python and hardware versions; verify using `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`.

## Run the baseline demo

```bash
python scripts/run_mvp.py --loss-ratio 0.30 --tile-size 32 --seed 42
```

Outputs are written to `outputs/demo/` by default. The demo uses a generated synthetic image so it does not require downloading a dataset.

Train the starter U-Net after you have placed clean images in separate training and validation directories (do not randomly split crops from the same source image):

```bash
python -m astrorecover.training.train_unet \
  --train-dir data/processed/train/clean \
  --val-dir data/processed/validation/clean \
  --epochs 20 --patch-size 128
```

The training script creates synthetic degradations on the fly. It expects those directories to contain **clean reference images only**. This starter training pipeline is intentionally simple and must be validated before reporting research results.

Run unit tests:

```bash
pytest
```

Optional Streamlit app:

```bash
streamlit run src/astrorecover/app/streamlit_app.py
```

The Streamlit interface is currently a lightweight placeholder. It will become the interactive GUI after the core pipeline is stable.

## Dataset rules

- Do not commit research datasets, large image archives, trained checkpoints, or generated result folders.
- Download RealBlur from its official source and follow its license/terms.
- Use Hubble products from MAST for scientific-domain validation; retain original FITS arrays and metadata.
- Keep source images and derived artifacts clearly separated.
- Record dataset source/version, split definition, preprocessing, random seed, and degradation parameters.
- Never split near-identical crops from the same source image across training and test splits.

See [`docs/dataset_policy.md`](docs/dataset_policy.md).

## Team workflow

- `main` must remain runnable.
- Create short feature branches; do not all edit the same files on `main`.
- Open a pull request (PR) for changes, run tests, and request one teammate review.
- Make small commits with informative messages.
- Never push `.env` files, API keys, private data, or large datasets.

See [`docs/git_workflow.md`](docs/git_workflow.md) and [`docs/github_setup.md`](docs/github_setup.md) for the exact first-push and teammate workflow.

## Project phases

1. Reproducible chunk-loss simulator and correctness tests.
2. Synthetic degradations and dataset pipeline.
3. Train and benchmark a small U-Net baseline.
4. Evaluate suitable pretrained NAFNet and Restormer models.
5. Add data-consistency checks and uncertainty calibration.
6. Implement uncertainty-guided selective retransmission.
7. Validate on appropriate scientific images and build the final UI.

See [`docs/experiment_protocol.md`](docs/experiment_protocol.md) and [`docs/architecture.md`](docs/architecture.md).

## Academic integrity and claims

Any numerical improvement must come from a recorded experiment on held-out data. The proposed 60–80% retransmission reduction is a stretch target, not a result or a guarantee. PSNR/SSIM alone do not establish scientific fidelity, and re-degradation consistency alone cannot prove absence of hallucination.
