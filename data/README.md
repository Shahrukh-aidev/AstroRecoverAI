# Dataset storage

Do not commit datasets to Git. Place data locally as follows:

- `raw/`: unmodified downloads; never overwrite source files.
- `interim/`: temporary or partially processed files.
- `processed/`: reproducibly derived training/validation/test artifacts.

Create a small metadata manifest for every experiment containing source, license, split, preprocessing, random seed, image shape and degradation parameters. See `docs/dataset_policy.md`.
