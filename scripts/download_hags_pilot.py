from pathlib import Path

import numpy as np
from astropy.table import unique
from astroquery.mast import Observations


# -------------------------------------------------
# Configuration
# -------------------------------------------------

SEED = 42
NUMBER_OF_TARGETS = 27
PILOT_FILES = 3

ROOT = Path("data")
RAW_DIR = ROOT / "raw" / "HAGS"

RAW_DIR.mkdir(parents=True, exist_ok=True)


# -------------------------------------------------
# 1. Discover HAGS observations
# -------------------------------------------------

print("Searching MAST for HAGS...")

observations = Observations.query_criteria(
    provenance_name="hags"
)

print("Observation records:", len(observations))

if len(observations) == 0:
    raise RuntimeError("No HAGS observations returned.")


# -------------------------------------------------
# 2. Retrieve associated data products
# -------------------------------------------------

print("Retrieving associated products...")

products = Observations.get_product_list(observations)

# Keep only the actual HAGS F606W DRZ science images.
filenames = products["productFilename"]

mask = [
    str(name).lower().endswith(
        "_f606w_v1_drz.fits"
    )
    for name in filenames
]

images = products[mask]

# Remove any duplicate filenames.
images = unique(
    images,
    keys="productFilename"
)

print("HAGS science images:", len(images))

if len(images) < NUMBER_OF_TARGETS:
    raise RuntimeError(
        "Fewer image products than expected."
    )

# Verify the expected archive inventory.
if len(images) != 216:
    print(
        "WARNING: Expected 216 images. "
        "Inspect the inventory before proceeding."
    )


# -------------------------------------------------
# 3. Extract target names
# -------------------------------------------------

def extract_target(filename):
    prefix = "_acs_"
    suffix = "_f606w_v1_drz.fits"

    return filename.split(prefix, 1)[1].rsplit(
        suffix, 1
    )[0]


images["TARGNAME"] = [
    extract_target(str(name))
    for name in images["productFilename"]
]

images.sort("TARGNAME")

# Save complete inventory.
images.write(
    RAW_DIR / "hags_full_inventory.csv",
    format="ascii.csv",
    overwrite=True
)


# -------------------------------------------------
# 4. Report total download size
# -------------------------------------------------

if "size" in images.colnames:
    total_bytes = np.sum(images["size"])

    print(
        f"Total image data: "
        f"{total_bytes / (1024 ** 3):.2f} GB"
    )


# -------------------------------------------------
# 5. Select 27 targets reproducibly
# -------------------------------------------------

rng = np.random.default_rng(SEED)

order = rng.permutation(len(images))

selected = images[order[:NUMBER_OF_TARGETS]]
reserve = images[order[NUMBER_OF_TARGETS:]]

selected.write(
    RAW_DIR / "selected_27_seed42.csv",
    format="ascii.csv",
    overwrite=True
)

reserve.write(
    RAW_DIR / "reserve_seed42.csv",
    format="ascii.csv",
    overwrite=True
)

print("\nSelected targets:")

for row in selected:
    print(row["TARGNAME"])


# -------------------------------------------------
# 6. Download only the first 3 pilot images
# -------------------------------------------------

pilot = selected[:PILOT_FILES]

print("\nDownloading initial 3 FITS files...")

manifest = Observations.download_products(
    pilot,
    download_dir=str(RAW_DIR),
    flat=True
)

print("\nDownload result:")
print(manifest)

print("\nPilot download completed.")
