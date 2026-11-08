
from pathlib import Path
import argparse
import numpy as np

from astropy.table import unique
from astroquery.mast import Observations


ROOT = Path("data/raw/HAGS")
IMAGE_DIR = ROOT / "images"
CATALOG_DIR = ROOT / "catalog"

IMAGE_DIR.mkdir(parents=True, exist_ok=True)
CATALOG_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_IMAGES = 216
CATALOG_FILENAME = (
    "hlsp_hags_hst_acs_photometry_f606w_v1_cat.fits"
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download after verifying the inventory.",
    )
    parser.add_argument(
        "--n-fields", type=int, default=30,
        help="How many images to download (0 = all).",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print("Searching MAST for the complete HAGS collection...")

    observations = Observations.query_criteria(
        provenance_name="hags"
    )

    print("Observation records:", len(observations))

    if len(observations) == 0:
        raise RuntimeError("No HAGS observations found.")

    products = Observations.get_product_list(observations)

    if len(products) == 0:
        raise RuntimeError("No associated products found.")

    products = unique(products, keys="dataURI")

    filenames = [
        str(name).lower()
        for name in products["productFilename"]
    ]

    image_indices = [
        i for i, name in enumerate(filenames)
        if name.endswith("_f606w_v1_drz.fits")
    ]

    catalog_indices = [
        i for i, name in enumerate(filenames)
        if name == CATALOG_FILENAME.lower()
    ]

    images = products[image_indices]
    catalog = products[catalog_indices]

    print("\nHAGS INVENTORY")
    print("--------------------------")
    print("Unique products:", len(products))
    print("DRZ images:", len(images))
    print("Photometry catalog:", len(catalog))

    images.write(
        ROOT / "hags_images_inventory.csv",
        format="ascii.csv",
        overwrite=True,
    )

    if len(catalog):
        catalog.write(
            ROOT / "hags_catalog_inventory.csv",
            format="ascii.csv",
            overwrite=True,
        )

    if "size" in products.colnames:
        sizes = [
            int(value)
            for value in products["size"]
            if not np.ma.is_masked(value)
        ]

        total_bytes = sum(sizes)

        print(
            "All selected product sizes: "
            f"{total_bytes / (1024 ** 3):.2f} GiB"
        )

    print("--------------------------")

    # Never silently download an incomplete image collection.
    if len(images) != EXPECTED_IMAGES:
        raise RuntimeError(
            f"Expected {EXPECTED_IMAGES} DRZ images, "
            f"but found {len(images)}. "
            "Inspect the inventory before downloading."
        )

    print("Image inventory verified: 216/216.")

    if not args.download:
        print("\nInventory only. No downloads performed.")
        print(
            "Review the CSV files and available disk space. "
            "Then run again with --download."
        )
        return

    if args.n_fields and args.n_fields < len(images):
        rng = np.random.default_rng(args.seed)
        chosen = np.sort(
            rng.choice(len(images), size=args.n_fields, replace=False)
        )
        images = images[chosen]

    images.write(
        ROOT / "hags_selected_inventory.csv",
        format="ascii.csv",
        overwrite=True,
    )
    print(f"\nDownloading {len(images)} HAGS images...")
    image_manifest = Observations.download_products(
        images,
        download_dir=str(IMAGE_DIR),
        flat=True,
        cache=True,
        verbose=True,
    )

    if image_manifest is not None:
        image_manifest.write(
            ROOT / "image_download_manifest.csv",
            format="ascii.csv",
            overwrite=True,
        )

    if len(catalog):
        print("\nDownloading supplementary catalog...")

        catalog_manifest = Observations.download_products(
            catalog,
            download_dir=str(CATALOG_DIR),
            flat=True,
            cache=True,
            verbose=True,
        )

        if catalog_manifest is not None:
            catalog_manifest.write(
                ROOT / "catalog_download_manifest.csv",
                format="ascii.csv",
                overwrite=True,
            )

    print("\nDownload commands completed.")
    print("Verify files and manifests before dataset preparation.")


if __name__ == "__main__":
    main()
