from pathlib import Path
from astropy.table import Table

ROOT = Path("data/raw/HAGS")
inv = Table.read(ROOT / "hags_images_inventory.csv", format="ascii.csv")

expected = {}
for n, s in zip(inv["productFilename"], inv["size"]):
    try:
        expected[str(n)] = int(s)
    except Exception:
        pass

kept = removed = 0
for p in sorted((ROOT / "images").glob("*.fits")):
    exp = expected.get(p.name)
    if exp is not None and p.stat().st_size < exp:
        print("removing partial:", p.name, p.stat().st_size, "of", exp)
        p.unlink()
        removed += 1
    else:
        kept += 1
print(f"complete files kept: {kept}, partial removed: {removed}")
