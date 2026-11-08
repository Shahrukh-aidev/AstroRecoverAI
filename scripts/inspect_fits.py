import sys
import numpy as np
from astropy.io import fits

path = sys.argv[1]
with fits.open(path, memmap=False) as hdul:
    hdul.info()
    for i, hdu in enumerate(hdul):
        d = hdu.data
        if d is None or d.ndim != 2:
            continue
        a = np.asarray(d, dtype=np.float32)
        fin = np.isfinite(a)
        print(f"\nHDU {i} name={hdu.name!r} shape={a.shape}")
        print("BUNIT:", hdu.header.get("BUNIT", hdul[0].header.get("BUNIT")))
        print("finite fraction:", fin.mean())
        print("exact zeros fraction:", (a == 0).mean())
        v = a[fin]
        print("min/max:", v.min(), v.max())
        print("p1/p50/p99/p99.9:", np.percentile(v, [1, 50, 99, 99.9]))
