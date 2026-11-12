import csv
from pathlib import Path
import numpy as np
from astropy.io import fits

IMG = Path("data/raw/HAGS/images")
OUT = Path("data/processed/HAGS")
OUT.mkdir(parents=True, exist_ok=True)

rows = []
for p in sorted(IMG.glob("*_drz.fits")):
    try:
        with fits.open(p, memmap=True) as h:
            sci = np.asarray(h["SCI"].data, dtype=np.float32)
            wht = np.asarray(h["WHT"].data, dtype=np.float32)
            bunit = h["SCI"].header.get("BUNIT")
    except Exception as e:
        print("SKIP", p.name, e)
        continue
    valid = np.isfinite(sci) & (wht > 0)
    sub = sci[valid][::50]
    med = float(np.median(sub))
    sigma = 1.4826 * float(np.median(np.abs(sub - med)))
    p1, p99, p999 = np.percentile(sub, [1, 99, 99.9])
    rows.append(dict(
        file=p.name, h=sci.shape[0], w=sci.shape[1], bunit=bunit,
        valid_frac=round(float(valid.mean()), 4), median=med,
        sigma_mad=sigma, p1=float(p1), p99=float(p99), p999=float(p999),
        vmax=float(sci[valid].max()),
    ))
    print(f"{p.name[:40]:40s} valid={valid.mean():.3f} sigma={sigma:.4f} p99.9={p999:.3f}")

with open(OUT / "image_stats.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

s = np.array([r["sigma_mad"] for r in rows])
v = np.array([r["valid_frac"] for r in rows])
print("\nfiles:", len(rows))
print("sigma min/median/max:", s.min(), np.median(s), s.max())
print("valid fraction min/median:", v.min(), np.median(v))
print("bunits:", sorted({r['bunit'] for r in rows}))
