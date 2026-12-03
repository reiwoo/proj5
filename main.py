import numpy as np
import os
from src.calculations import (analyze_field, benchmark, compute_loop,compute_numpy, get_variant, make_coordinates)
from src.visualization import plot_field
import csv
import json

VARIANT = 4
NX, NY = 600, 480
SIZES = [(150, 120), (300, 240), (600, 480)]
#!    e^{-((x-1)^2 + 2(y+0.5)^2)} + 0.4e^{-2((x+1.2)^2 + (y-1)^2)} 

def main():
    formula, bounds, threshold = get_variant(VARIANT)
    os.makedirs("results", exist_ok=True)
    
    x, y, dx, dy = make_coordinates(bounds, NX, NY)
    U_loop = compute_loop(x, y)
    U_numpy = compute_numpy(x, y)
    mask = U_numpy > threshold

    assert U_loop.shape == U_numpy.shape == (NY, NX), "wrong shape"
    assert np.isfinite(U_loop).all() and np.isfinite(U_numpy).all(), "non-finite values"
    assert np.allclose(U_loop, U_numpy, rtol=1e-10, atol=1e-12), "arrays differ"
    assert mask.dtype == bool and mask.shape == U_numpy.shape, "bad mask"
    stats = analyze_field(U_numpy, mask, x, y, dx, dy)
    full_area = (bounds[1] - bounds[0]) * (bounds[3] - bounds[2])
    assert 0 <= stats["mask_area"] <= full_area, "bad mask area"

    rows = benchmark(bounds, SIZES)
    np.savez("results/field.npz", x=x, y=y, U=U_numpy, mask=mask)

    summary = {
        "variant": VARIANT,
        "formula": formula,
        "bounds": bounds,
        "mask": f"u > {threshold}",
        "nx": NX,
        "ny": NY,
        "arrays_match": True,
        **stats,
    }
    with open("results/summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    with open("results/timings.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["nx", "ny", "time_loop", "time_numpy", "speedup"])
        writer.writerows(rows)
        
    plot_field(U_numpy, bounds, mask, "results/field.png")
    print(json.dumps(stats, indent=2))
    for nx, ny, t_loop, t_numpy, speedup in rows:
        print(f"{nx}x{ny}: loop {t_loop:.4f} s, numpy {t_numpy:.4f} s, x{speedup:.0f}")

if __name__ == "__main__":
    main()