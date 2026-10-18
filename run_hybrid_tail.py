"""Hybrid backend for angles 60, 70, 80, 90 only.

Writes to results_dual/hybrid_60_90/ (separate folder — does not touch
the existing results_dual/hybrid/ run).

200 pairs per angle, same shared pairs-cache as the astar/hybrid main runs
(seed=42), so all three sets remain cross-comparable.

Run:
    py -3.11 run_hybrid_tail.py
"""
from __future__ import annotations
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

from rover_sweep import config
from rover_sweep.dem_loader import load_dem
from rover_sweep.sweep import run_sweep


ANGLES = [60, 70, 80, 90]
N_PAIRS = 200


def main():
    project_root = Path(__file__).resolve().parent
    tif = config.TIFF_FILE
    out_dir = project_root / "results_dual" / "hybrid_60_90"
    pairs_cache_root = project_root / "pairs_cache"
    pairs_cache_root.mkdir(parents=True, exist_ok=True)

    print(f"Loading DEM: {tif}")
    elev, valid_mask, pixel_size = load_dem(tif, elev_offset="auto")
    if pixel_size <= 0.0:
        pixel_size = float(config.PIXEL_SIZE)
    H, W = elev.shape
    print(f"  shape={H}x{W}  pixel_size={pixel_size:.1f} m")

    shared_pairs = (pairs_cache_root /
                    f"pairs_{tif.stem}_{H}x{W}_seed{config.PAIRS_SEED}_n{N_PAIRS}.csv")
    print(f"Angles: {ANGLES}")
    print(f"Output: {out_dir}")
    print(f"Pairs cache: {shared_pairs}  (exists: {shared_pairs.exists()})")

    t0 = time.perf_counter()
    run_sweep(
        elev=elev, valid_mask=valid_mask, pixel_size=pixel_size,
        out_dir=out_dir, backend_name="hybrid",
        n_pairs=N_PAIRS, angles=ANGLES, stop_when_full_reach=False,
        pairs_seed=config.PAIRS_SEED, reach_seed=config.REACH_SEED,
        k_slope=config.COST_K_SLOPE, k_rough=config.COST_K_ROUGH,
        pairs_file=shared_pairs, dem_stem=tif.stem,
    )
    print(f"\nDONE in {(time.perf_counter()-t0)/60:.2f} min.  Results: {out_dir}")


if __name__ == "__main__":
    main()
