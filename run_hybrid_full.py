"""Recompute the HYBRID backend over the full custom angle schedule.

Angles:
    [1..20] step 1   →  20 angles
    [25..50] step 5  →   6 angles
    [60..90] step 10 →   4 angles
    ───────────────────────────
    TOTAL              30 angles

200 pairs per angle, same shared pairs-cache CSV as the astar run (seed=42),
so the two backends stay cross-comparable.

Overwrites results_dual/hybrid/ entirely:
    angle_XX/{paths.csv, reachability.png}, summary.csv (30 rows),
    unreachable_vs_angle.png, pairs_used.csv

Run:
    py -3.11 run_hybrid_full.py
"""
from __future__ import annotations
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless: no window

from rover_sweep import config
from rover_sweep.dem_loader import load_dem
from rover_sweep.sweep import run_sweep


ANGLE_LIST = (
    list(range(1, 21))            # 1, 2, ..., 20      (step 1)
    + list(range(25, 51, 5))      # 25, 30, 35, 40, 45, 50
    + list(range(60, 91, 10))     # 60, 70, 80, 90
)
N_PAIRS = 200


def main():
    project_root = Path(__file__).resolve().parent
    tif = config.TIFF_FILE
    out_dir = project_root / "results_dual" / "hybrid"
    pairs_cache_root = project_root / "pairs_cache"
    pairs_cache_root.mkdir(parents=True, exist_ok=True)

    print(f"Loading DEM: {tif}")
    elev, valid_mask, pixel_size = load_dem(tif, elev_offset="auto")
    if pixel_size <= 0.0:
        pixel_size = float(config.PIXEL_SIZE)
        print(f"  GeoTransform missing — using config.PIXEL_SIZE={pixel_size:.1f} m")
    H, W = elev.shape
    n_valid = int(valid_mask.sum())
    e_min = float(elev[valid_mask].min())
    e_max = float(elev[valid_mask].max())
    print(f"  shape={H}x{W}  valid={n_valid:,}/{H*W:,}  pixel_size={pixel_size:.1f} m")
    print(f"  elev (m): min={e_min:.0f}  max={e_max:.0f}  relief={e_max-e_min:.0f}")

    shared_pairs = (pairs_cache_root /
                    f"pairs_{tif.stem}_{H}x{W}_seed{config.PAIRS_SEED}_n{N_PAIRS}.csv")

    print(f"\nBackend: hybrid")
    print(f"Angle list ({len(ANGLE_LIST)} angles): {ANGLE_LIST}")
    print(f"Pairs:   {N_PAIRS} per angle (seed={config.PAIRS_SEED})")
    print(f"Shared pairs cache: {shared_pairs}  (exists: {shared_pairs.exists()})")
    print(f"Output: {out_dir}  (will be overwritten)")

    start = time.perf_counter()
    run_sweep(
        elev=elev,
        valid_mask=valid_mask,
        pixel_size=pixel_size,
        out_dir=out_dir,
        backend_name="hybrid",
        n_pairs=N_PAIRS,
        angles=ANGLE_LIST,
        stop_when_full_reach=False,
        pairs_seed=config.PAIRS_SEED,
        reach_seed=config.REACH_SEED,
        k_slope=config.COST_K_SLOPE,
        k_rough=config.COST_K_ROUGH,
        verbose=False,
        pairs_file=shared_pairs,
        dem_stem=tif.stem,
    )
    elapsed = time.perf_counter() - start

    print(f"\n{'='*72}")
    print(f"  DONE.  hybrid wall time: {elapsed/60:.2f} min  ({elapsed:.0f} s)")
    print(f"  Results: {out_dir}")
    print(f"{'='*72}")


if __name__ == "__main__":
    main()
