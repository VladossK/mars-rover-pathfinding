"""Dual-backend sweep — astar + hybrid on the same custom angle list.

Angles:
    [1..20] step 1   →  20 angles
    [25..50] step 5  →   6 angles
    [60..90] step 10 →   4 angles
    ───────────────────────────
    TOTAL              30 angles

200 pairs per angle. Both backends evaluate the SAME 200 pairs (shared
pairs-cache CSV under ./pairs_cache/).

Output layout:
    results_dual/
        astar/
            angle_01/{paths.csv, reachability.png}
            angle_02/...
            ...
            angle_90/...
            summary.csv               # 30 rows, all angles
            pairs_used.csv
            unreachable_vs_angle.png
        hybrid/
            (same structure)

Run:
    py -3.11 run_dual_sweep.py
"""
from __future__ import annotations
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # don't try to open a window in a headless run

from rover_sweep import config
from rover_sweep.dem_loader import load_dem
from rover_sweep.sweep import run_sweep


ANGLE_LIST = (
    list(range(1, 21))            # 1, 2, ..., 20      (step 1)
    + list(range(25, 51, 5))      # 25, 30, 35, 40, 45, 50
    + list(range(60, 91, 10))     # 60, 70, 80, 90
)
N_PAIRS = 200
BACKENDS = ("astar", "hybrid")


def main():
    project_root = Path(__file__).resolve().parent
    tif = config.TIFF_FILE
    out_root = project_root / "results_dual"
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

    print(f"\nAngle list ({len(ANGLE_LIST)} angles): {ANGLE_LIST}")
    print(f"Pairs:   {N_PAIRS} per angle (seed={config.PAIRS_SEED})")
    print(f"Shared pairs cache: {shared_pairs}")
    print(f"Output root: {out_root}")

    overall_start = time.perf_counter()
    timings = {}

    for backend in BACKENDS:
        phase_start = time.perf_counter()
        out_dir = out_root / backend
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n{'='*72}")
        print(f"  PHASE: {backend.upper()}  →  {out_dir}")
        print(f"{'='*72}\n")
        run_sweep(
            elev=elev,
            valid_mask=valid_mask,
            pixel_size=pixel_size,
            out_dir=out_dir,
            backend_name=backend,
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
        timings[backend] = time.perf_counter() - phase_start

    total = time.perf_counter() - overall_start
    print(f"\n{'='*72}")
    print(f"  DONE.  Total wall time: {total/60:.2f} min  ({total:.0f} s)")
    for b, t in timings.items():
        print(f"    {b:<8s}: {t/60:.2f} min  ({t:.0f} s)")
    print(f"  Results: {out_root}")
    print(f"{'='*72}")


if __name__ == "__main__":
    main()
