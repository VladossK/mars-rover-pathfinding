"""Shared setup for the supplementary experiments.

Builds exactly the same inputs as the main sweep (run_dual_sweep.py ->
rover_sweep.sweep.run_sweep): same DEM, same cost surface, same 200 pairs
(pairs_cache/..._seed42_n200.csv), same backends.
"""
from __future__ import annotations

import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from rover_sweep import config  # noqa: E402
from rover_sweep.backends import BackendContext, make_backend  # noqa: E402
from rover_sweep.cost_surface import build_cost_map  # noqa: E402
from rover_sweep.dem_loader import load_dem  # noqa: E402
from rover_sweep.sweep import load_pairs_from_csv  # noqa: E402

PAIRS_FILE = (ROOT / "pairs_cache" /
              "pairs_Mars_HRSC_MOLA_BlendDEM_Global_200mp_v2_Test2_2000x2000_seed42_n200.csv")
RESULTS_DUAL = ROOT / "results_dual"
OUT_ROOT = ROOT / "results_supplementary"

ABSTRACT_ANGLES = (list(range(1, 21)) + list(range(25, 51, 5)) + list(range(60, 91, 10)))


def load_inputs(k_slope: float = config.COST_K_SLOPE, k_rough: float = config.COST_K_ROUGH):
    """Return (ctx, pairs) built the same way as rover_sweep.sweep.run_sweep."""
    elev, valid_mask, pixel_size = load_dem(config.TIFF_FILE, elev_offset="auto")
    if pixel_size <= 0.0:
        pixel_size = float(config.PIXEL_SIZE)
    H, W = elev.shape
    surf = build_cost_map(elev, valid_mask, pixel_size, k_slope=k_slope, k_rough=k_rough,
                          tri_normalize=config.COST_TRI_NORMALIZE)
    ctx = BackendContext(
        elev=surf["elev_filled"], valid_mask=valid_mask, pixel_size=pixel_size, H=H, W=W,
        cost_map=surf["cost"], slope_deg=surf["slope_deg"], min_slope_deg=surf["min_slope_deg"],
    )
    pairs = load_pairs_from_csv(PAIRS_FILE)
    return ctx, pairs


def machine_info() -> dict:
    import numba
    import scipy
    info = {
        "python": platform.python_version(),
        "numpy": np.__version__, "scipy": scipy.__version__, "numba": numba.__version__,
        "os": platform.platform(), "cpu": platform.processor(),
    }
    try:
        import subprocess
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "(Get-CimInstance Win32_Processor).Name"],
            capture_output=True, text=True, timeout=20).stdout.strip()
        if out:
            info["cpu"] = out
    except Exception:
        pass
    return info


__all__ = ["ROOT", "PAIRS_FILE", "RESULTS_DUAL", "OUT_ROOT", "ABSTRACT_ANGLES",
           "load_inputs", "machine_info", "make_backend", "config", "np"]
