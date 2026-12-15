"""Hybrid planner with a pure-length objective (Section 7 of the technical note:
"in a separate test on 30 pairs with a pure-length objective, the same planner
needed only 0.2-0.3 s per route at 30-90 deg").

Identical to the reported hybrid planner except that the slope weight of Eq. (2) is
set to zero (k_slope = 0, k_rough = 0), so every cell costs 1 and Theta* minimises the
3D segment length. Traversability (per-edge slope <= theta) is unchanged.

Run:    py -3.11 experiments/length_only.py
Output: results_supplementary/length_only.csv           (one row per route)
        results_supplementary/length_only_by_angle.csv  (means per threshold, with
        the reported hybrid / A* values for the same pairs from results_dual)
"""
from __future__ import annotations

import argparse
import csv
import time

import numpy as np

from _common import OUT_ROOT, RESULTS_DUAL, load_inputs, machine_info, make_backend
from rover_sweep.pathfinder import path_length_meters, warmup


def stored(backend: str, angle: int) -> dict[int, dict]:
    folder = "hybrid_60_90" if backend == "hybrid" and angle >= 60 else backend
    with open(RESULTS_DUAL / folder / f"angle_{angle:02d}" / "paths.csv", encoding="utf-8") as f:
        return {int(r["iteration"]): r for r in csv.DictReader(f)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-pairs", type=int, default=30, help="first N pairs of the shared pair file")
    ap.add_argument("--angles", default="30,35,40,45,50,60,70,80,90")
    args = ap.parse_args()
    angles = [int(x) for x in args.angles.split(",")]
    pair_ids = list(range(1, args.n_pairs + 1))

    OUT_ROOT.mkdir(exist_ok=True)
    warmup()
    ctx, pairs = load_inputs(k_slope=0.0, k_rough=0.0)
    assert float(np.nanmax(np.where(np.isfinite(ctx.cost_map), ctx.cost_map, np.nan))) == 1.0
    hy = make_backend("hybrid")
    rows = []
    for angle in angles:
        hy.prepare(ctx, float(angle))
        ref_h, ref_a = stored("hybrid", angle), stored("astar", angle)
        for pid in pair_ids:
            sr, sc, er, ec = (int(v) for v in pairs[pid - 1])
            t0 = time.perf_counter()
            path = hy.find_path((sr, sc), (er, ec))
            dt = time.perf_counter() - t0
            vec = float(np.hypot(sr - er, sc - ec) * ctx.pixel_size)
            L = path_length_meters(path, ctx.W, ctx.pixel_size) if path is not None else None
            rows.append({
                "angle": angle, "pair_id": pid, "success": int(path is not None),
                "vec_2d_m": round(vec, 3),
                "path_len_m": "" if L is None else round(L, 3),
                "eta": "" if L is None else round(L / vec, 4),
                "time_s": round(dt, 3),
                "reported_hybrid_path_len_m": ref_h[pid]["path_len_m"],
                "reported_hybrid_time_s": round(float(ref_h[pid]["time_ms"]) / 1000, 3),
                "reported_astar_path_len_m": ref_a[pid]["path_len_m"],
            })
            print(rows[-1], flush=True)

    with open(OUT_ROOT / "length_only.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    agg = []
    for angle in angles:
        rs = [r for r in rows if r["angle"] == angle and r["success"]]
        f = lambda k: float(np.mean([float(r[k]) for r in rs]))  # noqa: E731
        vec = f("vec_2d_m")
        agg.append({
            "angle": angle, "n_routes": len(rs),
            "mean_time_s_length_only": round(f("time_s"), 3),
            "median_time_s_length_only": round(float(np.median([r["time_s"] for r in rs])), 3),
            "mean_time_s_reported_hybrid": round(f("reported_hybrid_time_s"), 2),
            "eta_length_only": round(f("path_len_m") / vec, 4),
            "eta_reported_hybrid": round(f("reported_hybrid_path_len_m") / vec, 4),
            "eta_reported_astar": round(f("reported_astar_path_len_m") / vec, 4),
        })
    with open(OUT_ROOT / "length_only_by_angle.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(agg[0]))
        w.writeheader()
        w.writerows(agg)
    for a in agg:
        print(a)
    print("machine:", machine_info())


if __name__ == "__main__":
    main()
