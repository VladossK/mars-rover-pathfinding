"""Check for point 2 of the repository analysis ("infinite cost in the hybrid backend").

For the same sample as the analysis (pairs 1-12, theta = 5 and 10 deg) the hybrid planner is
run twice:
  * as reported   - effective cost with +inf at cells blocked by the min-slope mask
                    (HybridBackend.prepare);
  * finite        - the same cost map without any +inf.
The script records the goal cost g and whether the two routes are identical.

Run:    py -3.11 experiments/check_infinite_cost.py
Output: results_supplementary/check_infinite_cost.csv
"""
from __future__ import annotations

import csv
import math

import numpy as np

from _common import OUT_ROOT, load_inputs, make_backend
from rover_sweep.pathfinder import path_length_meters, warmup


def main():
    OUT_ROOT.mkdir(exist_ok=True)
    warmup()
    ctx, pairs = load_inputs()
    hy = make_backend("hybrid")
    finite_cost = np.where(ctx.valid_mask, ctx.cost_map, np.float32(np.inf)).reshape(-1)
    rows, n_diff = [], 0
    for angle in (5, 10):
        hy.prepare(ctx, float(angle))
        pf = hy.pathfinder
        eff = hy._effective_cost.reshape(-1)
        n_inf_cells = int(np.isinf(eff).sum() - (~ctx.valid_mask).sum())
        for pid in range(1, 13):
            sr, sc, er, ec = (int(v) for v in pairs[pid - 1])
            ei = er * ctx.W + ec
            p_rep = pf.find_path(ctx.elev_flat, ctx.valid_flat_u8, eff, sr * ctx.W + sc, ei,
                                 float(angle), ctx.pixel_size)
            g_rep = float(pf.g[ei]) if p_rep is not None else math.nan
            p_fin = pf.find_path(ctx.elev_flat, ctx.valid_flat_u8, finite_cost, sr * ctx.W + sc, ei,
                                 float(angle), ctx.pixel_size)
            same = (p_rep is None and p_fin is None) or (
                p_rep is not None and p_fin is not None and np.array_equal(p_rep, p_fin))
            n_diff += not same
            rows.append({
                "angle": angle, "pair_id": pid, "blocked_cells_with_inf_cost": n_inf_cells,
                "success": int(p_rep is not None),
                "goal_g_reported": "" if p_rep is None else round(g_rep, 1),
                "len_km_reported": "" if p_rep is None else round(path_length_meters(p_rep, ctx.W, 200.0) / 1000, 1),
                "len_km_finite": "" if p_fin is None else round(path_length_meters(p_fin, ctx.W, 200.0) / 1000, 1),
                "identical_route": int(same),
            })
            print(rows[-1], flush=True)
    with open(OUT_ROOT / "check_infinite_cost.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    finite_g = all(r["goal_g_reported"] == "" or math.isfinite(r["goal_g_reported"]) for r in rows)
    print(f"\nidentical routes: {len(rows) - n_diff}/{len(rows)}; all goal costs finite: {finite_g}")
    raise SystemExit(1 if n_diff or not finite_g else 0)


if __name__ == "__main__":
    main()
