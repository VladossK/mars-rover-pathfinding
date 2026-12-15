"""Instrumented run of the hybrid planner (Section 7 of the technical note:
"number of expanded nodes, number of visibility checks, mean checked-segment length").

The production kernel rover_sweep.pathfinder.theta_star_core is NOT modified. This file
holds a line-for-line copy of it with counters added; before measuring, the script checks
that the copy returns exactly the same route as the production planner for every
measured (pair, angle).

Counters per route:
  n_expanded       nodes popped from the heap and expanded (stale entries excluded)
  n_los_checks     calls of the line-of-sight test
  mean_seg_cells   mean length of the tested segment, in cells (Bresenham steps =
                   max(|dr|, |dc|) from the parent to the neighbour)
  mean_walked      mean number of cells actually walked before the test ended
                   (a blocked segment stops early)

Run:    py -3.11 experiments/theta_instrumented.py            (pairs 1-4, 30 thresholds)
        py -3.11 experiments/theta_instrumented.py --pairs 1,2,3,4 --angles 10,30,50
Output: results_supplementary/theta_instrumented.csv
        results_supplementary/theta_instrumented_by_angle.csv
"""
from __future__ import annotations

import argparse
import csv
import math
import time

import numpy as np
from numba import njit

from _common import ABSTRACT_ANGLES, OUT_ROOT, load_inputs, machine_info, make_backend
from rover_sweep.pathfinder import _DC, _DD, _DR, _heap_pop, _heap_push, reconstruct_path, warmup


@njit(cache=True, fastmath=False, boundscheck=False)
def _los_counted(elev_flat, valid_flat, H, W, r0, c0, r1, c1, max_slope_deg, pixel_size, stats):
    """Copy of pathfinder._line_of_sight_clear; stats[1] += checks, [2] += segment
    length (cells), [3] += cells actually walked."""
    dr = r1 - r0
    dc = c1 - c0
    abs_dr = dr if dr >= 0 else -dr
    abs_dc = dc if dc >= 0 else -dc
    step_r = 1 if dr > 0 else (-1 if dr < 0 else 0)
    step_c = 1 if dc > 0 else (-1 if dc < 0 else 0)
    stats[1] += 1
    stats[2] += abs_dr if abs_dr >= abs_dc else abs_dc

    r = r0
    c = c0
    if valid_flat[r0 * W + c0] == 0 or valid_flat[r1 * W + c1] == 0:
        return 0

    if abs_dr >= abs_dc:
        err = abs_dr // 2
        n_steps = abs_dr
        for _ in range(n_steps):
            stats[3] += 1
            err -= abs_dc
            if err < 0:
                nc = c + step_c
                err += abs_dr
            else:
                nc = c
            nr = r + step_r
            if nr < 0 or nr >= H or nc < 0 or nc >= W:
                return 0
            if valid_flat[nr * W + nc] == 0:
                return 0
            dz = elev_flat[nr * W + nc] - elev_flat[r * W + c]
            if dz < 0.0:
                dz = -dz
            d_pix = math.sqrt((nr - r) * (nr - r) + (nc - c) * (nc - c))
            h = d_pix * pixel_size
            if h <= 0.0:
                return 0
            slope = math.degrees(math.atan2(dz, h))
            if slope > max_slope_deg:
                return 0
            r = nr
            c = nc
    else:
        err = abs_dc // 2
        n_steps = abs_dc
        for _ in range(n_steps):
            stats[3] += 1
            err -= abs_dr
            if err < 0:
                nr = r + step_r
                err += abs_dc
            else:
                nr = r
            nc = c + step_c
            if nr < 0 or nr >= H or nc < 0 or nc >= W:
                return 0
            if valid_flat[nr * W + nc] == 0:
                return 0
            dz = elev_flat[nr * W + nc] - elev_flat[r * W + c]
            if dz < 0.0:
                dz = -dz
            d_pix = math.sqrt((nr - r) * (nr - r) + (nc - c) * (nc - c))
            h = d_pix * pixel_size
            if h <= 0.0:
                return 0
            slope = math.degrees(math.atan2(dz, h))
            if slope > max_slope_deg:
                return 0
            r = nr
            c = nc
    return 1


@njit(cache=True, fastmath=False, boundscheck=False)
def theta_star_counted(elev_flat, valid_flat, cost_flat, H, W, start_idx, end_idx,
                       max_slope_deg, pixel_size, heap_f, heap_n, g, prev, gen, cur_gen,
                       dr_arr, dc_arr, dd_arr, stats):
    """Copy of pathfinder.theta_star_core; stats[0] += expanded nodes."""
    if valid_flat[start_idx] == 0 or valid_flat[end_idx] == 0:
        return 0
    end_r = end_idx // W
    end_c = end_idx - end_r * W
    sr = start_idx // W
    sc = start_idx - sr * W
    g[start_idx] = 0.0
    prev[start_idx] = np.int32(start_idx)
    gen[start_idx] = cur_gen
    h0 = math.sqrt((sr - end_r) * (sr - end_r) + (sc - end_c) * (sc - end_c)) * pixel_size
    heap_size = _heap_push(heap_f, heap_n, 0, h0, np.int32(start_idx))
    cap = heap_f.size
    while heap_size > 0:
        f_curr, curr, heap_size = _heap_pop(heap_f, heap_n, heap_size)
        if curr == end_idx:
            return 1
        if gen[curr] != cur_gen:
            continue
        g_curr = g[curr]
        cr = curr // W
        cc = curr - cr * W
        h_curr = math.sqrt((cr - end_r) * (cr - end_r) + (cc - end_c) * (cc - end_c)) * pixel_size
        if f_curr > g_curr + h_curr + 1e-6:
            continue
        stats[0] += 1
        par = prev[curr]
        pr = par // W
        pc = par - pr * W
        for k in range(8):
            nr = cr + dr_arr[k]
            nc = cc + dc_arr[k]
            if nr < 0 or nr >= H or nc < 0 or nc >= W:
                continue
            nidx = nr * W + nc
            if valid_flat[nidx] == 0:
                continue
            h_dist = dd_arr[k] * pixel_size
            dz = elev_flat[nidx] - elev_flat[curr]
            if dz < 0.0:
                dz = -dz
            slope = math.degrees(math.atan2(dz, h_dist))
            if slope > max_slope_deg:
                continue
            par_g = g[par] if gen[par] == cur_gen else 1e308
            par_visible = 0
            if par != curr:
                par_visible = _los_counted(elev_flat, valid_flat, H, W, pr, pc, nr, nc,
                                           max_slope_deg, pixel_size, stats)
            if par_visible == 1:
                d_pr_nr = math.sqrt((pr - nr) * (pr - nr) + (pc - nc) * (pc - nc)) * pixel_size
                dz_pn = elev_flat[nidx] - elev_flat[par]
                geom = math.sqrt(d_pr_nr * d_pr_nr + dz_pn * dz_pn)
                edge = geom * 0.5 * (cost_flat[par] + cost_flat[nidx])
                new_g = par_g + edge
                cand_prev = par
            else:
                dz_cn = elev_flat[nidx] - elev_flat[curr]
                geom = math.sqrt(h_dist * h_dist + dz_cn * dz_cn)
                edge = geom * 0.5 * (cost_flat[curr] + cost_flat[nidx])
                new_g = g_curr + edge
                cand_prev = curr
            if gen[nidx] != cur_gen or new_g < g[nidx]:
                g[nidx] = new_g
                prev[nidx] = np.int32(cand_prev)
                gen[nidx] = cur_gen
                h = math.sqrt((nr - end_r) * (nr - end_r) + (nc - end_c) * (nc - end_c)) * pixel_size
                f = new_g + h
                if heap_size >= cap:
                    return -1
                heap_size = _heap_push(heap_f, heap_n, heap_size, f, np.int32(nidx))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="1,2,3,4")
    ap.add_argument("--angles", default=",".join(map(str, ABSTRACT_ANGLES)))
    args = ap.parse_args()
    pair_ids = [int(x) for x in args.pairs.split(",")]
    angles = [int(x) for x in args.angles.split(",")]

    OUT_ROOT.mkdir(exist_ok=True)
    warmup()
    ctx, pairs = load_inputs()
    hy = make_backend("hybrid")
    rows = []
    for angle in angles:
        hy.prepare(ctx, float(angle))
        pf = hy.pathfinder
        cost_flat = hy._effective_cost.reshape(-1)
        for pid in pair_ids:
            sr, sc, er, ec = (int(v) for v in pairs[pid - 1])
            si, ei = sr * ctx.W + sc, er * ctx.W + ec
            ref = hy.find_path((sr, sc), (er, ec))          # production kernel

            stats = np.zeros(4, dtype=np.int64)
            pf._next_gen()
            t0 = time.perf_counter()
            status = theta_star_counted(ctx.elev_flat, ctx.valid_flat_u8, cost_flat, pf.H, pf.W,
                                        np.int32(si), np.int32(ei), float(angle), float(ctx.pixel_size),
                                        pf.heap_f, pf.heap_n, pf.g, pf.prev, pf.gen,
                                        np.int32(pf.cur_gen), _DR, _DC, _DD, stats)
            dt = time.perf_counter() - t0
            path = None
            if status == 1:
                n = reconstruct_path(pf.prev, np.int32(si), np.int32(ei), pf.path_buf)
                path = pf.path_buf[:n].copy() if n else None
            same = (ref is None and path is None) or (
                ref is not None and path is not None and np.array_equal(ref, path))
            if not same:
                raise SystemExit(f"instrumented copy differs from production at {angle} deg pair {pid}")
            n_los = int(stats[1])
            rows.append({
                "angle": angle, "pair_id": pid, "success": int(path is not None),
                "n_expanded": int(stats[0]), "n_los_checks": n_los,
                "mean_seg_cells": round(stats[2] / n_los, 1) if n_los else "",
                "mean_walked_cells": round(stats[3] / n_los, 1) if n_los else "",
                "n_vertices": 0 if path is None else int(path.size),
                "time_s": round(dt, 3),
            })
            print(rows[-1], flush=True)

    with open(OUT_ROOT / "theta_instrumented.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    agg = []
    for angle in angles:
        rs = [r for r in rows if r["angle"] == angle and r["success"]]
        if not rs:
            agg.append({"angle": angle, "n_routes": 0})
            continue
        los = sum(r["n_los_checks"] for r in rs)
        seg = sum(r["mean_seg_cells"] * r["n_los_checks"] for r in rs if r["n_los_checks"])
        walk = sum(r["mean_walked_cells"] * r["n_los_checks"] for r in rs if r["n_los_checks"])
        agg.append({
            "angle": angle, "n_routes": len(rs),
            "mean_expanded": round(float(np.mean([r["n_expanded"] for r in rs]))),
            "mean_los_checks": round(float(np.mean([r["n_los_checks"] for r in rs]))),
            "mean_seg_cells": round(seg / los, 1) if los else "",
            "mean_walked_cells": round(walk / los, 1) if los else "",
            "mean_time_s": round(float(np.mean([r["time_s"] for r in rs])), 2),
        })
    with open(OUT_ROOT / "theta_instrumented_by_angle.csv", "w", newline="", encoding="utf-8") as f:
        keys = ["angle", "n_routes", "mean_expanded", "mean_los_checks", "mean_seg_cells",
                "mean_walked_cells", "mean_time_s"]
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(agg)
    print("machine:", machine_info())


if __name__ == "__main__":
    main()
