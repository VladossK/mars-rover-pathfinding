"""Spot check: re-run both planners with the code in this repository and compare
with the stored per-route results in results_dual/.

Proves that results_dual/ was produced by this code (same DEM, pairs, cost surface,
traversability rule). Also stores the route vertices used for Figure 2 of the note.

Run:   py -3.11 experiments/reproduce_check.py
Output: results_supplementary/reproduce_check.csv
        results_supplementary/routes/route_<backend>_<angle>_pair<id>.csv
"""
from __future__ import annotations

import csv
import time

from _common import OUT_ROOT, RESULTS_DUAL, load_inputs, machine_info, make_backend
from rover_sweep.pathfinder import path_length_meters, warmup

# (angle, pair ids) - pair ids are 1-based ("iteration" column of paths.csv)
CHECKS = [(3, range(1, 6)), (5, range(1, 6)), (10, range(1, 6)),
          (20, range(1, 6)), (30, range(1, 6)), (90, range(1, 3))]
TOL_M = 0.01  # CSV stores lengths rounded to 1 mm


def stored(backend: str, angle: int) -> dict[int, dict]:
    folder = "hybrid_60_90" if backend == "hybrid" and angle >= 60 else backend
    with open(RESULTS_DUAL / folder / f"angle_{angle:02d}" / "paths.csv", encoding="utf-8") as f:
        return {int(r["iteration"]): r for r in csv.DictReader(f)}


def main():
    OUT_ROOT.mkdir(exist_ok=True)
    (OUT_ROOT / "routes").mkdir(exist_ok=True)
    warmup()
    ctx, pairs = load_inputs()
    rows, n_bad = [], 0
    for backend_name in ("astar", "hybrid"):
        be = make_backend(backend_name)
        for angle, ids in CHECKS:
            be.prepare(ctx, float(angle))
            ref = stored(backend_name, angle)
            for pid in ids:
                sr, sc, er, ec = (int(v) for v in pairs[pid - 1])
                t0 = time.perf_counter()
                path = be.find_path((sr, sc), (er, ec))
                dt = time.perf_counter() - t0
                new_len = path_length_meters(path, ctx.W, ctx.pixel_size) if path is not None else None
                r = ref[pid]
                old_len = float(r["path_len_m"]) if r["path_len_m"] else None
                same = (new_len is None and old_len is None) or (
                    new_len is not None and old_len is not None and abs(new_len - old_len) <= TOL_M)
                n_bad += not same
                rows.append({"backend": backend_name, "angle": angle, "pair_id": pid,
                             "stored_path_len_m": r["path_len_m"],
                             "recomputed_path_len_m": "" if new_len is None else round(new_len, 3),
                             "match": int(same), "time_s": round(dt, 3)})
                print(f"{backend_name:6s} {angle:2d}deg pair {pid:3d}: stored={r['path_len_m']:>12s} "
                      f"now={'' if new_len is None else f'{new_len:.3f}':>12s}  {'OK' if same else 'MISMATCH'}",
                      flush=True)
                if path is not None and pid == 1 and angle in (5, 10):
                    with open(OUT_ROOT / "routes" / f"route_{backend_name}_{angle:02d}_pair{pid:03d}.csv",
                              "w", newline="", encoding="utf-8") as f:
                        w = csv.writer(f)
                        w.writerow(["row", "col"])
                        for idx in path.tolist():
                            w.writerow([idx // ctx.W, idx % ctx.W])
    with open(OUT_ROOT / "reproduce_check.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\n{len(rows) - n_bad}/{len(rows)} routes match the stored results.  machine: {machine_info()}")
    raise SystemExit(1 if n_bad else 0)


if __name__ == "__main__":
    main()
