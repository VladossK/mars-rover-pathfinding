# Statements of the technical note and where they come from

Technical note: *Slope-Constrained Route Planning for a Planetary Rover on MOLA–HRSC
Topography: Implementation and Experimental Procedure* (version 5).
"S" = stored result of the reported run, "R" = recomputed by a script in this repository.
All values below were checked against the files on 2026-12-15.

## Sections 2–4, 6 — data, model, methods, design

| Statement | Evidence |
|---|---|
| 2000 × 2000 window, UInt16 with 32 768 m offset, no missing values | `rover_sweep/dem_loader.py`; DEM statistics in the `.tif.aux.xml` (100 % valid) |
| Move allowed iff slope of the edge ≤ θ (Eq. 1), same graph for A\*, Dijkstra and Theta\* steps | `graph_builder.build_edge_mask`, `pathfinder.astar_core`, `pathfinder.theta_star_core` + `_line_of_sight_clear` |
| A\*: cost = horizontal length, Euclidean heuristic | `pathfinder.astar_core` |
| Dijkstra on a CSR adjacency matrix, edge weight = horizontal length, cell area 0.04 km² | `graph_builder.edge_mask_to_csr`, `reachability.full_dijkstra`, `reachability.reachability_stats` |
| Theta\*: visibility by Bresenham, segment cost = 3D length × mean end-cell cost, Eq. 2 with k_s = 1, k_r = 0 | `pathfinder.theta_star_core`, `cost_surface.build_cost_map`, `config.COST_K_SLOPE/ROUGH` |
| 30 thresholds; 200 pairs, seed 42, identical for all θ and both planners | `run_dual_sweep.py`, `run_hybrid_tail.py`, `pairs_cache/…_seed42_n200.csv`; `pairs_used.csv` in each result folder is identical to it |
| Reference point (1000, 976), seed 7777 | `sweep.pick_reach_start`, `config.REACH_SEED` |
| Failure: no path, or path > 5 × straight line | `config.MAX_PATH_DETOUR_FACTOR`, `sweep.run_angle` |
| A single A\* query takes about 0.1 s | S: `results_dual/astar/summary.csv` (`mean_time_ms`) |
| Hybrid 60–90° computed in a separate run on the same pairs | `results_dual/hybrid_60_90/` (`run_hybrid_tail.py`) |
| Per-cell rule, FMM (CPU/GPU) and percolation explored but not used | `backends.HfmBackend`, `percolation.py`, `audit.py` — not called by the run scripts |

## Section 7 — results

Script: `py -3.11 analysis/note_numbers.py` (R, from S). Output in `results_supplementary/`.

| Statement | Value in files | File |
|---|---|---|
| 1 of 200 routes at 1°, all 200 from 14° | 1; 14° | `metrics_by_angle.csv` |
| Inaccessible area ~40 000 km² → a few thousand km² between 5° and 10° | 41 241 km² at 5° → 1 902 km² at 10° | `metrics_by_angle.csv` |
| Solved routes identical for both planners at every θ | identical at all 30 | `metrics_by_angle.csv` |
| η = 1.156 (A\*) and 1.114 (hybrid), length −3.6 % | 1.156 / 1.114 / −3.6 % | `compute_abstract_metrics.py`, `table2.csv` |
| Δη ≈ 0.06–0.07 at 2–3°, about 12–13 km per route | 0.070, 0.058; 13.0, 11.7 km | `metrics_by_angle.csv` |
| Δη ≈ 0.03 at 10–13° | 0.030, 0.030, 0.029, 0.030 | `metrics_by_angle.csv` |
| Hybrid η → 1.00, A\* ≈ 1.06 at large θ | 1.000 / 1.056 | `metrics_by_angle.csv` |
| A\* ≈ 0.1 s; hybrid 1–4 s at low/moderate θ, up to ≈ 45 s | A\* 0.10–0.18 s at 2–90° (0.008 s at 1°, one route); hybrid 1.0–4.0 s at 2–20°, max 45.7 s | `metrics_by_angle.csv` |
| Mean time 11.5 s vs 0.11 s | 11.5 / 0.11 | `table2.csv` |
| Table 2 (all cells) | identical | `table2.csv` |
| 62 pairs solvable at every θ ≥ 3°; 64 at 4° | 62; 64 | `fixed_set_pairs.csv` |
| η of these pairs 1.456 → 1.223 from 3° to 4° | 1.456 → 1.223 | `fixed_set_eta.csv` |
| 37 new pairs at 5°, detour median 1.83, max 4.47 | 37; 1.83; 4.47 | printed by `note_numbers.py` |
| On the fixed set η decreases monotonically (A\*), largest hybrid increase 0.001 | A\* +0.000, hybrid +0.0009 | `fixed_set_eta.csv` |
| Steepest slope in the window 51° | 51.0° | printed by every sweep (`slope.max`) |
| Instrumented run on four pairs: ≈ 0.3 M expanded nodes, 2.5–3 M visibility checks; segment 41 / 127 / 649 cells at 10 / 30 / 50° | segment 41.0 / 127.2 / 649.1 cells at 10 / 30 / 50° ✓; expanded 0.30–0.38 M and checks 2.3–3.1 M at 10–90° (up to 0.56 M / 4.1 M at 6–7°); identical results at 45–90° | `theta_instrumented_by_angle.csv` (`experiments/theta_instrumented.py`, pairs 1–4) |
| Pure-length objective, 30 pairs: 0.2–0.3 s per route at 30–90° | **not reproduced**: mean 0.53–0.82 s, median 0.42–0.47 s per route at 30–90° (reported planner on the same pairs: 5–42 s); η = 1.000 at every θ ≥ 35° | `length_only_by_angle.csv` (`experiments/length_only.py`, pairs 1–30) |

## Figures

| Figure | File | Produced by |
|---|---|---|
| Fig. 1 (A\*, 10°; article: 5° and 10°) | `results_dual/astar/angle_10/reachability.png`, `angle_05/reachability.png` | the sweep (byte-identical to the figures used) |
| Fig. 2 (pair 1, 10°: 287.2 vs 276.4 km) | `figures/Figure2_routes_A-star_vs_hybrid_10deg.png` | `experiments/reproduce_check.py` + `analysis/make_figures.py` |
| Fig. 3 | `results_dual/astar/unreachable_vs_angle.png` | the sweep (byte-identical) |
| Fig. 4 | `figures/Figure4_comparison_metrics.png` | `analysis/note_numbers.py` + `analysis/make_figures.py` |

## Section 8 — limitations

| Statement | Evidence |
|---|---|
| 200 m assumed on both axes (≈ 178 m E–W at 27° N) | `config.PIXEL_SIZE`; not corrected |
| Hybrid optimises slope-weighted length | `cost_surface.build_cost_map`; pure-length variant in `length_only*.csv` |
| Routes > 5 × straight line rejected | `detour_failures.csv`: pairs 53, 141, 156 at 5°, pair 53 at 6° and 7° — **for both planners** (5 routes each, 10 of 12 000) |
| Abstract Fig. 1 from an earlier per-cell run | not reproducible from this code by design; the final-run map is Fig. 1 of the note |

### Correction to the text

Section 8 of the note (and the article) says the 5× cap "affected only five routes of the
hybrid planner at 5–7° out of 6000". The files show the same five pairs rejected **for both
planners** (5 of 6000 per planner). Suggested wording: *"this affected five routes of each
planner (the same pairs, at 5–7°) out of 6000 and has practically no effect on the means."*

Section 7 says that with a pure-length objective the planner "needed only 0.2–0.3 s per route
at 30–90°". Re-measured on the same machine (pairs 1–30, `k_slope = 0`), the time is **0.53–0.82 s
on average, 0.42–0.47 s median** (a horizontal-only length objective gave 0.5–0.9 s as well). The
original 0.2–0.3 s cannot be traced to any stored output. The conclusion of the paragraph holds
(the slow hybrid times come from the slope term of Eq. 2: 50–80× faster without it). Suggested
wording: *"…the same planner needed only about 0.5–0.8 s per route at 30–90° (median 0.4–0.5 s),
against 5–42 s with the slope term"* — values from `results_supplementary/length_only_by_angle.csv`.

The instrumented-run sentence ("expanded nodes near 0.3 million and visibility checks near
2.5–3 million at every threshold") holds for 10–90°; at 6–7° the counts reach 0.56 M and 4.1 M.
Optional precision: *"…near 0.3–0.4 million and 2.3–3.1 million at every threshold from 10°"*.
