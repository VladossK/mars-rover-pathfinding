# Response to the repository review "Analysis of the mars-rover-pathfinding repository" (commit 2c24ce3, 2026-12-14)

The analysis checked branch `main` at commit 2c24ce3. That commit is the **initial May 2026
code**, not the version that produced the reported results. The reported results were produced
by the code published on branch `easn-2026-abstract` (commit 6131d17, 2026-10-19), which is the
basis of this release (tag `v1.0-easn2026`). The points of the analysis are answered for that
version below.

## Main finding: "the code is not the one that produced the results"

Confirmed for 2c24ce3, resolved in this release. With the code here, pair 1 at θ = 10° gives
**287.2 km (A\*) and 276.4 km (Dijkstra + Theta\*)**, as in Figure 2 of the article; the
analysis obtained 276.4 km only after removing the infinite costs — this version has the same
behaviour. `experiments/reproduce_check.py` re-runs 54 routes (both planners, θ = 3, 5, 10, 20,
30, 90°) and all 54 lengths equal the stored values in `results_dual/` to the millimetre
(`results_supplementary/reproduce_check.csv`).

## Section 1 — discrepancies

| Point | In 2c24ce3 | In this release |
|---|---|---|
| Hybrid reachability by fast marching, not Dijkstra | yes | `HybridBackend.reachability` = `full_dijkstra` on the per-edge CSR graph (`backends.py`) |
| Hybrid uses a per-cell mask | yes (`max slope ≤ θ`) | the cost mask uses `min_slope_deg` (see Section 2 below); traversability is per-edge everywhere |
| Theta\* mixes two traversability models | yes | no: the only cells given +∞ cost have **no** feasible edge, so no route can enter them |
| No script runs both methods over 30 thresholds on a shared pair file | yes | `run_dual_sweep.py`, `run_hybrid_full.py`, `run_hybrid_tail.py`; pairs in `pairs_cache/…_seed42_n200.csv` |
| No stored per-route results | yes | `results_dual/` — 30 thresholds × 200 routes × 2 planners, `paths.csv` + `summary.csv` |
| Window coordinates cannot be checked (no GeoTransform) | yes | still true; stated in README §5 and the note's limitations |

## Section 2 — infinite cost in the hybrid backend

In this release `HybridBackend.prepare` sets `effective[~passable] = inf` with
`passable = (min_slope_deg <= θ) & valid`, where `min_slope_deg` is the **smallest** slope from
the cell to any valid neighbour. A cell is therefore blocked only when every edge touching it
is steeper than θ. Theta\* moves only along feasible edges and its line-of-sight test checks
every Bresenham step with the same per-edge rule, so such a cell can be neither a vertex nor
crossed by a segment, and no `g` value becomes infinite.

Checked on the analysis' own sample (pairs 1–12, θ = 5° and 10°) with
`experiments/check_infinite_cost.py`: the routes with and without the +∞ cells are **identical
in 24 of 24 cases**, every goal cost is finite, and the lengths equal the "Theta\* (finite cost)"
column of the analysis (e.g. 276.4, 165.6, 389.3 km at 10°) —
`results_supplementary/check_infinite_cost.csv`. The five routes rejected by the 5× cap are the
same pairs for A\*, which has no cost surface (`results_supplementary/detour_failures.csv`).

## Section 3 — reviewer remarks

| Remark | Status |
|---|---|
| "Hybridity" not justified | Correct as a description: the Dijkstra field gives the reachability map and inaccessible area; Theta\* builds the routes on the same graph. The two parts have separate roles; this is how Section 4.2 of the note describes it. |
| Unequal conditions (different objectives) | Correct; stated as limitation 2 of the note. A pure-length Theta\* run on 30 pairs (30–90°) is in `results_supplementary/length_only*.csv`. |
| Pixel 178 m instead of 200 m | Correct; stated as limitation 1 of the note. Not recalculated (affects both planners equally). |
| Theta\* cost inflated by the objective | Correct; quantified in Section 7 of the note and by `experiments/theta_instrumented.py` and `experiments/length_only.py`. |
| Contradiction in solved routes at 5–7° | Resolved by the CSVs: solved counts are identical for both planners at every threshold; the 5 cap failures affect the same pairs for both planners. |

## Section 4 — methodological remarks

* **4.1 segment cost from two end cells** — true; documented (README §5 item 3, note Section 4.3).
* **4.2 3D length and slope statistics for Theta\*** — true; these columns are vertex-based and
  approximate for Theta\*; none is used in the abstract or the note (README §4).
* **4.3** "Lazy Theta\*" header corrected to "Theta\*"; README rewritten (Tobler reference and the
  laptop performance table removed, hardware of the reported runs stated); reference point
  documented as seed 7777 → (1000, 976); `Data/` and `Path_Data.csv` moved to `legacy/` with an
  explanation.

## Section 5 — timing conditions

Stated in README §3 (single-threaded Numba kernels, JIT excluded, `perf_counter` around
`find_path` only, A\* array re-initialisation vs Theta\* generation counter).

## Section 6 — recommendations

| # | Recommendation | Done |
|---|---|---|
| 1 | Publish the exact version with a tag, and the 30-threshold script | yes — `v1.0-easn2026` |
| 2 | Remove +inf from the effective cost | not needed in this version (see Section 2); code left unchanged so that it remains the code that produced the results |
| 3 | Store the pair file and the per-route results | yes — `pairs_cache/`, `results_dual/` |
| 4 | Re-crop the DEM with georeferencing, 200·cos φ east–west | not done; listed as a limitation |
| 5 | Pure-length Theta\* (and 16-connected A\*) on the same pairs | pure-length Theta\*: `experiments/length_only.py`; 16-connected A\*: not done |
| 6 | Rasterise Theta\* paths for 3D metrics; segment cost | not done; columns marked approximate, not used in results |
| 7 | Label `Data/` and `Path_Data.csv`; update README | yes |
