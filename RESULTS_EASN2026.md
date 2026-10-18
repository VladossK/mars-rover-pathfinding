# Results behind the EASN 2026 abstract

This branch is the exact code state that produced the numbers in the abstract
"Shortest route method adaptation for a planetary rover motion with slope limitation
based on Mars Express topographic data" (EASN 2026).

- Runs: `run_dual_sweep.py` (A* + hybrid), `run_hybrid_full.py`, `run_hybrid_tail.py` (hybrid 60–90°).
- Thresholds: 1–20° step 1, 25–50° step 5, 60–90° step 10 (30 values); 200 pairs, seed 42
  (`pairs_cache/…_n200.csv`), reachability-map start from seed 7777 = (1000, 976).
- Traversability: per-edge rule — a step between neighbouring cells is allowed if its slope ≤ θ
  (same rule for A*, Dijkstra reachability and Theta* steps).
- Hybrid: Dijkstra reachability + Theta* with cost surface `k_slope = 1`, `k_rough = 0`.
- Path cap: paths longer than 5× the straight line are counted as failures (5 hybrid paths at 5–7°).
- Results: `results_dual/{astar,hybrid,hybrid_60_90}/` (per-pair `paths.csv`, `summary.csv`;
  PNG maps are not committed).
- Headline numbers: `python compute_abstract_metrics.py` → A* 1.156, hybrid 1.114, −3.6 % length.

Known caveat: Figure 1 of the abstract was produced by an earlier preliminary run that used a
stricter cell-based rule (cell passable iff its max slope to 8 neighbours ≤ θ). With the per-edge
rule used for the numbers, the 10° reachability map is `results_dual/astar/angle_10/reachability.png`.
