# legacy/: early prototype code (not used for the reported results)

These files belong to the first development stages described in Section 5 of the
technical note. They are kept for the record only; no number in the abstract or the
technical note comes from them.

| File | What it is |
|---|---|
| `rover_pathfinder.py`, `reachability_map.py`, `TIF_To_MAT_Test.py` | first prototype scripts (plain Dijkstra / A* on the DEM) |
| `Path_Data.csv`, `Data/Path_Data_*.csv` | prototype output. Lengths in `Data/` are in **pixels**, thresholds 0–90° mostly in 5° steps, new random pairs on every run — not comparable with `results_dual/` |
| `results_test3/` | 2-threshold trial run of the package (5°, 10°) made before the main sweep |
| `pairs_*_n5.csv`, `pairs_*_n50.csv` | small pair files used while testing; the reported runs use `pairs_cache/…_n200.csv` |
| `Gdal.txt` | GDAL installation note |

The reported results are in `results_dual/` and are produced by `rover_sweep/` through
`run_dual_sweep.py` and `run_hybrid_tail.py` (see the top-level README).
