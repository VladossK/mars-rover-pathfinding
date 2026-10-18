"""Recompute the headline numbers of the EASN 2026 abstract from results_dual.

Method (reconstructed from the abstract numbers):
  for every slope threshold, path efficiency = mean_path_len_m / mean_vec_2d_m
  (both taken from summary.csv, i.e. over the pairs each backend solved);
  the reported value is the plain average of that ratio over all 30 thresholds.
  Path-length reduction = 1 - mean(hybrid mean_path_len_m) / mean(astar mean_path_len_m)
  over the same 30 thresholds.

Expected output: A* 1.156, hybrid 1.114, reduction ~3.6 %.

Run:  python compute_abstract_metrics.py
"""
import csv
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent / "results_dual"


def load(*names):
    rows = {}
    for n in names:
        p = ROOT / n / "summary.csv"
        if p.exists():
            with open(p, encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    rows[int(r["angle"])] = r
    return rows


def main():
    a = load("astar")
    h = load("hybrid", "hybrid_60_90")
    angles = sorted(set(a) & set(h))
    ra = [float(a[x]["mean_path_len_m"]) / float(a[x]["mean_vec_2d_m"]) for x in angles]
    rh = [float(h[x]["mean_path_len_m"]) / float(h[x]["mean_vec_2d_m"]) for x in angles]
    la = mean(float(a[x]["mean_path_len_m"]) for x in angles)
    lh = mean(float(h[x]["mean_path_len_m"]) for x in angles)
    print(f"thresholds: {len(angles)}  ({angles[0]}..{angles[-1]} deg)")
    print("angle  succ_A  succ_H  ratio_A  ratio_H")
    for x, p, q in zip(angles, ra, rh):
        print(f"{x:5d}  {a[x]['n_success']:>6}  {h[x]['n_success']:>6}  {p:7.3f}  {q:7.3f}")
    print(f"\npath length / straight line:  A* {mean(ra):.3f}   hybrid {mean(rh):.3f}")
    print(f"mean path length reduction:   {100 * (1 - lh / la):.2f} %")


if __name__ == "__main__":
    main()
