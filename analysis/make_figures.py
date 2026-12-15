"""Draw Figures 2 and 4 of the technical note from stored results.

Figure 1 (reachability, A*, 10 deg; and the 5 deg variant) and Figure 3 (reachability vs
threshold) are written by the sweep itself:
    results_dual/astar/angle_10/reachability.png
    results_dual/astar/angle_05/reachability.png
    results_dual/astar/unreachable_vs_angle.png

Figure 2 needs the route vertices of pair 1 at 10 deg, which the sweep does not store;
they are written by experiments/reproduce_check.py (which also confirms the lengths
equal results_dual).

Run:    py -3.11 experiments/reproduce_check.py   (once, for the routes)
        py -3.11 analysis/note_numbers.py          (fixed-set CSV for Figure 4b)
        py -3.11 analysis/make_figures.py
Output: figures/Figure2_routes_A-star_vs_hybrid_10deg.png
        figures/Figure4_comparison_metrics.png
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from rover_sweep import config  # noqa: E402
from rover_sweep.dem_loader import load_dem  # noqa: E402

SUP = ROOT / "results_supplementary"
FIG = ROOT / "figures"
C_A, C_H = "#404040", "#2040c0"


def read_csv(p):
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def route(backend, angle, pid=1):
    rows = read_csv(SUP / "routes" / f"route_{backend}_{angle:02d}_pair{pid:03d}.csv")
    return np.array([[int(r["row"]), int(r["col"])] for r in rows])


def length_km(rc, px=200.0):
    d = np.diff(rc, axis=0).astype(float)
    return float(np.hypot(d[:, 0], d[:, 1]).sum() * px / 1000)


def figure2(angle=10, pid=1, window=(820, 1120, 980, 1280)):
    elev, valid, _ = load_dem(config.TIFF_FILE, elev_offset="auto")
    ra, rh = route("astar", angle, pid), route("hybrid", angle, pid)
    s, e = ra[0], ra[-1]
    straight = float(np.hypot(*(s - e)) * 200 / 1000)
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 5.1), gridspec_kw={"width_ratios": [1, 1.15]})
    r0, r1, c0, c1 = window
    for k, ax in enumerate(axes):
        im = ax.imshow(np.where(valid, elev, np.nan), cmap="gist_earth", origin="upper")
        ax.plot(ra[:, 1], ra[:, 0], "-", color="#d62728", lw=1.6, label=f"A* ({length_km(ra):.1f} km)")
        ax.plot(rh[:, 1], rh[:, 0], "--", color=C_H, lw=1.6,
                label=f"Dijkstra + Theta* ({length_km(rh):.1f} km)")
        ax.set_xlabel("Column (px)")
        ax.set_ylabel("Row (px)")
        if k == 0:
            ax.scatter([s[1]], [s[0]], c="lime", s=50, edgecolor="k", zorder=5)
            ax.scatter([e[1]], [e[0]], c="magenta", s=50, edgecolor="k", zorder=5)
            ax.add_patch(Rectangle((c0, r0), c1 - c0, r1 - r0, fill=False, lw=1))
            ax.set_xlim(700, 1700)
            ax.set_ylim(1400, 100)
            ax.legend(loc="upper left", fontsize=8)
            ax.set_title(f"(a) Pair {pid}, θ = {angle}°, straight line {straight:.1f} km", fontsize=10)
        else:
            ax.set_xlim(c0, c1)
            ax.set_ylim(r1, r0)
            ax.set_title("(b) Detail of the marked window", fontsize=10)
            fig.colorbar(im, ax=ax, label="Elevation (m)")
    fig.tight_layout()
    out = FIG / f"Figure2_routes_A-star_vs_hybrid_{angle}deg.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("wrote", out)


def figure4():
    m = read_csv(SUP / "metrics_by_angle.csv")
    fx = {int(r["angle"]): r for r in read_csv(SUP / "fixed_set_eta.csv")}
    n_fixed = int(next(iter(fx.values()))["n_pairs"])
    ang = [int(r["angle"]) for r in m]
    x = np.arange(len(ang))
    g = lambda k: np.array([float(r[k]) for r in m])  # noqa: E731
    plt.rcParams["font.family"] = "serif"
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    kw_a = dict(color=C_A, marker="o", ms=3, lw=1.5, label="A*")
    kw_h = dict(color=C_H, marker="x", ms=5, lw=1.5, ls="--", label="Dijkstra + Theta*")
    ax[0].plot(x, g("solved_routes"), **kw_a)
    ax[0].plot(x, g("solved_routes"), **kw_h)
    ax[0].set_ylabel("Solved routes (of 200)")
    ax[0].set_title("(a) Route reachability")
    ax[1].plot(x, g("eta_astar"), **kw_a)
    ax[1].plot(x, g("eta_hybrid"), **kw_h)
    xf = [i for i, a in enumerate(ang) if a in fx]
    ax[1].plot(xf, [float(fx[ang[i]]["eta_astar_fixed"]) for i in xf], color="0.6", lw=1,
               label=f"A*, fixed {n_fixed} pairs")
    ax[1].plot(xf, [float(fx[ang[i]]["eta_hybrid_fixed"]) for i in xf], color="#6a8ee0", lw=1.2, ls=":",
               label=f"Hybrid, fixed {n_fixed} pairs")
    ax[1].axhline(1.0, color="0.5", lw=0.7, ls=":")
    ax[1].set_ylabel("Path length / straight-line distance")
    ax[1].set_title("(b) Path efficiency")
    ax[2].semilogy(x, g("time_astar_s"), **kw_a)
    ax[2].semilogy(x, g("time_hybrid_s"), **kw_h)
    ax[2].set_ylabel("Mean computation time per route (s)")
    ax[2].set_title("(c) Computational cost")
    for a in ax:
        a.set_xticks(x[::2])
        a.set_xticklabels([str(v) for v in ang[::2]])
        a.set_xlabel("Maximum traversable slope θ (deg)")
        a.grid(alpha=0.3)
        a.legend(fontsize=7)
    fig.tight_layout()
    out = FIG / "Figure4_comparison_metrics.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    figure4()
    figure2()
