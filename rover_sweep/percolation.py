"""Percolation analysis on slope-thresholded Mars DEM.

Treats the DEM as a 2D lattice where a site (cell) is "open" iff its max
8-neighbor slope is below the threshold theta. Sweeping theta is equivalent
to sweeping the site-occupation probability p in classical site percolation:
small theta -> few open sites (p small) -> only small clusters;
large theta -> most sites open (p ~ 1) -> a giant spanning cluster.

At a critical theta_c the giant cluster appears (geometric phase transition).
The susceptibility-like quantity chi = sum(s^2) / N_valid (sum over clusters
excluding the giant) peaks near theta_c; the giant-cluster fraction
P_inf(theta) = giant_size / N_valid plays the role of the order parameter.

Default connectivity is 8 to match the 8-connected graph used by the astar /
hybrid / hfm backends, so the cluster structure here is directly the connected
components of the cell-based passable mask used by hybrid / hfm.

References:
- Stauffer & Aharony, Introduction to Percolation Theory, 2nd ed., 1994.
  2D site percolation on the square lattice with Moore (8-) neighborhood:
  p_c approximately 0.4073.
"""
from __future__ import annotations
import numpy as np
from scipy.ndimage import label


_STRUCT_8 = np.array([[1, 1, 1],
                      [1, 1, 1],
                      [1, 1, 1]], dtype=np.int32)


def passable_mask_cell(slope_deg: np.ndarray, valid_mask: np.ndarray,
                        theta_deg: float) -> np.ndarray:
    """Cell-based passability: open iff slope <= theta AND cell is valid (not NoData)."""
    return (slope_deg <= float(theta_deg)) & valid_mask


def cluster_sizes(passable_mask: np.ndarray, connectivity: int = 8) -> np.ndarray:
    """Sorted (descending) array of connected-component sizes in pixels.

    connectivity: 4 (von Neumann) or 8 (Moore). 8 matches the planner graph.
    Background (mask == 0) is excluded; an empty mask returns an empty array.
    """
    if connectivity == 8:
        structure = _STRUCT_8
    elif connectivity == 4:
        structure = None
    else:
        raise ValueError(f"connectivity must be 4 or 8, got {connectivity}")
    labeled, n_labels = label(passable_mask, structure=structure)
    if n_labels == 0:
        return np.zeros(0, dtype=np.int64)
    counts = np.bincount(labeled.ravel(), minlength=n_labels + 1)[1:]
    counts = counts.astype(np.int64, copy=False)
    order = np.argsort(counts)[::-1]
    return counts[order]


def percolation_stats(
    slope_deg: np.ndarray,
    valid_mask: np.ndarray,
    theta_deg: float,
    connectivity: int = 8,
) -> dict:
    """Compute percolation observables at one slope threshold.

    Returns dict (intended for direct merging into summary.csv):
        theta_deg
        n_valid              total non-NoData cells
        n_open               cells with slope <= theta
        p_open               n_open / n_valid (control parameter)
        n_clusters
        giant_size           pixels in largest cluster
        giant_frac           giant_size / n_valid (order parameter P_inf)
        mean_size_excl       arithmetic mean cluster size, excluding giant
        site_mean_size_excl  sum(s^2) / sum(s), site-weighted (Stauffer "S")
        chi                  sum(s^2 excl giant) / n_valid (susceptibility)
        max_cluster_size     == giant_size, kept for CSV symmetry
    """
    passable = passable_mask_cell(slope_deg, valid_mask, theta_deg)
    sizes = cluster_sizes(passable, connectivity=connectivity)

    n_valid = int(valid_mask.sum())
    n_open = int(passable.sum())
    n_clusters = int(sizes.size)

    out = {
        "theta_deg": float(theta_deg),
        "n_valid": n_valid,
        "n_open": n_open,
        "p_open": (n_open / n_valid) if n_valid else 0.0,
        "n_clusters": n_clusters,
        "giant_size": 0,
        "giant_frac": 0.0,
        "mean_size_excl": 0.0,
        "site_mean_size_excl": 0.0,
        "chi": 0.0,
        "max_cluster_size": 0,
    }
    if n_clusters == 0:
        return out

    giant = int(sizes[0])
    out["giant_size"] = giant
    out["max_cluster_size"] = giant
    out["giant_frac"] = (giant / n_valid) if n_valid else 0.0

    if n_clusters >= 2:
        rest = sizes[1:].astype(np.float64)
        sum_s = float(rest.sum())
        sum_s2 = float((rest * rest).sum())
        out["mean_size_excl"] = sum_s / (n_clusters - 1)
        out["site_mean_size_excl"] = (sum_s2 / sum_s) if sum_s > 0 else 0.0
        out["chi"] = (sum_s2 / n_valid) if n_valid else 0.0
    return out


def cluster_size_histogram(sizes: np.ndarray, n_bins: int = 30,
                            min_size: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Log-binned cluster-size density n_s, used to fit n_s ~ s^(-tau) at theta_c.

    Call with sizes[1:] (excluding the giant cluster) when fitting.
    Returns (bin_centers, density) with empty bins removed.
    """
    if sizes.size == 0:
        return np.zeros(0), np.zeros(0)
    s_min = max(int(min_size), 1)
    s_max = int(sizes.max())
    if s_max < s_min:
        return np.zeros(0), np.zeros(0)
    edges = np.logspace(np.log10(s_min), np.log10(s_max + 1), n_bins)
    counts, _ = np.histogram(sizes, bins=edges)
    widths = np.diff(edges)
    centers = 0.5 * (edges[:-1] + edges[1:])
    with np.errstate(divide="ignore", invalid="ignore"):
        density = counts / widths / max(sizes.size, 1)
    nz = (counts > 0) & np.isfinite(density)
    return centers[nz], density[nz]
