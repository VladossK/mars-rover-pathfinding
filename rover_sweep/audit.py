"""Backend-equivalence audit on compare.py output.

Reads per-backend paths.csv files produced by `python -m rover_sweep.compare`,
aligns rows by iteration index (same seed -> same start/end pair across backends),
computes per-pair deltas, runs paired statistical tests (Wilcoxon signed-rank,
sign test) and two-sample tests (Kolmogorov-Smirnov), and exports:

    audit_pairs.csv     long-format per (angle, iteration, backend)
    audit_stats.csv     per (angle, backend_a, backend_b, metric) test stats
    audit_pareto.png    mean compute time vs mean detour per backend
    audit_deltas.png    mean delta vs slope threshold per metric/backend pair

CLI:
    python -m rover_sweep.audit --results-dir results_compare
"""
from __future__ import annotations
import argparse
import csv
import itertools
from pathlib import Path

import numpy as np


_METRICS_CONTINUOUS = [
    "path_len_m",
    "path_len_3d_m",
    "path_max_slope_deg",
    "path_mean_slope_deg",
    "climb_m",
    "descent_m",
    "detour_factor",
    "time_ms",
]


def _to_float(x):
    try:
        v = float(x)
        return v if np.isfinite(v) else np.nan
    except (TypeError, ValueError):
        return np.nan


def load_paths_csv(path: Path) -> dict:
    """Load one paths.csv into a dict of numpy arrays keyed by column."""
    cols: dict[str, list] = {}
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            for k, v in row.items():
                cols.setdefault(k, []).append(v)
    arrs: dict = {}
    numeric = set(_METRICS_CONTINUOUS) | {"vec_2d_m", "vec_3d_m", "iteration", "success"}
    for k, v in cols.items():
        if k in numeric:
            arrs[k] = np.array([_to_float(x) for x in v], dtype=np.float64)
        else:
            arrs[k] = np.array(v, dtype=object)
    if "iteration" in arrs:
        arrs["iteration"] = arrs["iteration"].astype(np.int64)
    if "success" in arrs:
        arrs["success"] = arrs["success"].astype(np.int64)
    return arrs


def discover_results(results_dir: Path) -> dict[str, dict[int, Path]]:
    """Walk results_compare/{backend}/[_a{NN}/]angle_{NN}/paths.csv.

    Returns {backend: {angle: csv_path}}.
    """
    out: dict[str, dict[int, Path]] = {}
    if not results_dir.exists():
        return out
    for backend_dir in sorted(results_dir.iterdir()):
        if not backend_dir.is_dir():
            continue
        per_angle: dict[int, Path] = {}
        for sub in backend_dir.rglob("paths.csv"):
            parent = sub.parent.name
            if parent.startswith("angle_"):
                try:
                    angle = int(parent.split("_")[1])
                    per_angle[angle] = sub
                except (IndexError, ValueError):
                    continue
        if per_angle:
            out[backend_dir.name] = per_angle
    return out


def pair_align(per_backend: dict[str, dict]) -> dict:
    """Align rows from N backends by iteration index. Returns aligned columns."""
    if not per_backend:
        return {"iterations": np.zeros(0, dtype=np.int64)}
    sets = [set(arr["iteration"].tolist()) for arr in per_backend.values()]
    common = sorted(set.intersection(*sets))
    common_arr = np.array(common, dtype=np.int64)
    out: dict = {"iterations": common_arr}
    for name, arr in per_backend.items():
        it_to_idx = {int(v): i for i, v in enumerate(arr["iteration"].tolist())}
        idx = np.array([it_to_idx[i] for i in common], dtype=np.int64)
        cols = {}
        for m in _METRICS_CONTINUOUS:
            if m in arr:
                cols[m] = arr[m][idx]
        if "success" in arr:
            cols["success"] = arr["success"][idx]
        out[name] = cols
    return out


def paired_stats(delta: np.ndarray) -> dict:
    """Per-pair Δ statistics with Wilcoxon signed-rank and sign test."""
    d = delta[np.isfinite(delta)]
    n = int(d.size)
    out = {"n": n, "mean": np.nan, "median": np.nan, "std": np.nan,
           "n_pos": 0, "n_neg": 0,
           "sign_test_p": np.nan, "wilcoxon_W": np.nan, "wilcoxon_p": np.nan}
    if n == 0:
        return out
    out.update(mean=float(d.mean()), median=float(np.median(d)),
               std=float(d.std(ddof=1)) if n > 1 else 0.0,
               n_pos=int((d > 0).sum()), n_neg=int((d < 0).sum()))
    try:
        from scipy.stats import wilcoxon, binomtest
        n_eff = out["n_pos"] + out["n_neg"]
        if n_eff > 0:
            out["sign_test_p"] = float(
                binomtest(out["n_pos"], n_eff, p=0.5, alternative="two-sided").pvalue
            )
        if n_eff > 0:
            try:
                res = wilcoxon(d, zero_method="wilcox", alternative="two-sided")
                out["wilcoxon_W"] = float(res.statistic)
                out["wilcoxon_p"] = float(res.pvalue)
            except Exception:
                pass
    except ImportError:
        pass
    return out


def ks_test(a: np.ndarray, b: np.ndarray) -> dict:
    """Two-sample KS test on independent-distribution view."""
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    out = {"ks_D": np.nan, "ks_p": np.nan, "n_a": int(a.size), "n_b": int(b.size)}
    if a.size < 2 or b.size < 2:
        return out
    try:
        from scipy.stats import ks_2samp
        res = ks_2samp(a, b)
        out["ks_D"] = float(res.statistic)
        out["ks_p"] = float(res.pvalue)
    except ImportError:
        pass
    return out


def audit_one_angle(per_backend_angle: dict[str, dict], angle: int):
    """Return (pair_rows, stats_rows) for one slope angle."""
    aligned = pair_align(per_backend_angle)
    its = aligned["iterations"]
    n = int(its.size)
    pair_rows: list[dict] = []
    stats_rows: list[dict] = []

    for i in range(n):
        for name in per_backend_angle:
            row = {"angle": angle, "iteration": int(its[i]), "backend": name}
            for m in _METRICS_CONTINUOUS:
                if m in aligned[name]:
                    row[m] = float(aligned[name][m][i])
            if "success" in aligned[name]:
                row["success"] = int(aligned[name]["success"][i])
            pair_rows.append(row)

    names = list(per_backend_angle.keys())
    for a_name, b_name in itertools.combinations(names, 2):
        a_cols = aligned[a_name]
        b_cols = aligned[b_name]
        a_succ = a_cols.get("success", np.ones(n, dtype=np.int64))
        b_succ = b_cols.get("success", np.ones(n, dtype=np.int64))
        both_succ = (a_succ == 1) & (b_succ == 1)

        for m in _METRICS_CONTINUOUS:
            if m not in a_cols or m not in b_cols:
                continue
            delta_succ = (b_cols[m] - a_cols[m])[both_succ]
            paired = paired_stats(delta_succ)
            ks = ks_test(a_cols[m][both_succ], b_cols[m][both_succ])
            stats_rows.append({
                "angle": angle,
                "backend_a": a_name, "backend_b": b_name,
                "metric": m,
                "n_both_success": int(both_succ.sum()),
                "delta_n": paired["n"],
                "delta_mean": paired["mean"],
                "delta_median": paired["median"],
                "delta_std": paired["std"],
                "n_b_gt_a": paired["n_pos"],
                "n_b_lt_a": paired["n_neg"],
                "sign_test_p": paired["sign_test_p"],
                "wilcoxon_W": paired["wilcoxon_W"],
                "wilcoxon_p": paired["wilcoxon_p"],
                "ks_D": ks["ks_D"],
                "ks_p": ks["ks_p"],
            })

        a_only = int(((a_succ == 1) & (b_succ == 0)).sum())
        b_only = int(((a_succ == 0) & (b_succ == 1)).sum())
        both = int(((a_succ == 1) & (b_succ == 1)).sum())
        stats_rows.append({
            "angle": angle, "backend_a": a_name, "backend_b": b_name,
            "metric": "success_agreement",
            "n_both_success": both,
            "delta_n": n,
            "delta_mean": np.nan, "delta_median": np.nan, "delta_std": np.nan,
            "n_b_gt_a": b_only, "n_b_lt_a": a_only,
            "sign_test_p": np.nan, "wilcoxon_W": np.nan, "wilcoxon_p": np.nan,
            "ks_D": np.nan, "ks_p": np.nan,
        })

    return pair_rows, stats_rows


def write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    extra: set = set()
    for r in rows:
        extra.update(r.keys())
    extra -= set(fields)
    fields.extend(sorted(extra))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def plot_audit(pair_rows: list[dict], stats_rows: list[dict], out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    backends_seen = sorted({r["backend"] for r in pair_rows})
    fig, ax = plt.subplots(figsize=(7, 5))
    for b in backends_seen:
        rs = [r for r in pair_rows if r["backend"] == b and r.get("success", 1) == 1]
        if not rs:
            continue
        t = np.nanmean([_to_float(r.get("time_ms")) for r in rs])
        d = np.nanmean([_to_float(r.get("detour_factor")) for r in rs])
        ax.scatter(t, d, s=120, label=b)
        ax.annotate(b, (t, d), fontsize=10, xytext=(6, 6), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("Mean compute time per path (ms)")
    ax.set_ylabel("Mean detour factor (path_len / vec_2d)")
    ax.set_title("Backend Pareto: time vs detour")
    ax.grid(True, alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_dir / "audit_pareto.png", dpi=120)
    plt.close(fig)

    angles = sorted({r["angle"] for r in stats_rows})
    pairs = sorted({(r["backend_a"], r["backend_b"]) for r in stats_rows})
    metrics_to_plot = ["path_len_m", "path_max_slope_deg", "detour_factor"]
    fig, axes = plt.subplots(len(metrics_to_plot), 1,
                              figsize=(8, 3 * len(metrics_to_plot)), sharex=True)
    if len(metrics_to_plot) == 1:
        axes = [axes]
    for ax, metric in zip(axes, metrics_to_plot):
        for (a, b) in pairs:
            xs, ys = [], []
            for ang in angles:
                rs = [r for r in stats_rows if r["angle"] == ang
                      and r["backend_a"] == a and r["backend_b"] == b
                      and r["metric"] == metric]
                if rs and np.isfinite(rs[0]["delta_mean"]):
                    xs.append(ang)
                    ys.append(rs[0]["delta_mean"])
            if xs:
                ax.plot(xs, ys, "o-", label=f"{b} − {a}")
        ax.axhline(0, color="black", linewidth=0.6)
        ax.set_ylabel(f"mean Δ {metric}")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    axes[-1].set_xlabel("Slope threshold θ (deg)")
    fig.tight_layout()
    fig.savefig(out_dir / "audit_deltas.png", dpi=120)
    plt.close(fig)


def run_audit(results_dir: Path, out_dir: Path) -> None:
    discovered = discover_results(results_dir)
    if len(discovered) < 2:
        print(f"Need >= 2 backends under {results_dir}; found "
              f"{len(discovered)}: {list(discovered)}")
        return
    print(f"Discovered backends: {sorted(discovered)}")
    common = sorted(set.intersection(*(set(v.keys()) for v in discovered.values())))
    if not common:
        print("No common angles across backends.")
        return
    print(f"Common angles: {common}")

    all_pairs: list[dict] = []
    all_stats: list[dict] = []
    for angle in common:
        per_backend_angle = {name: load_paths_csv(discovered[name][angle])
                             for name in discovered}
        pair_rows, stats_rows = audit_one_angle(per_backend_angle, angle)
        all_pairs.extend(pair_rows)
        all_stats.extend(stats_rows)

    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(all_pairs, out_dir / "audit_pairs.csv")
    write_csv(all_stats, out_dir / "audit_stats.csv")
    print(f"Wrote {len(all_pairs)} pair rows -> {out_dir / 'audit_pairs.csv'}")
    print(f"Wrote {len(all_stats)} stats rows -> {out_dir / 'audit_stats.csv'}")

    try:
        plot_audit(all_pairs, all_stats, out_dir)
        print(f"Wrote {out_dir / 'audit_pareto.png'} and {out_dir / 'audit_deltas.png'}")
    except Exception as e:
        print(f"Plot step failed: {e}")


def main():
    p = argparse.ArgumentParser(description="Backend-equivalence audit on compare.py output.")
    p.add_argument("--results-dir", type=str, default="results_compare",
                   help="Output directory of `python -m rover_sweep.compare`")
    p.add_argument("--out", type=str, default=None,
                   help="Output dir (default: <results-dir>/audit)")
    args = p.parse_args()

    rd = Path(args.results_dir)
    out = Path(args.out) if args.out else rd / "audit"
    run_audit(rd, out)


if __name__ == "__main__":
    main()
