"""Recompute every number in Sections 6-8 of the technical note from the stored
per-route results in results_dual/ (no planning is re-run).

Run:    py -3.11 analysis/note_numbers.py
Output (results_supplementary/):
  metrics_by_angle.csv    per threshold: solved routes, eta A*/hybrid, d_eta, mean length,
                          mean time, reachable area (%), inaccessible area (km2)
  table2.csv              Table 2 of the note (selected thresholds + 30-threshold mean)
  fixed_set_pairs.csv     the 62 pairs solvable at every theta >= 3 deg
  fixed_set_eta.csv       eta on that fixed set per threshold (thin lines of Figure 4b)
  detour_failures.csv     routes rejected by the 5x straight-line cap
and prints the headline figures with the sentence of the note they support.
"""
from __future__ import annotations

import csv
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DUAL = ROOT / "results_dual"
OUT = ROOT / "results_supplementary"
TABLE2_ANGLES = [3, 5, 8, 10, 15, 20, 30, 90]


def read_csv(p: Path) -> list[dict]:
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def summaries():
    a = {int(r["angle"]): r for r in read_csv(DUAL / "astar" / "summary.csv")}
    h = {int(r["angle"]): r for r in read_csv(DUAL / "hybrid" / "summary.csv")}
    h.update({int(r["angle"]): r for r in read_csv(DUAL / "hybrid_60_90" / "summary.csv")})
    return a, h


def per_route(backend: str, angles) -> dict[int, dict[int, dict]]:
    out = {}
    for ang in angles:
        folder = "hybrid_60_90" if backend == "hybrid" and ang >= 60 else backend
        out[ang] = {int(r["iteration"]): r for r in read_csv(DUAL / folder / f"angle_{ang:02d}" / "paths.csv")}
    return out


def write(name: str, rows: list[dict]):
    OUT.mkdir(exist_ok=True)
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    SA, SH = summaries()
    angles = sorted(SA)
    assert angles == sorted(SH) and len(angles) == 30, "expected the 30 thresholds for both planners"
    PA, PH = per_route("astar", angles), per_route("hybrid", angles)
    n_pairs = len(PA[angles[0]])

    def eta(S, a):
        return float(S[a]["mean_path_len_m"]) / float(S[a]["mean_vec_2d_m"])

    # --- per-threshold metrics -------------------------------------------------
    rows = []
    for a in angles:
        assert SA[a]["n_success"] == SH[a]["n_success"]
        rows.append({
            "angle": a, "solved_routes": int(SA[a]["n_success"]),
            "eta_astar": round(eta(SA, a), 4), "eta_hybrid": round(eta(SH, a), 4),
            "d_eta": round(eta(SA, a) - eta(SH, a), 4),
            "mean_len_astar_km": round(float(SA[a]["mean_path_len_m"]) / 1000, 2),
            "mean_len_hybrid_km": round(float(SH[a]["mean_path_len_m"]) / 1000, 2),
            "d_len_km": round((float(SA[a]["mean_path_len_m"]) - float(SH[a]["mean_path_len_m"])) / 1000, 2),
            "time_astar_s": round(float(SA[a]["mean_time_ms"]) / 1000, 3),
            "time_hybrid_s": round(float(SH[a]["mean_time_ms"]) / 1000, 2),
            "reachable_area_pct": round(100 * float(SA[a]["reachable_pct"]), 1),
            "inaccessible_area_km2": round(float(SA[a]["area_unreachable_km2"]), 1),
        })
    write("metrics_by_angle.csv", rows)

    mean_eta_h = st.mean(eta(SH, a) for a in angles)
    mean_eta_a = st.mean(eta(SA, a) for a in angles)
    la = st.mean(float(SA[a]["mean_path_len_m"]) for a in angles)
    lh = st.mean(float(SH[a]["mean_path_len_m"]) for a in angles)
    ta = st.mean(float(SA[a]["mean_time_ms"]) for a in angles) / 1000
    th = st.mean(float(SH[a]["mean_time_ms"]) for a in angles) / 1000

    # --- Table 2 ----------------------------------------------------------------
    t2 = []
    for r in rows:
        if r["angle"] in TABLE2_ANGLES:
            t2.append({"theta_deg": r["angle"], "solved_routes": r["solved_routes"],
                       "reachable_area_pct": "—" if r["angle"] <= 4 else f"{r['reachable_area_pct']:.1f}",
                       "eta_astar": f"{eta(SA, r['angle']):.3f}", "eta_hybrid": f"{eta(SH, r['angle']):.3f}",
                       "time_astar_s": f"{r['time_astar_s']:.2f}", "time_hybrid_s": f"{r['time_hybrid_s']:.1f}"})
    t2.append({"theta_deg": "mean (30 thresholds)", "solved_routes": "—", "reachable_area_pct": "—",
               "eta_astar": f"{mean_eta_a:.3f}", "eta_hybrid": f"{mean_eta_h:.3f}",
               "time_astar_s": f"{ta:.2f}", "time_hybrid_s": f"{th:.1f}"})
    write("table2.csv", t2)

    # --- fixed set of pairs and selection effect --------------------------------
    ok = lambda P, a, i: P[a][i]["success"] == "1"  # noqa: E731
    ids = range(1, n_pairs + 1)
    fixed = [i for i in ids if all(ok(PA, a, i) and ok(PH, a, i) for a in angles if a >= 3)]
    write("fixed_set_pairs.csv", [{"pair_id": i} for i in fixed])

    def eta_set(P, a, S):
        return sum(float(P[a][i]["path_len_m"]) for i in S) / sum(float(P[a][i]["vec_2d_m"]) for i in S)

    fx = [{"angle": a, "n_pairs": len(fixed),
           "eta_astar_fixed": round(eta_set(PA, a, fixed), 4),
           "eta_hybrid_fixed": round(eta_set(PH, a, fixed), 4)} for a in angles if a >= 3]
    write("fixed_set_eta.csv", fx)
    inc_a = max(b["eta_astar_fixed"] - a["eta_astar_fixed"] for a, b in zip(fx, fx[1:]))
    inc_h = max(b["eta_hybrid_fixed"] - a["eta_hybrid_fixed"] for a, b in zip(fx, fx[1:]))

    s3 = [i for i in ids if ok(PA, 3, i)]
    s4 = [i for i in ids if ok(PA, 4, i)]
    new5 = [i for i in ids if ok(PA, 5, i) and not ok(PA, 4, i)]
    det5 = sorted(float(PA[5][i]["detour_factor"]) for i in new5)

    # --- detour-cap failures ----------------------------------------------------
    df = []
    for name, P in (("astar", PA), ("hybrid", PH)):
        for a in angles:
            for i, r in P[a].items():
                if r["fail_reason"] == "DETOUR_RUNAWAY":
                    df.append({"backend": name, "angle": a, "pair_id": i,
                               "detour_factor": r["detour_factor"], "path_len_m": r["path_len_m"]})
    write("detour_failures.csv", df)

    def by(a):
        return next(r for r in rows if r["angle"] == a)

    print("Section 7 / Table 2 of the technical note, recomputed from results_dual/\n")
    print(f"thresholds: {len(angles)}, pairs: {n_pairs}, solved routes identical for both planners at every threshold")
    print(f"solved routes: {by(1)['solved_routes']} at 1 deg; all {n_pairs} from "
          f"{min(a for a in angles if by(a)['solved_routes'] == n_pairs)} deg")
    print(f"eta (mean of 30 thresholds):  A* {mean_eta_a:.3f}   hybrid {mean_eta_h:.3f}")
    print(f"mean path length reduction:   {100 * (1 - lh / la):.1f} %  (exact {100 * (1 - lh / la):.3f})")
    print(f"mean time per route:          A* {ta:.2f} s   hybrid {th:.1f} s")
    print(f"d_eta at 2-3 deg: {by(2)['d_eta']:.3f}, {by(3)['d_eta']:.3f}  "
          f"(d_len {by(2)['d_len_km']:.1f}, {by(3)['d_len_km']:.1f} km);  "
          f"10-13 deg: {', '.join('%.3f' % by(a)['d_eta'] for a in (10, 11, 12, 13))}")
    print(f"eta at 60-90 deg: A* {by(90)['eta_astar']:.3f}  hybrid {by(90)['eta_hybrid']:.3f}")
    print(f"hybrid time: {min(by(a)['time_hybrid_s'] for a in angles if 2 <= a <= 20):.1f}-"
          f"{max(by(a)['time_hybrid_s'] for a in angles if 2 <= a <= 20):.1f} s at 2-20 deg, "
          f"max {max(r['time_hybrid_s'] for r in rows):.1f} s")
    print(f"fixed set (solvable at every theta >= 3): {len(fixed)} pairs; solved at 3/4 deg: {len(s3)}/{len(s4)}")
    print(f"eta of the 3-deg set: {eta_set(PA, 3, s3):.3f} at 3 deg -> {eta_set(PA, 4, s3):.3f} at 4 deg")
    print(f"new pairs at 5 deg: {len(new5)}, detour median {st.median(det5):.2f}, max {max(det5):.2f}")
    print(f"fixed-set eta largest increase: A* {inc_a:+.4f}, hybrid {inc_h:+.4f}")
    print(f"detour-cap failures: " + ", ".join(f"{d['backend']} {d['angle']}deg pair {d['pair_id']}" for d in df))
    print(f"\nwritten to {OUT}")


if __name__ == "__main__":
    main()
