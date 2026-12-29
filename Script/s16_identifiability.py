"""Step 16 - identifiability limit and minimax radius of synchronous sharing (Corollary 2, Supplementary S22).

Reads results/revision2.json and results/solver_log_<period>_<tier>.csv (Q components) written by
s11_revision2.py and computes, for the month (E15_E16) and for 1-17 September (E16_window) in every tier:
  * the outer interval [L, U] from the summed dual bounds (plus the sharing of fully observed minutes);
  * the witness interval [l, u] from the summed verified feasible incumbents of the same components;
  * the minimax radius bracket (u - l)/2 <= R* <= (U - L)/2 and the outer midpoint (L + U)/2;
  * the counterfactual radius if the largest (outage) component of the month were observed exactly.
Only the recorded solver flags and objective values are used (no new optimisation, no primal vectors).
Writes results/identifiability.json and results/identifiability_results.csv; exits non-zero on a failed check.
"""
import csv
import json
import math
import sys

from common import RES

PERIODS = (("month", "E15_E16"), ("window", "E16_window"))
TIERS = (("hard", "Device"), ("phys", "Empirical"), ("data", "Statistical"))
TOL = 1e-6


def analyse():
    d = json.loads((RES / "revision2.json").read_text(encoding="utf-8"))
    out, rows_csv, fails = {}, [], []
    for period, key in PERIODS:
        out[period] = {}
        for tier, name in TIERS:
            q = d[key][tier]
            with (RES / f"solver_log_{period}_{tier}.csv").open(encoding="utf-8") as f:
                rows = [r for r in csv.DictReader(f) if r["kind"] == "Q"]
            chk = {
                "n_components": len(rows) == q["n_components"],
                "unique_keys": len({(r["s"], r["e"]) for r in rows}) == len(rows),
                "no_relaxation": all(r["relax"] == "0" for r in rows),
            }
            status, ok = set(), True
            for r in rows:
                for side in ("lo", "hi"):
                    status.add(r[side + "_status"])
                    ok &= r[side + "_status"] in ("Optimal", "Time limit reached")
                    ok &= all(r[f"{side}_{fl}"] == "True" for fl in ("incumbent_ok", "dual_side_ok", "bound_valid"))
                    ok &= all(math.isfinite(float(r[f"{side}_{x}"])) for x in ("primal", "value", "residual"))
                    ok &= float(r[side + "_residual"]) <= TOL
                    if r.get(side + "_int_violation"):
                        ok &= float(r[side + "_int_violation"]) <= TOL
                ok &= float(r["lo_value"]) <= float(r["lo_primal"]) + 1e-7
                ok &= float(r["hi_value"]) >= float(r["hi_primal"]) - 1e-7
            chk["incumbents_and_bounds_valid"] = bool(ok)
            known = q["Q_known"]
            L = known + math.fsum(float(r["lo_value"]) for r in rows)
            U = known + math.fsum(float(r["hi_value"]) for r in rows)
            lw = known + math.fsum(float(r["lo_primal"]) for r in rows)
            uw = known + math.fsum(float(r["hi_primal"]) for r in rows)
            chk["outer_matches_revision2"] = abs(L - q["Q_minus"]) < 1e-7 and abs(U - q["Q_plus"]) < 1e-7
            chk["bracket_ordered"] = L <= lw + 1e-7 and lw <= uw + 1e-7 and uw <= U + 1e-7
            big = max(rows, key=lambda r: int(r["e"]) - int(r["s"]))
            big_w = float(big["hi_value"]) - float(big["lo_value"])
            rec = dict(components=len(rows), all_optimal=status == {"Optimal"}, Q_known=known,
                       outer_min=L, outer_max=U, witness_min=lw, witness_max=uw,
                       radius_lower=(uw - lw) / 2, radius_upper=(U - L) / 2, midpoint=(L + U) / 2,
                       max_witness_outer_gap=max(lw - L, U - uw),
                       largest_component=dict(start=int(big["s"]), end=int(big["e"]),
                                              minutes=int(big["e"]) - int(big["s"]) + 1, width=big_w),
                       radius_without_largest=(U - L - big_w) / 2, checks=chk)
            out[period][tier] = rec
            fails += [f"{period}/{tier}: {k}" for k, v in chk.items() if not v]
            rows_csv.append(dict(period=period, tier=name, components=len(rows), outer_min_kWh=L, outer_max_kWh=U,
                                 feasible_min_kWh=lw, feasible_max_kWh=uw, minimax_lower_kWh=(uw - lw) / 2,
                                 minimax_upper_kWh=(U - L) / 2, outer_midpoint_kWh=(L + U) / 2))
    m = out["month"]
    out["summary"] = {
        "device_to_statistical_reduction": m["hard"]["radius_upper"] - m["data"]["radius_upper"],
        "buffer_reduction_statistical": m["data"]["radius_upper"] - m["data"]["radius_without_largest"],
        "buffer_reduction_share_statistical": 1 - m["data"]["radius_without_largest"] / m["data"]["radius_upper"],
    }
    out["ok"] = not fails
    out["failures"] = fails
    return out, rows_csv


def main():
    out, rows = analyse()
    (RES / "identifiability.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    with (RES / "identifiability_results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for p in ("month", "window"):
        for t, _ in TIERS:
            r = out[p][t]
            print(f"{p:6s} {t}: R* in [{r['radius_lower']:.4f}, {r['radius_upper']:.4f}] kWh, "
                  f"midpoint {r['midpoint']:.3f}, all optimal {r['all_optimal']}")
    print("summary", {k: round(v, 4) for k, v in out["summary"].items()})
    print("ALL OK" if out["ok"] else "FAILED: " + "; ".join(out["failures"]))
    sys.exit(0 if out["ok"] else 1)


if __name__ == "__main__":
    main()
