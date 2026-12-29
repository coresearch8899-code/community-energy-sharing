"""Step 15 - component-level audit of the certification results (run after s11_revision2.py).

Reads results/revision2.json, results/solver_log_<period>_<tier>.csv (Q and B components) and
results/solver_log_phi_<period>_<tier>.csv (joint TSB test components) and checks:
  * common feasible set, gap by gap: the relaxation level of every gap (house, start, end) is the same
    in all three tiers (frozen manifest of the narrowest tier), and every logged Q, B and PHI component
    uses exactly the largest frozen level of the gaps it contains;
  * solver validity of every component: normal termination, finite and valid dual bound, dual bound on
    the correct side of the incumbent, verified incumbents (HiGHS value_valid, feasible primal status,
    residual and integrality within 1e-6) where an incumbent is used;
  * joint tests: certified only if phi_dual + delta <= 0, refuted only with a verified incumbent whose TSB
    exceeds the tolerance, never both; every test in revision2.json has its components in a PHI log;
  * nesting of both endpoints across tiers for Q and every B_Delta (device ⊇ empirical ⊇ statistical);
  * the E22 month logs of s17f (results/s17f_solver_log_month_*.csv): valid bounds for every component without a
    failure mark, and an explicit failure class (no_bound, infeasible_frozen) for every other component.
Writes results/verification_report.json and results/relaxation_manifest.csv; exits non-zero on failure.
"""
import json
import sys

import numpy as np
import pandas as pd

from common import RES

DELTA = 1e-4
OK_STATUS = {"Optimal", "Time limit reached", "no_unknown"}
TIERS = ("hard", "phys", "data")


def gap_levels(rel):
    """{(house, start, end): level} from the stored relax_used of one tier."""
    out = {}
    for k, v in rel.items():
        p = k.split(":")
        if p[0] == "g":
            out[tuple(int(x) for x in p[1:])] = int(v)
    return out


def comp_level(gaps, s, e):
    lv = [v for (h, a, b), v in gaps.items() if a >= s and b <= e]
    return max(lv) if lv else 0


def is_false(x):
    return str(x) == "False"


def audit_log(d, gaps):
    rep = {"components": int(len(d)), "kinds": sorted(d["kind"].str.extract(r"^([A-Z]+)")[0].unique().tolist())}
    st, nonfin, badbound, badside, level_mismatch = set(), 0, 0, 0, 0
    for p in ("lo", "hi", "qd", "phi"):
        if f"{p}_status" not in d:
            continue
        m = d[f"{p}_status"].notna()
        st |= set(d.loc[m, f"{p}_status"].astype(str))
        nonfin += int((~np.isfinite(d.loc[m, f"{p}_value"].astype(float))).sum())
        if f"{p}_bound_valid" in d:
            badbound += int(d.loc[m, f"{p}_bound_valid"].map(is_false).sum())
        badside += int(d.loc[m, f"{p}_dual_side_ok"].map(is_false).sum())
    for _, r in d.iterrows():
        if int(r["relax"]) != comp_level(gaps, int(r["s"]), int(r["e"])):
            level_mismatch += 1
    # residuals are judged only for accepted incumbents; a rejected incumbent (e.g. a time-limited
    # solve without a valid primal solution) is never used for refutation and is counted separately
    acc_res, rejected, bad_acc = [0.0], 0, 0
    for p in ("lo", "hi", "qd", "phi"):
        if f"{p}_residual" not in d or f"{p}_incumbent_ok" not in d:
            continue
        ok_ = d[f"{p}_incumbent_ok"].astype(str) == "True"
        res = d[f"{p}_residual"].astype(float)
        acc_res.append(float(np.nanmax(res[ok_])) if ok_.any() else 0.0)
        rejected += int((d[f"{p}_status"].notna() & ~ok_).sum())
        bad_acc += int((ok_ & ~(res <= 1e-6)).sum())
        if f"{p}_value_valid" in d:
            bad_acc += int((ok_ & d[f"{p}_value_valid"].map(is_false)).sum())
    rep.update(statuses=sorted(st), nonfinite_bounds=nonfin, invalid_bounds=badbound, dual_wrong_side=badside,
               components_with_level_not_equal_to_frozen_gaps=level_mismatch,
               max_residual=max(acc_res), rejected_incumbents=rejected, accepted_incumbents_failing_checks=bad_acc)
    rep["ok"] = bool(st <= OK_STATUS and nonfin == 0 and badbound == 0 and badside == 0 and level_mismatch == 0
                     and bad_acc == 0)
    return rep


def audit_s17f_log(d):
    """E22 month logs of s17f (bias_interval with on_fail='mark'): every component without a failure mark must
    have a valid finite dual bound on the correct side and verified incumbents; failed components must carry an
    explicit failure class, which the E22 results propagate to their period only."""
    fail = d["failure"].notna() if "failure" in d else pd.Series(False, index=d.index)
    ok_rows = d[~fail].copy()
    ok_rows["relax"] = 0                                   # relaxation level is checked by s17f itself
    rep = audit_log(ok_rows, {})
    rep.pop("components_with_level_not_equal_to_frozen_gaps", None)
    cnt = {}
    for p in ("lo", "hi", "qd"):
        if f"{p}_status" in d:
            for k, v in d[f"{p}_status"].dropna().astype(str).value_counts().items():
                cnt[k] = cnt.get(k, 0) + int(v)
    rep.update(components=int(len(d)), subproblem_statuses=cnt,
               failed_components={str(k): int(v) for k, v in d.loc[fail, "failure"].value_counts().items()},
               failed_marked=bool(d.loc[fail, "failure"].isin(["no_bound", "infeasible_frozen"]).all()))
    rep["ok"] = bool(rep["ok"] and rep["failed_marked"])
    return rep


def walk_tests(o, path=""):
    if isinstance(o, dict):
        if "phi_dual" in o:
            yield path, o
        else:
            for k, v in o.items():
                yield from walk_tests(v, f"{path}/{k}")


def main():
    r2 = json.load(open(RES / "revision2.json", encoding="utf-8"))
    rep = {"delta_num_kWh": DELTA, "manifest": {}, "logs": {}, "joint_tests": [], "nesting": {}}
    manifest = []
    for period, blk in (("month", r2["E15_E16"]), ("window", r2["E16_window"])):
        g = {t: gap_levels(blk[t]["relax_used"]) for t in TIERS}
        same = all(g[t] == g["data"] for t in TIERS)
        rep["manifest"][period] = {"gaps": len(g["data"]), "levels": {str(k): v for k, v in
                                   pd.Series(list(g["data"].values())).value_counts().items()},
                                   "identical_in_all_tiers": bool(same)}
        manifest += [{"period": period, "house": h, "start": a, "end": b, "level": v} for (h, a, b), v in g["data"].items()]
        for t in TIERS:
            for kind in ("", "phi_"):
                f = RES / f"solver_log_{kind}{period}_{t}.csv"
                if f.exists():
                    rep["logs"][f.name] = audit_log(pd.read_csv(f), g[t])
                elif kind:
                    rep["logs"][f.name] = {"ok": False, "error": "missing"}
        # nesting of both endpoints
        ok = True
        for key in ["Q"] + [f"B{b}" for b in (5, 15, 30, 60)]:
            lo = [blk[t]["Q_minus"] if key == "Q" else blk[t][key][0] for t in TIERS]
            hi = [blk[t]["Q_plus"] if key == "Q" else blk[t][key][1] for t in TIERS]
            ok &= lo[0] <= lo[1] + 1e-6 and lo[1] <= lo[2] + 1e-6 and hi[0] >= hi[1] - 1e-6 and hi[1] >= hi[2] - 1e-6
        rep["nesting"][period] = bool(ok)
    pd.DataFrame(manifest).to_csv(RES / "relaxation_manifest.csv", index=False)
    for f in sorted(RES.glob("s17f_solver_log_month_*.csv")):
        rep["logs"][f.name] = audit_s17f_log(pd.read_csv(f))
    # joint tests: decision rules and presence of their component logs
    for period, key in (("window", "E16b_window"), ("month", "E16b_month")):
        for p, t in walk_tests(r2.get(key, {})):
            tier = p.split("/")[2]
            b, eps = p.split("/")[-1].split("_")
            f = RES / f"solver_log_phi_{period}_{tier}.csv"
            logged = False
            if f.exists():
                d = pd.read_csv(f)
                logged = bool(d["kind"].astype(str).str.startswith(f"PHI{b}_").any())
            cert_ok = (not t["certified"]) or (t["phi_dual"] + DELTA <= 0)
            ref_ok = (not t["refuted"]) or (np.isfinite(t.get("tsb_incumbent", np.nan)) and t["tsb_incumbent"] > float(eps))
            rep["joint_tests"].append({"test": f"{period}{p}", "phi_dual": t["phi_dual"], "phi_primal": t["phi_primal"],
                                       "state": "certified" if t["certified"] else "refuted" if t["refuted"] else "undecided",
                                       "components_logged": logged,
                                       "ok": bool(cert_ok and ref_ok and logged and not (t["certified"] and t["refuted"]))})
    rep["all_ok"] = bool(all(v["identical_in_all_tiers"] for v in rep["manifest"].values())
                         and all(v["ok"] for v in rep["logs"].values())
                         and all(t["ok"] for t in rep["joint_tests"])
                         and all(rep["nesting"].values()))
    json.dump(rep, open(RES / "verification_report.json", "w", encoding="utf-8"), indent=1)
    print("manifest", rep["manifest"])
    for k, v in rep["logs"].items():
        print(k, "ok" if v["ok"] else "FAIL", {x: v.get(x) for x in ("components", "kinds", "statuses", "max_residual", "rejected_incumbents",
                                                                  "components_with_level_not_equal_to_frozen_gaps")})
    print("joint tests", sum(t["ok"] for t in rep["joint_tests"]), "/", len(rep["joint_tests"]), "ok")
    print("nesting", rep["nesting"], "ALL OK" if rep["all_ok"] else "FAILED")
    sys.exit(0 if rep["all_ok"] else 1)


if __name__ == "__main__":
    main()
