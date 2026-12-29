"""Step 17f - controlled tests of evidence-dependent settlement and re-certification under U_err.

Parts
  month    E22 on the real adiHOME month (all four houses, real gaps only) under U and U_err, statistical
           and empirical tiers, with the same per-period rule as the external test (s17e).  The month has
           no ground truth inside its gaps, so membership cannot be tested there.
  pattern  Controlled missingness: in every 7-day slice of adiHOME (1-17 September), OPSD and the Pecan
           Street sample, 10 % of the minutes are removed either as independent 30-min blocks of every
           meter (M6a, distributed) or as one continuous joint outage of every meter (M6c, concentrated);
           seeds 1-3; U and U_err.  Same dataset, same amount, different position.
  recert   Every E20 run whose decision at Delta = 60 min was certified at eps = 20 % under U is solved again
           under U_err (whole slice, both tiers, shared relaxation floor): does the decision stay certified?
  month_err  rerun of the U_err month after per-component failure marking (s17e certify_periods): a bias
           component without a valid bound now marks only the periods that contain it.
  rerun_inf  the same for pattern runs that contained such a component.
  summary  Keys "E22_month_err", "E22_pattern", "E20_recert_err" of results/identifiability_experiments.json,
           results/e22_month.csv, results/e22_pattern.csv, results/e20_recert_err.csv.
"""
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

import s17_identifiability_experiments as m
import s17e_error_aware as e

SEEDS = (1, 2, 3)
PATTERNS = ("M6a", "M6c")


# ----------------------------------------------------------------------------- month
def run_month(uset):
    from s02_reconstruct_adihome import build
    from s11_revision2 import cert_setup
    t0 = time.time()
    com, _ = build()
    com.set_tier("data")
    com.reconstruct("trace")
    cert_setup(com)
    P = np.asarray(com.P, float)
    G = np.clip(np.asarray(com.G, float), 0, None)
    real = com.unk.copy()
    injm = np.zeros_like(real)
    tiers = e.certify_periods(com, uset, P, G, real, injm, membership=False)
    print("month", uset, round(time.time() - t0), "s", flush=True)
    return {"dataset": "adiHOME-month", "d0": 0, "set": uset, "pattern": "real", "seed": 0, "tiers": tiers,
            "runtime": time.time() - t0, "solver_log": list(com.solver_log)}


def _has_inf(run):
    """True if a run was produced before bias components were marked individually (any period B+ = inf
    without a recorded status)."""
    return any(not np.isfinite(r[f"B{b}"][1]) and f"B{b}_status" not in r
               for t in run.get("tiers", {}).values() for r in t["periods"] for b in e.BLOCKS)


def save_month_log(runs):
    for x in runs:
        if x.get("solver_log"):
            pd.DataFrame(x["solver_log"]).to_csv(m.RES / f"s17f_solver_log_month_{x['set']}.csv", index=False)


# ----------------------------------------------------------------------------- recert
def recert_tasks():
    pos = pd.read_csv(m.RES / "e20_position.csv")
    pos = pos[(pos.pattern != "base") & (pos.relax_Q == 0) & pos.bounds_valid & (pos.relax_B == 0)]
    cert = pos[pos.TSB60_hi <= 0.2]
    keys = set(map(tuple, cert[["dataset", "d0", "target", "r", "pattern"]].values.tolist()))
    raw = [x for x in pd.read_pickle(m.RES / "e20_position_raw.pkl")
           if (x["dataset"], x["d0"], x["target"], x["r"], x["pattern"]) in keys]
    return raw


def run_recert(x):
    from pipeline import SolverFailure
    name, d0, target, r, pat, seed = x["dataset"], x["d0"], x["target"], x["r"], x["pattern"], x["seed"]
    d1 = d0 + (3 if name == "Pecan" else 7)
    t0 = time.time()
    ds, fr, un = m.slice_data(name, d0, d1)
    inj = m.patterns(fr, un, target, r, pat, np.random.default_rng(seed))
    un2 = {h: un[h] | inj[h] for h in fr}
    com = m.build_com(ds, fr, un2)
    rows, floor = [], {}
    for tier in m.TIERS:
        e.set_tier_and_set(com, tier, "err")
        com.relax_floor = dict(floor); com.relax_used = {}
        row = dict(dataset=name, d0=d0, target=target, r=r, pattern=pat, seed=seed, tier=tier)
        try:
            iv = com.interval(time_limit=e.TL)
            if tier == m.TIERS[0]:
                floor = dict(com.relax_used)
            bi = com.bias_interval(60, time_limit=e.TL)
            Qm, Qp = iv["Q_minus"], iv["Q_plus"]
            Bm, Bp = max(bi["B_minus"], 0.0), min(bi["B_plus_milp"], bi["QD_plus"] - Qm)
            row.update(Q_minus_err=Qm, Q_plus_err=Qp, B60_minus_err=Bm, B60_plus_err=Bp,
                       TSB60_hi_err=Bp / (Qm + Bp) if Qm + Bp > 0 else 0.0,
                       TSB60_lo_err=Bm / (Qp + Bm) if Qp + Bm > 0 else 0.0,
                       relaxed_err=int(max(list(com.relax_used.values()) + [0]) > 0), failed=False)
        except SolverFailure:
            row.update(failed=True)
        rows.append(row)
    print("recert", name, d0, target, r, pat, round(time.time() - t0), "s", flush=True)
    return rows


def recert_summary():
    rc = pd.read_csv(m.RES / "e20_recert_err.csv")
    pos = pd.read_csv(m.RES / "e20_position.csv")
    # same population as the E20 decision map and cert_membership: per tier, no relaxation, valid bounds
    pos = pos[(pos.pattern != "base") & (pos.relax_Q == 0) & pos.bounds_valid & (pos.relax_B == 0)]
    mem = pd.read_csv(m.RES / "e20_membership.csv")[["dataset", "d0", "target", "r", "pattern", "tier", "state"]]
    err = pd.read_csv(m.RES / "membership_e20_err.csv")
    err = err[err.set == "err"][["dataset", "d0", "target", "r", "pattern", "tier", "truth_feasible"]]
    keys = ["dataset", "d0", "target", "r", "pattern", "tier"]
    d = rc.merge(pos[keys + ["TSB60_hi", "TSB60_lo", "Q_minus", "Q_plus", "TSB60_ref"]], on=keys, how="inner")
    d = d.merge(mem, on=keys, how="left").merge(err, on=keys, how="left")
    d = d[d.TSB60_hi <= 0.2]                      # certified under U at eps = 20 % (this tier)
    out = {}
    for t, g in d.groupby("tier"):
        ok = g[~g.failed.astype(bool)]
        dec = np.where(ok.TSB60_hi_err <= 0.2, "certified",
                       np.where(ok.TSB60_lo_err > 0.2, "proven_violation", "undecided"))
        ok = ok.assign(dec_err=dec)
        w_u = (ok.Q_plus - ok.Q_minus); w_e = (ok.Q_plus_err - ok.Q_minus_err)
        out[t] = {"n_certified_U": int(len(g)), "failed": int(g.failed.astype(bool).sum()),
                  "relaxed_err": int(ok.relaxed_err.sum()),
                  "decision_err": {k: int(v) for k, v in pd.Series(dec).value_counts().items()},
                  "truth_in_err": {k: int(v) for k, v in ok.groupby("dec_err").truth_feasible.sum().items()},
                  "certified_err_and_truth_in_err": int(((ok.dec_err == "certified") & ok.truth_feasible.fillna(False)).sum()),
                  "median_width_ratio_err_over_U": float(np.median(w_e / w_u.where(w_u > 0))),
                  "median_TSB60_hi": [float(ok.TSB60_hi.median()), float(ok.TSB60_hi_err.median())],
                  "ref_above_eps_among_certified_err": int(((ok.dec_err == "certified") & (ok.TSB60_ref > 0.2)).sum())}
    return out


# ----------------------------------------------------------------------------- main
def pattern_matched():
    """M6a versus M6c on the same slice, set, tier and seed only (M6c is skipped where no joint outage fits)."""
    d = pd.read_csv(m.RES / "e22_pattern.csv")
    out, rows = {}, []
    for (ds, d0, us, tier, seed), g in d.groupby(["dataset", "d0", "set", "tier", "seed"]):
        if set(g.pattern) != {"M6a", "M6c"}:
            continue
        for pat, gp in g.groupby("pattern"):
            T1 = int(gp.days.sum()) * 1440
            r = {"dataset": ds, "d0": int(d0), "set": us, "tier": tier, "seed": int(seed), "pattern": pat,
                 "periods": int(len(gp))}
            for eps in ("0.05", "0.1", "0.2"):
                recs, wex, bad, ncert, nin = 0, 0.0, 0, 0, 0
                for _, x in gp.iterrows():
                    best = 1
                    for b in (5, 15, 30, 60):
                        if x[f"TSBbar{b}"] <= float(eps):
                            best = b
                        else:
                            break
                    recs += int(x.days) * 1440 // best
                    if best > 1:
                        wex += x[f"B{best}_hi"]; bad += int(x[f"TSBref{best}"] > float(eps))
                        ncert += 1; nin += int(bool(x.mem_truth_feasible) if pd.notna(x.mem_truth_feasible) else 0)
                r[f"saved_{eps}"] = 1 - recs / T1
                r[f"worst_{eps}"] = float(wex)
                r[f"contradicted_{eps}"] = bad
                r[f"certified_periods_{eps}"] = ncert       # period-seed instances settled above 1 min
                r[f"certified_truth_in_set_{eps}"] = nin    # ... whose recorded trajectory lies in the set
            r["fixed5_worst"] = float(gp.B5_hi.sum())
            rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(m.RES / "e22_pattern_matched.csv", index=False)
    for (ds, us, tier, pat), g in t.groupby(["dataset", "set", "tier", "pattern"]):
        out[f"{ds}|{us}|{tier}|{pat}"] = {
            "slices": sorted(set(g.d0.astype(int).tolist())), "n": int(len(g)),
            **{f"median_saved_{e}": float(g[f"saved_{e}"].median()) for e in ("0.05", "0.1", "0.2")},
            **{f"median_worst_{e}": float(g[f"worst_{e}"].median()) for e in ("0.05", "0.1", "0.2")},
            **{f"range_saved_{e}": [float(g[f"saved_{e}"].min()), float(g[f"saved_{e}"].max())] for e in ("0.1", "0.2")},
            "contradicted": int(sum(g[f"contradicted_{e}"].sum() for e in ("0.05", "0.1", "0.2"))),
            **{f"certified_periods_{e}": int(g[f"certified_periods_{e}"].sum()) for e in ("0.05", "0.1", "0.2")},
            **{f"certified_truth_in_set_{e}": int(g[f"certified_truth_in_set_{e}"].sum()) for e in ("0.05", "0.1", "0.2")},
            "median_fixed5_worst": float(g.fixed5_worst.median())}
    return out


def solver_check():
    """Audit of the month solver logs (s17f): components by kind, solver statuses, failures and gaps."""
    out = {}
    for f in sorted(m.RES.glob("s17f_solver_log_month_*.csv")):
        d = pd.read_csv(f)
        st = pd.concat([d[c] for c in d.columns if c.endswith("_status")]).value_counts()
        fail = d["failure"].value_counts().to_dict() if "failure" in d else {}
        gaps = [c for c in d.columns if c.endswith("_abs_gap")]
        out[f.stem.replace("s17f_solver_log_month_", "")] = {
            "components": int(len(d)), "by_kind": {k: int(v) for k, v in d.kind.value_counts().items()},
            "statuses": {k: int(v) for k, v in st.items()},
            "failures": {k: int(v) for k, v in fail.items()},
            "max_finite_abs_gap_kWh": (float(np.nanmax(np.where(np.isfinite(d[gaps].values), d[gaps].values, np.nan)))
                                       if gaps else None)}
    return out


def main(parts, workers=12):
    if "month" in parts:
        with Pool(2) as pool:
            runs = pool.map(run_month, ["spec", "err"])
        pd.to_pickle(runs, m.RES / "e22_month.pkl")
        save_month_log(runs)
    if "month_err" in parts:                   # rerun U_err only, with per-component failure marking
        runs = [x for x in pd.read_pickle(m.RES / "e22_month.pkl") if x["set"] != "err"] + [run_month("err")]
        pd.to_pickle(runs, m.RES / "e22_month.pkl")
        save_month_log(runs)
    if "rerun_inf" in parts:                   # pattern runs made before per-component failure marking
        runs = pd.read_pickle(m.RES / "e22_pattern.pkl")
        spec = {(n, a_): b_ for n, a_, b_ in [x[:3] for x in m.slice_specs()]}
        idx = [i for i, x in enumerate(runs) if not x.get("skipped") and _has_inf(x)]
        tasks = [(runs[i]["dataset"], runs[i]["d0"], spec[(runs[i]["dataset"], runs[i]["d0"])], runs[i]["set"],
                  runs[i]["pattern"], runs[i]["seed"]) for i in idx]
        print("rerun", tasks, flush=True)
        with Pool(max(1, min(workers, len(tasks)))) as pool:
            new = list(pool.map(e.run_ext, tasks))
        for i, x in zip(idx, new):
            runs[i] = x
        pd.to_pickle(runs, m.RES / "e22_pattern.pkl")
    if "pattern" in parts:
        tasks = [(n, a, b, u, p, s) for n, a, b in [x[:3] for x in m.slice_specs()]
                 for p in PATTERNS for s in SEEDS for u in ("spec", "err")]
        with Pool(workers) as pool:
            runs = list(pool.imap_unordered(e.run_ext, tasks))
        pd.to_pickle(runs, m.RES / "e22_pattern.pkl")
    if "recert" in parts:
        tasks = recert_tasks()
        print("recert runs", len(tasks), flush=True)
        with Pool(workers) as pool:
            rows = [r for rr in pool.imap_unordered(run_recert, tasks) for r in rr]
        pd.DataFrame(rows).to_csv(m.RES / "e20_recert_err.csv", index=False)
    if "summary" in parts:
        chk = solver_check()
        if chk:
            m.merge_save("E22_month_solver_check", chk)
            print("solver check", chk, flush=True)
        if (m.RES / "e22_month.pkl").exists():
            s = e.ext_summary(pd.read_pickle(m.RES / "e22_month.pkl"), csv="e22_month.csv")
            m.merge_save("E22_month_err", s)
            for k, v in s.items():
                print(k, {x: (round(v["evidence"][x]["worst_excess_kWh"], 2), v["evidence"][x]["records_per_meter"])
                          for x in v["evidence"]}, v["fixed_certified_all"], flush=True)
        if (m.RES / "e22_pattern.pkl").exists():
            runs = pd.read_pickle(m.RES / "e22_pattern.pkl")
            s = e.ext_summary(runs, keys=("dataset", "pattern", "set", "tier", "seed"), csv="e22_pattern.csv")
            s["skipped"] = [f"{x['dataset']}|{x['d0']}|{x['pattern']}|{x['seed']}|{x['set']}"
                            for x in runs if x.get("skipped")]
            m.merge_save("E22_pattern", s)
            print("pattern groups", len(s) - 1, "skipped", len(s["skipped"]), flush=True)
            pm = pattern_matched()
            m.merge_save("E22_pattern_matched", pm)
            for k, v in pm.items():
                print(k, v, flush=True)
        if (m.RES / "e20_recert_err.csv").exists():
            s = recert_summary()
            m.merge_save("E20_recert_err", s)
            print("recert", s, flush=True)


if __name__ == "__main__":
    w = [int(a.split("=")[1]) for a in sys.argv[1:] if a.startswith("--workers=")]
    main([a for a in sys.argv[1:] if not a.startswith("--")] or ["month", "pattern", "recert", "summary"], *(w or []))
