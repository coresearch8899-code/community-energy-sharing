"""Step 18 - direct check of the recoverability identity and error bound (Corollary 3) on data with
known truth (Supplementary S24).  A clock offset of one member's meter relative to the others is tested separately.

On every day on which all meters of a dataset were observed in every minute, synchronous sharing Q1 is
computed from the household data and compared with the estimate of Corollary 3,
    Q_hat = 1/2 [E_S + E_D - sum_t |p_t| dt],
where E_S and E_D are the members' export and import energies and p_t a community net monitor. The
members' energies carry a counter error (two readings per meter and channel, each quantised to q Wh) and
the monitor a relative error x of |net| plus 1 Wh per minute. Errors are drawn at random within their
bounds (200 draws) and, separately, set adversarially (all at the bound with the sign that maximises
the error). The bound of Corollary 3 is 1/2(tau_S + tau_D) + 1/2 sum_t e_t. A clock offset of k minutes
of one member's meter relative to the others is not covered by the bound and is reported separately.

Output: results/recoverability_check.json and the key "E21b_bound_check" of identifiability_experiments.json.
"""
import json

import numpy as np

import s17_identifiability_experiments as m
from common import RES, save_json

LEVELS = (0.0, 0.005, 0.01, 0.02, 0.05)
OFFSETS = (0, 1, 2, 5)
DRAWS = 200


def complete_days(name):
    ds = m.get_ds(name)
    hs = list(ds["frames"])
    P = np.column_stack([ds["frames"][h]["P"].values for h in hs]).astype(float)
    U = np.column_stack([ds["unk"][h] for h in hs])
    nd = len(P) // 1440
    ok = ~U.any(1) & np.isfinite(P).all(1)          # minutes observed by every meter
    # the identity holds over any set of minutes: days with at least 90% of minutes observed by every
    # meter are used, restricted to those minutes
    days = [d for d in range(nd) if ok[d * 1440:(d + 1) * 1440].mean() >= 0.9]
    return ds, hs, P, days, ok


def main():
    rng = np.random.default_rng(20261229)
    out = {}
    for name in ("adiHOME", "OPSD", "Pecan"):
        ds, hs, P, days, okm = complete_days(name)
        q = np.broadcast_to(np.asarray(ds["q"], float), (len(hs),))      # counter quantum per meter (Wh)
        res = {"days": len(days), "houses": len(hs), "q_Wh": [float(v) for v in q]}
        rows = {str(x): {"max_abs_error_random_Wh": 0.0, "max_ratio_random": 0.0, "max_abs_error_adversarial_Wh": 0.0,
                         "max_ratio_adversarial": 0.0, "median_bound_Wh": [], "median_bound_rel_Q1": [],
                         "violations": 0, "cases": 0} for x in LEVELS}
        offs = {str(k): {"median_abs_error_Wh": [], "median_abs_error_rel_Q1": [], "share_beyond_bound_1pct": []}
                for k in OFFSETS}
        exact = []
        for d in days:
            pf = P[d * 1440:(d + 1) * 1440]; mk = okm[d * 1440:(d + 1) * 1440]
            p = pf[mk]
            X = np.clip(-p, 0, None) / 60; I = np.clip(p, 0, None) / 60            # Wh per minute
            S, D = X.sum(1), I.sum(1)
            Q1 = np.minimum(S, D).sum()
            ES, ED = S.sum(), D.sum()
            net = S - D
            exact.append(abs(Q1 - 0.5 * (ES + ED - np.abs(net).sum())))
            tauS = tauD = float(2 * q.sum())          # two readings per meter, each within q
            for x in LEVELS:
                e = x * np.abs(net) + (1.0 if x > 0 else 0.0)
                bound = 0.5 * (tauS + tauD) + 0.5 * e.sum()
                r = rows[str(x)]
                r["median_bound_Wh"].append(bound)
                r["median_bound_rel_Q1"].append(bound / Q1 if Q1 > 0 else np.nan)
                for _ in range(DRAWS):
                    eS = rng.uniform(-tauS, tauS); eD = rng.uniform(-tauD, tauD)
                    pm = net + rng.uniform(-1, 1, len(net)) * e
                    err = abs(Q1 - 0.5 * (ES + eS + ED + eD - np.abs(pm).sum()))
                    r["max_abs_error_random_Wh"] = max(r["max_abs_error_random_Wh"], err)
                    r["max_ratio_random"] = max(r["max_ratio_random"], err / bound if bound > 0 else 0.0)
                    r["violations"] += int(err > bound + 1e-9); r["cases"] += 1
                # adversarial: counters at their bound, monitor magnitude reduced or increased by e
                for sgn in (-1, 1):
                    pm = net + sgn * np.sign(net) * e
                    err = abs(Q1 - 0.5 * (ES + sgn * tauS + ED + sgn * tauD - np.abs(pm).sum()))
                    r["max_abs_error_adversarial_Wh"] = max(r["max_abs_error_adversarial_Wh"], err)
                    r["max_ratio_adversarial"] = max(r["max_ratio_adversarial"], err / bound if bound > 0 else 0.0)
                    r["violations"] += int(err > bound + 1e-9); r["cases"] += 1
            for k in OFFSETS:
                # one member's meter k minutes late relative to the others when the monitor sums the members'
                # meters (a shift of the whole monitor leaves sum |p_t| over the day unchanged)
                ps = pf.copy(); ps[:, 0] = np.roll(pf[:, 0], k)
                mk2 = mk & np.roll(mk, k)
                pm = (np.clip(-ps[mk2], 0, None) - np.clip(ps[mk2], 0, None)).sum(1) / 60
                pt = pf[mk2]; Xt = np.clip(-pt, 0, None).sum(1) / 60; It = np.clip(pt, 0, None).sum(1) / 60
                Q1, ES, ED = np.minimum(Xt, It).sum(), Xt.sum(), It.sum()
                err = abs(Q1 - 0.5 * (ES + ED - np.abs(pm).sum()))
                o = offs[str(k)]
                o["median_abs_error_Wh"].append(err)
                o["median_abs_error_rel_Q1"].append(err / Q1 if Q1 > 0 else np.nan)
                b1 = 0.5 * (2 * q.sum() * 2) + 0.5 * (0.01 * np.abs(net) + 1.0).sum()
                o["share_beyond_bound_1pct"].append(float(err > b1))
            Q1, ES, ED = np.minimum(S, D).sum(), S.sum(), D.sum()
        for x, r in rows.items():
            r["median_bound_Wh"] = float(np.median(r["median_bound_Wh"])) if days else None
            r["median_bound_rel_Q1"] = float(np.nanmedian(r["median_bound_rel_Q1"])) if days else None
        for k, o in offs.items():
            o["median_abs_error_Wh"] = float(np.median(o["median_abs_error_Wh"])) if days else None
            o["median_abs_error_rel_Q1"] = float(np.nanmedian(o["median_abs_error_rel_Q1"])) if days else None
            o["share_beyond_bound_1pct"] = float(np.mean(o["share_beyond_bound_1pct"])) if days else None
        res["identity_max_abs_error_exact_Wh"] = float(max(exact)) if exact else None
        res["levels"] = rows
        res["clock_offset"] = offs
        out[name] = res
        print(name, len(days), "days; exact identity error", res["identity_max_abs_error_exact_Wh"])
    save_json(out, "recoverability_check.json")
    m.merge_save("E21b_bound_check", out)
    print(json.dumps({k: {x: (v["levels"][x]["violations"], round(v["levels"][x]["max_ratio_adversarial"], 3),
                              round(v["levels"][x]["median_bound_rel_Q1"] or 0, 3)) for x in v["levels"]}
                      for k, v in out.items()}, indent=1))
    print(json.dumps({k: {o: round(v["clock_offset"][o]["median_abs_error_rel_Q1"] or 0, 4) for o in v["clock_offset"]}
                      for k, v in out.items()}))


ETAS = (0.05, 0.10, 0.20)
E0S = (0.1, 1.0)  # Wh per minute, absolute floor of the monitor error (1.0 as in the check above)


def requirement():
    """Metering requirement from Corollary 3.  If |Q1 - Q_hat| <= D and Q_hat - D > 0, the relative error
    |Q1 - Q_hat| / Q1 <= D / (Q_hat - D), which is <= eta when D <= eta / (1 + eta) Q_hat.  With
    D = 2 N q + 1/2 sum_t (x |p_t| + e0), the largest admissible relative monitor error on a day is
        x* = [eta / (1 + eta) Q1 - 2 N q - 1/2 n e0] / (1/2 sum_t |p_t|),
    negative when the counters and the monitor floor alone exceed the tolerance; with an exact monitor
    the largest admissible counter resolution is q* = eta / (1 + eta) Q1 / (2 N)."""
    out = {}
    for name in ("adiHOME", "OPSD", "Pecan"):
        ds, hs, P, days, okm = complete_days(name)
        N = len(hs)
        q = float(np.mean(ds["q"]))
        xs, qs, q1s = {(e, f): [] for e in ETAS for f in E0S}, {e: [] for e in ETAS}, []
        for d in days:
            p = P[d * 1440:(d + 1) * 1440][okm[d * 1440:(d + 1) * 1440]]
            X = np.clip(-p, 0, None) / 60; I = np.clip(p, 0, None) / 60
            S, D = X.sum(1), I.sum(1)
            Q1 = float(np.minimum(S, D).sum()); q1s.append(Q1)
            an = float(np.abs(S - D).sum()); n = len(S)
            for e in ETAS:
                lim = e / (1 + e) * Q1
                for f in E0S:
                    xs[(e, f)].append((lim - 2 * N * q - 0.5 * n * f) / (0.5 * an) if an > 0 else np.nan)
                qs[e].append(lim / (2 * N))
        out[name] = {"days": len(days), "N": N, "q_Wh": q, "median_Q1_Wh": float(np.median(q1s)),
                     **{str(e): {"median_q_star_Wh": float(np.median(qs[e])),
                                 **{f"e0={f}": {"median_x_star": float(np.nanmedian(xs[(e, f)])),
                                                "share_days_feasible": float(np.mean(np.array(xs[(e, f)]) >= 0)),
                                                "share_days_ok_at_1pct": float(np.mean(np.array(xs[(e, f)]) >= 0.01)),
                                                "share_days_ok_at_0.5pct": float(np.mean(np.array(xs[(e, f)]) >= 0.005))}
                                    for f in E0S}} for e in ETAS}}
        print(name, json.dumps(out[name]))
    m.merge_save("E21c_requirement", out)
    return out


if __name__ == "__main__":
    import sys
    if "requirement" in sys.argv:
        requirement()
    else:
        main()
        requirement()
