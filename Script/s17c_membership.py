"""Step 17c - true-trajectory membership of the E20 runs (Supplementary S23).

A feasible optimisation problem does not prove that the true trajectory lies in the feasible set.
Because the injected minutes are known, every injected run is checked directly: the true PV output
and load of every injected minute are compared with the envelopes of the tier, and the true energy
of every injected gap segment with its counter anchor and tolerance. Each run and tier is then put
in one of four states:

  A  model feasible and true trajectory feasible   -> the certificate covers the truth
  B  model feasible but true trajectory infeasible -> the certificate is not guaranteed
  C  model infeasible (relaxation needed)           -> the failure is detected
  D  solver failure (no valid bound)

Outputs results/e20_membership.csv and the key "E20_membership" of identifiability_experiments.json.
"""
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

import s17_identifiability_experiments as m
import trace_flex as tf

TOL_W = 1e-6        # W, numerical slack on the envelopes
TOL_WH = 1e-6       # Wh, numerical slack on the anchors


def check(x):
    name, d0, target, r, pat, seed = x["dataset"], x["d0"], x["target"], x["r"], x["pattern"], x["seed"]
    d1 = d0 + (3 if name == "Pecan" else 7)
    ds, fr, un = m.slice_data(name, d0, d1)
    inj = m.patterns(fr, un, target, r, pat, np.random.default_rng(seed))
    hs = list(fr)
    un2 = {h: un[h] | inj[h] for h in hs}
    com = m.build_com(ds, fr, un2)
    P = np.column_stack([fr[h]["P"].values for h in hs]).astype(float)
    G = np.clip(np.column_stack([fr[h]["G"].values for h in hs]).astype(float), 0, None)
    L = G + P
    known = ~np.column_stack([un[h] for h in hs])            # truth available
    injm = np.column_stack([inj[h] for h in hs]) & known
    obs = {"I": np.clip(P, 0, None) / 60, "X": np.clip(-P, 0, None) / 60, "G": G / 60}
    out = []
    for tier in m.TIERS:
        com.set_tier(tier)
        env = {"Gmax": G > com.Gmax + TOL_W, "Gmin": G < com.Gmin - TOL_W,
               "Lmax": L > com.Lmax + TOL_W, "Lmin": L < com.Lmin - TOL_W}
        env_v = {k: int((v & injm).sum()) for k, v in env.items()}
        exc = np.zeros(G.shape)
        for arr in (G - com.Gmax, com.Gmin - G, L - com.Lmax, com.Lmin - L):
            exc = np.maximum(exc, np.nan_to_num(arr, nan=0.0))
        env_max = float(exc[injm].max()) if injm.any() else 0.0
        anc_max = 0.0
        anc_v, anc_n = 0, 0
        for j in range(com.N):
            for s, e in tf.gap_segments(com.unk[:, j]):
                seg = slice(s, e + 1)
                if not injm[seg, j].any() or not known[seg, j].all():
                    continue               # segment without injected minutes, or truth not available
                an = com.anchors(j, s, e)
                for ch in ("I", "X", "G"):
                    if an.get(ch) is None:
                        continue
                    anc_n += 1
                    E, tol = an[ch]
                    ex = abs(obs[ch][seg, j].sum() - E) - tol
                    anc_max = max(anc_max, ex)
                    if ex > TOL_WH:
                        anc_v += 1
        res = x["res"][tier]
        truth_ok = sum(env_v.values()) == 0 and anc_v == 0
        model_ok = res.get("relax_Q", 0) == 0
        valid = res.get("bounds_valid", True)
        state = "D" if not valid else ("C" if not model_ok else ("A" if truth_ok else "B"))
        out.append(dict(dataset=name, d0=d0, target=target, r=r, pattern=pat, seed=seed, tier=tier,
                        injected_minutes=int(injm.sum()), anchors_checked=anc_n, anchor_violations=anc_v,
                        **{f"env_{k}": v for k, v in env_v.items()}, env_max_excess_W=env_max,
                        anchor_max_excess_Wh=anc_max, truth_feasible=truth_ok,
                        relax_Q=res.get("relax_Q", 0), state=state))
    return out


def main(workers=12):
    raw = [x for x in pd.read_pickle(m.RES / "e20_position_raw.pkl") if x["pattern"] != "base"]
    rp = m.RES / "e20_robust_raw.pkl"
    if rp.exists() and "--robust" in sys.argv:
        raw += pd.read_pickle(rp)
    with Pool(workers) as pool:
        rows = [r for rr in pool.imap_unordered(check, raw, chunksize=4) for r in rr]
    d = pd.DataFrame(rows)
    d.to_csv(m.RES / "e20_membership.csv", index=False)
    summ = {}
    for tier, g in d.groupby("tier"):
        summ[tier] = {"n": int(len(g)), "states": {k: int(v) for k, v in g.state.value_counts().items()},
                      "states_by_dataset": {ds: {k: int(v) for k, v in gg.state.value_counts().items()}
                                            for ds, gg in g.groupby("dataset")},
                      # consistency: a run whose model was infeasible must have an infeasible truth
                      "C_with_truth_feasible": int(((g.state == "C") & g.truth_feasible).sum()),
                      "violation_type_share_in_B": {k: float((g[g.state == "B"][k] > 0).mean())
                                                    for k in ("env_Gmax", "env_Gmin", "env_Lmax", "env_Lmin",
                                                              "anchor_violations")} if (g.state == "B").any() else {},
                      "B_env_excess_W_quantiles": {q: float(g[g.state == "B"].env_max_excess_W.quantile(q)) for q in (0.5, 0.9)} if (g.state == "B").any() else {},
                      "B_anchor_excess_Wh_quantiles": {q: float(g[g.state == "B"].anchor_max_excess_Wh.clip(lower=0).quantile(q)) for q in (0.5, 0.9)} if (g.state == "B").any() else {},
                      "B_within_10W_10Wh": int(((g.state == "B") & (g.env_max_excess_W <= 10) & (g.anchor_max_excess_Wh <= 10)).sum())}
    m.merge_save("E20_membership", summ)
    print(summ)


if __name__ == "__main__":
    main()
