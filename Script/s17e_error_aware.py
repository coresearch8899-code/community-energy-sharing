"""Step 17e - measurement-error-aware feasible set and external test of evidence-dependent settlement.

The true-trajectory check of E20 (s17c) showed that recorded data often violate the feasible set:
PV output above the empirical envelope at inverter clipping, export larger than the PV output
(negative derived load, i.e. registers that are inconsistent with each other) and counter
differences that disagree with the integrated power by more than the tolerance.  This step

  1. defines a measurement-error-aware set U_err: every envelope is widened, per meter, by the
     largest violation found on the OBSERVED minutes of the same record (the hidden minutes are
     never used, so there is no leakage), export may exceed PV output by the largest observed
     excess (x_slack), and every counter anchor gets the largest observed excess of the
     counter-power discrepancy over windows of the same length;
  2. part "e6":   replays the E6 windows (s04, same random stream) and checks the true trajectory
                  of every injected gap against U (as specified) and U_err;
  3. part "e20":  checks every E20 run (s17) against U and U_err (no new optimisation);
  4. part "ext":  E22 on OPSD (4 x 7 days) and Pecan Street (3 days): independent 30-min losses of
                  10 % of every meter's minutes (M6a, seed 1) plus the real gaps; certified Q and
                  B_Delta (Delta = 5, 15, 30, 60 min) per day in the statistical and empirical tiers,
                  under U and U_err; fixed 1-60 min settlement against the evidence-dependent
                  interval at eps = 5, 10, 20 %, with the recorded reference TSB and the membership
                  of the true trajectory of every period;
  5. part "summary".
Outputs results/membership_e6.csv, results/membership_e20_err.csv, results/e22_external.pkl,
results/e22_external.csv and the keys "E6_membership", "E20_membership_err", "E22_external" of
results/identifiability_experiments.json.
"""
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

import s17_identifiability_experiments as m
import trace_flex as tf
from pipeline import SolverFailure

WIN = (30, 120, 480, 1440)
TOL_W, TOL_WH = 1e-6, 1e-6
EPS = (0.05, 0.10, 0.20)
BLOCKS = (5, 15, 30, 60)
TL = 30.0


# ----------------------------------------------------------------------------- U_err
def _colmax(a, obs):
    v = np.where(obs, a, -np.inf).max(0)
    return np.clip(np.where(np.isfinite(v), v, 0.0), 0.0, None)


def anchor_kappa(com):
    """Largest excess of |counter difference - integrated power| over the anchor tolerance, on fully
    observed windows of length 30, 120, 480 and 1440 min; per channel, meter and window length (Wh)."""
    T = com.T
    out = {}
    for ch, cc in (("I", "CI"), ("X", "CX"), ("G", "CG")):
        k = np.zeros((com.N, len(WIN)))
        for j in range(com.N):
            C = com.cnt[cc][:, j]
            if not np.isfinite(C).any():
                continue
            P, G = com.P[:, j], com.G[:, j]
            e = {"I": np.clip(P, 0, None), "X": np.clip(-P, 0, None), "G": G}[ch] / 60
            obs = np.isfinite(e) & ~com.unk[:, j]
            ce = np.concatenate([[0.0], np.cumsum(np.where(obs, e, 0.0))])
            cn = np.concatenate([[0], np.cumsum(~obs)])
            okc = np.isfinite(C) & obs
            for w, L in enumerate(WIN):
                a = np.arange(0, T - L, max(L // 2, 1))
                b = a + L
                good = okc[a] & okc[b] & (cn[b + 1] - cn[a + 1] == 0)
                if not good.any():
                    continue
                a, b = a[good], b[good]
                dC = (C[b] - C[a]) / com.gain[cc][j]
                Ei = ce[b + 1] - ce[a + 1]
                tol = 2 * com.q[j] + 0.01 * np.abs(dC)
                k[j, w] = max(0.0, float(np.max(np.abs(dC - Ei) - tol)))
        out[ch] = np.maximum.accumulate(k, axis=1)       # non-decreasing in window length
    return out


def err_margins(com):
    """Margins of U_err for the current tier, from the observed minutes of the record."""
    obs = ~com.unk & np.isfinite(com.P) & np.isfinite(com.G)
    day = com.Gmax > 0
    X = np.clip(-np.nan_to_num(com.P), 0, None)
    return {"mG_day": _colmax(np.where(day, com.G - com.Gmax, -np.inf), obs),
            "mG_night": _colmax(np.where(~day, com.G - com.Gmax, -np.inf), obs),
            "mGmin": _colmax(com.Gmin - com.G, obs),
            "mLmax": _colmax(com.L - com.Lmax, obs),
            "mLmin": _colmax(com.Lmin - com.L, obs),
            "x_slack": _colmax(X - com.G, obs),
            "kappa": anchor_kappa(com)}


def kappa_for(kap_row, n):
    for w, L in enumerate(WIN):
        if n <= L:
            return float(kap_row[w])
    return float(kap_row[-1]) * n / WIN[-1]


def apply_err(com, mg):
    """Widen the envelopes of the current tier to U_err and wrap the counter anchors."""
    day = com.Gmax > 0
    com.Gmax = com.Gmax + np.where(day, mg["mG_day"][None, :], mg["mG_night"][None, :])
    com.Gmin = np.clip(com.Gmin - mg["mGmin"][None, :], 0, None)
    com.Lmax = com.Lmax + mg["mLmax"][None, :]
    com.Lmin = com.Lmin - mg["mLmin"][None, :]
    com.x_slack = np.tile(mg["x_slack"], (com.T, 1))
    if not hasattr(com, "_anchors_spec"):
        com._anchors_spec = com.anchors
    base = com._anchors_spec
    kap = mg["kappa"]

    def anchors(j, s, e):
        out = base(j, s, e)
        n = e - s + 1
        return {ch: (None if v is None else (v[0], v[1] + kappa_for(kap[ch][j], n))) for ch, v in out.items()}
    com.anchors = anchors


def reset_spec(com):
    com.x_slack = None
    if hasattr(com, "_anchors_spec"):
        com.anchors = com._anchors_spec


def set_tier_and_set(com, tier, uset):
    reset_spec(com)
    com.set_tier(tier)
    mg = None
    if uset == "err":
        mg = err_margins(com)
        apply_err(com, mg)
    return mg


# ----------------------------------------------------------------------------- membership of a truth
def truth_check(com, G, P, injm, known):
    """Envelope and anchor violations of the true trajectory (G, P: [T, N] W) on the injected minutes
    injm, for the current tier and set of com.  known: minutes where the truth exists."""
    L = G + P
    X = np.clip(-P, 0, None)
    xs = com.x_slack if com.x_slack is not None else np.zeros_like(G)
    viol = {"Gmax": G - com.Gmax, "Gmin": com.Gmin - G, "Lmax": L - com.Lmax, "Lmin": com.Lmin - L,
            "XoverG": X - G - xs}
    env = {k: int(((np.nan_to_num(v, nan=-1) > TOL_W) & injm).sum()) for k, v in viol.items()}
    exc = np.zeros(G.shape)
    for v in viol.values():
        exc = np.maximum(exc, np.nan_to_num(v, nan=0.0))
    env_max = float(exc[injm].max()) if injm.any() else 0.0
    obs = {"I": np.clip(P, 0, None) / 60, "X": X / 60, "G": G / 60}
    anc_v = anc_n = 0
    anc_max = 0.0
    for j in range(com.N):
        for s, e in tf.gap_segments(com.unk[:, j]):
            seg = slice(s, e + 1)
            if not injm[seg, j].any() or not known[seg, j].all():
                continue
            an = com.anchors(j, s, e)
            for ch in ("I", "X", "G"):
                if an.get(ch) is None:
                    continue
                anc_n += 1
                E, tol = an[ch]
                ex = abs(obs[ch][seg, j].sum() - E) - tol
                anc_max = max(anc_max, ex)
                anc_v += int(ex > TOL_WH)
    return dict(env, env_max_excess_W=env_max, anchors_checked=anc_n, anchor_violations=anc_v,
                anchor_max_excess_Wh=anc_max, truth_feasible=bool(sum(env.values()) == 0 and anc_v == 0))


# ----------------------------------------------------------------------------- part e6
def e6_tasks():
    """Replay the random stream of s04.main() to recover the start of every E6 block window."""
    import s04_fault_injection as s4
    s4.rng = np.random.default_rng(42)
    tasks = []
    for mk in (s4.ds_adihome, s4.ds_opsd, s4.ds_pecan):
        ds = mk()
        for L in s4.LENGTHS:
            if ds["name"] == "Pecan" and L > 240:
                continue
            for r in range(s4.REPS):
                tg = ds["targets"][r % len(ds["targets"])]
                s = s4.sample_start(ds, tg, L)
                if s is not None:
                    tasks.append((ds["name"], tg, int(s), int(L)))
        if ds["name"] != "Pecan":
            for rate in (0.01, 0.05, 0.10, 0.20, 0.30):
                for r in range(5):
                    s4.random_gaps(ds, ds["targets"][r % len(ds["targets"])], rate)
    return tasks


_DS4 = {}


def _ds4(name):
    if name not in _DS4:
        import s04_fault_injection as s4
        _DS4[name] = {"adiHOME": s4.ds_adihome, "OPSD": s4.ds_opsd, "Pecan": s4.ds_pecan}[name]()
    return _DS4[name]


def run_e6(task):
    import s04_fault_injection as s4
    from pipeline import Community, clear_sky_shape, solar_elevation
    name, target, s_abs, length = task
    ds = _ds4(name)
    T = len(next(iter(ds["frames"].values())))
    d_s = max(0, (s_abs // 1440 - 3) * 1440); d_e = min(T, (s_abs // 1440 + 4) * 1440)
    fr, un = s4.window_frames(ds, d_s, d_e)
    idx = fr[target].index
    inj = np.zeros(len(idx), bool); inj[s_abs - d_s: s_abs - d_s + length] = True
    inj &= ~un[target]
    un2 = dict(un); un2[target] = un[target] | inj
    com = Community(fr, un2, clear_sky_shape(idx, ds["lat"], ds["lon"], ds["tz"]), quantum=ds["q"],
                    elev=solar_elevation(idx, ds["lat"], ds["lon"], ds["tz"]))
    j = com.h.index(target)
    win = np.where(inj)[0]
    w0, w1 = win.min(), win.max()
    clean = not np.delete(com.unk, j, axis=1)[w0:w1 + 1].any()
    hs = com.h
    P = np.column_stack([fr[h]["P"].values for h in hs]).astype(float)
    G = np.clip(np.column_stack([fr[h]["G"].values for h in hs]).astype(float), 0, None)
    injm = np.zeros_like(com.unk); injm[:, j] = inj
    known = ~np.column_stack([un[h] for h in hs])
    rows = []
    for tier in ("phys", "data"):
        for uset in ("spec", "err"):
            set_tier_and_set(com, tier, uset)
            rows.append(dict(dataset=name, target=target, start=s_abs, length=int(inj.sum()), clean_window=clean,
                             tier=tier, set=uset, **truth_check(com, G, P, injm, known)))
    return rows


# ----------------------------------------------------------------------------- part e20
def run_e20(x):
    name, d0, target, r, pat, seed = x["dataset"], x["d0"], x["target"], x["r"], x["pattern"], x["seed"]
    d1 = d0 + (3 if name == "Pecan" else 7)
    ds, fr, un = m.slice_data(name, d0, d1)
    inj = m.patterns(fr, un, target, r, pat, np.random.default_rng(seed))
    hs = list(fr)
    un2 = {h: un[h] | inj[h] for h in hs}
    com = m.build_com(ds, fr, un2)
    P = np.column_stack([fr[h]["P"].values for h in hs]).astype(float)
    G = np.clip(np.column_stack([fr[h]["G"].values for h in hs]).astype(float), 0, None)
    known = ~np.column_stack([un[h] for h in hs])
    injm = np.column_stack([inj[h] for h in hs]) & known
    rows = []
    for tier in m.TIERS:
        for uset in ("spec", "err"):
            set_tier_and_set(com, tier, uset)
            rows.append(dict(dataset=name, d0=d0, target=target, r=r, pattern=pat, seed=seed, tier=tier, set=uset,
                             relax_Q=x["res"][tier].get("relax_Q", 0), **truth_check(com, G, P, injm, known)))
    return rows


# ----------------------------------------------------------------------------- part ext (E22 external)
def ext_specs():
    return [("OPSD", a, a + 7) for a in (0, 14, 28, 42)] + [("Pecan", 0, 3)]


def run_ext(args):
    """args = (dataset, first day, last day + 1, set[, pattern, seed]); default pattern M6a, seed 1."""
    name, d0, d1, uset = args[:4]
    pattern, seed = (args[4], args[5]) if len(args) > 4 else ("M6a", 1)
    t0 = time.time()
    ds, fr, un = m.slice_data(name, d0, d1)
    hs = list(fr)
    inj = m.patterns(fr, un, hs[0], 0.10, pattern, np.random.default_rng(seed))
    if inj is None:
        return {"dataset": name, "d0": d0, "set": uset, "pattern": pattern, "seed": seed, "skipped": True}
    un2 = {h: un[h] | inj[h] for h in hs}
    com = m.build_com(ds, fr, un2)
    P = np.column_stack([fr[h]["P"].values for h in hs]).astype(float)
    G = np.clip(np.column_stack([fr[h]["G"].values for h in hs]).astype(float), 0, None)
    real = np.column_stack([un[h] for h in hs])
    injm = np.column_stack([inj[h] for h in hs]) & ~real
    out = {"dataset": name, "d0": d0, "set": uset, "pattern": pattern, "seed": seed, "T": com.T,
           "tiers": certify_periods(com, uset, P, G, real, injm)}
    out["runtime"] = time.time() - t0
    out["injected_share"] = float(injm.any(1).mean())
    print("ext", name, d0, uset, pattern, seed, round(out["runtime"]), "s", flush=True)
    return out


def certify_periods(com, uset, P, G, real, injm, tiers=m.TIERS, membership=True):
    """Certified Q and B_Delta per settlement period (days, merged where a component crosses midnight) in the
    given tiers (narrowest first, shared relaxation floor) under U ('spec') or U_err ('err')."""
    T = com.T
    hs = com.h
    known = ~real
    # recorded reference (truth exists only outside the real gaps)
    Pr = np.where(known, P, 0.0)
    Sr, Dr = np.clip(-Pr, 0, None).sum(1), np.clip(Pr, 0, None).sum(1)
    I0 = np.clip(np.nan_to_num(com.P), 0, None); X0 = np.clip(-np.nan_to_num(com.P), 0, None)
    S0, D0 = X0.sum(1), I0.sum(1)
    out = {"tiers": {}}
    floor = {}
    for tier in tiers:                         # narrowest tier first: its relaxation levels are shared
        mg = set_tier_and_set(com, tier, uset)
        com.relax_floor = dict(floor); com.relax_used = {}
        iv = com.interval(time_limit=TL)
        if tier == tiers[0]:
            floor = dict(com.relax_used)
        B, failed = {}, []
        for b in BLOCKS:
            try:                               # a failed component marks only the periods that contain it
                B[b] = com.bias_interval(b, time_limit=TL, on_fail="mark")
            except SolverFailure as ex:
                failed.append(b); B[b] = None
        # settlement periods: days, merged where a component crosses midnight
        day_of = np.arange(T) // 1440
        nd = T // 1440
        parent = list(range(nd))

        def find(a):
            while parent[a] != a:
                a = parent[a]
            return a
        spans = [(c[0], c[1]) for c in iv["components"]]
        for b in BLOCKS:
            if B[b] is not None:
                spans += [(c[0], c[1]) for c in B[b]["components"]]
        for s, e in spans:
            a = find(int(day_of[s]))
            for d in range(int(day_of[s]), int(day_of[e]) + 1):
                parent[find(d)] = a
        per = np.array([find(int(d)) for d in day_of])
        rows = []
        for p in sorted(set(per)):
            msk = per == p
            t0_, t1_ = int(np.where(msk)[0][0]), int(np.where(msk)[0][-1])
            kn = msk & ~com.unk.any(1)
            qk = float(np.minimum(S0[kn], D0[kn]).sum() / 60e3)
            qc = [c for c in iv["components"] if c[0] >= t0_ and c[1] <= t1_]
            Qm = qk + sum(c[2] for c in qc); Qp = qk + sum(c[3] for c in qc)
            r = {"period": int(p), "days": int((t1_ - t0_ + 1) // 1440), "Q_minus": Qm, "Q_plus": Qp,
                 "relax": int(max([c[7] for c in qc] + [0])),
                 "real_gap_minutes": int(real[msk].any(1).sum()),
                 "Q1_ref": float(np.minimum(Sr[msk], Dr[msk]).sum() / 60e3)}
            for b in BLOCKS:
                nB = (t1_ - t0_ + 1) // b
                Sb = S0[t0_:t1_ + 1].reshape(nB, b); Db = D0[t0_:t1_ + 1].reshape(nB, b)
                bunk = com.unk[t0_:t1_ + 1].any(1).reshape(nB, b).any(1)
                fixed = float((np.minimum(Sb.sum(1), Db.sum(1)) - np.minimum(Sb, Db).sum(1))[~bunk].sum() / 60e3)
                qdk = float(np.minimum(Sb.sum(1), Db.sum(1))[~bunk].sum() / 60e3)
                if B[b] is None:
                    r[f"B{b}"] = [np.nan, np.inf]; r[f"TSBbar{b}"] = np.inf; r[f"B{b}_status"] = "not_computed"
                else:
                    cc = [c for c in B[b]["components"] if c[0] >= t0_ and c[1] <= t1_]
                    r[f"B{b}"], r[f"B{b}_status"] = tf.period_bias_bounds(fixed, qdk, Qm, cc)
                    Bp = r[f"B{b}"][1]
                    r[f"TSBbar{b}"] = (Bp / (Qm + Bp) if Qm + Bp > 0 else 0.0) if np.isfinite(Bp) else np.inf
                Srb = Sr[t0_:t1_ + 1].reshape(nB, b).sum(1); Drb = Dr[t0_:t1_ + 1].reshape(nB, b).sum(1)
                r[f"Qref{b}"] = float(np.minimum(Srb, Drb).sum() / 60e3)
                r[f"TSBref{b}"] = (r[f"Qref{b}"] - r["Q1_ref"]) / r[f"Qref{b}"] if r[f"Qref{b}"] > 0 else 0.0
            # membership of the true trajectory in this period
            if membership:
                im = injm.copy(); im[~msk] = False
                r.update({f"mem_{k}": v for k, v in truth_check(com, G, P, im, known).items()})
            rows.append(r)
        out["tiers"][tier] = {"periods": rows, "failed_blocks": failed, "Q_minus": iv["Q_minus"], "Q_plus": iv["Q_plus"],
                              "margins": None if mg is None else {k: (v.tolist() if isinstance(v, np.ndarray) else
                                                                      {c: a.tolist() for c, a in v.items()})
                                                                  for k, v in mg.items()}}
    return out["tiers"]


def _choose(r, eps):
    dstar = 1
    for b in BLOCKS:
        if r[f"TSBbar{b}"] <= eps:
            dstar = b
        else:
            break
    return dstar


def ext_summary(runs, keys=("dataset", "set", "tier"), csv="e22_external.csv"):
    rows = []
    for x in runs:
        if x.get("skipped"):
            continue
        for tier, t in x["tiers"].items():
            for r in t["periods"]:
                rows.append(dict(dataset=x["dataset"], d0=x["d0"], set=x["set"], tier=tier,
                                 pattern=x.get("pattern", "M6a"), seed=x.get("seed", 1), **{
                    k: v for k, v in r.items() if not isinstance(v, list)},
                    **{f"B{b}_lo": r[f"B{b}"][0] for b in BLOCKS}, **{f"B{b}_hi": r[f"B{b}"][1] for b in BLOCKS}))
    d = pd.DataFrame(rows)
    if "mem_truth_feasible" not in d:
        d["mem_truth_feasible"] = np.nan
    d.to_csv(m.RES / csv, index=False)
    summ = {}
    for kk, g in d.groupby(list(keys)):
        recs1 = int(g.days.sum() * 1440)
        fixed = {"1": {"worst_excess_kWh": 0.0, "ref_excess_kWh": 0.0, "records_per_meter": recs1,
                       "uncertified": {str(e): 0 for e in EPS}}}
        for b in BLOCKS:
            fixed[str(b)] = {"worst_excess_kWh": float(g[f"B{b}_hi"].sum()),
                             "proven_excess_kWh": float(g[f"B{b}_lo"].sum()),
                             "ref_excess_kWh": float((g[f"Qref{b}"] - g.Q1_ref).sum()),
                             "records_per_meter": recs1 // b,
                             "uncertified": {str(e): int((g[f"TSBbar{b}"] > e).sum()) for e in EPS}}
        evid = {}
        for e in EPS:
            ch = [_choose(r, e) for _, r in g.iterrows()]
            wex = sum(r[f"B{b}_hi"] for (_, r), b in zip(g.iterrows(), ch) if b > 1)
            rex = sum(r[f"Qref{b}"] - r.Q1_ref for (_, r), b in zip(g.iterrows(), ch) if b > 1)
            recs = int(sum(r.days * 1440 // b for (_, r), b in zip(g.iterrows(), ch)))
            # a certified period (b > 1) whose recorded reference TSB at the chosen b exceeds eps
            contra = int(sum((b > 1) and (r[f"TSBref{b}"] > e) for (_, r), b in zip(g.iterrows(), ch)))
            evid[str(e)] = {"choice": ch, "worst_excess_kWh": float(wex), "ref_excess_kWh": float(rex),
                            "records_per_meter": recs, "periods_above_1min": int(sum(b > 1 for b in ch)),
                            "contradicted": contra}
        # longest fixed interval whose conservative bound is within eps in EVERY period (same rule, fixed)
        fixed_ok = {}
        for e in EPS:
            best = 1
            for b in BLOCKS:
                if (g[f"TSBbar{b}"] <= e).all():
                    best = b
                else:
                    break
            fixed_ok[str(e)] = {"interval": best, "records_per_meter": recs1 // best,
                                "worst_excess_kWh": 0.0 if best == 1 else float(g[f"B{best}_hi"].sum())}
        summ["|".join(map(str, kk))] = {
            "periods": int(len(g)), "days": int(g.days.sum()), "Q1_ref_kWh": float(g.Q1_ref.sum()),
            "Q_minus": float(g.Q_minus.sum()), "Q_plus": float(g.Q_plus.sum()),
            "ref_in_Q": int(((g.Q_minus - 1e-6 <= g.Q1_ref) & (g.Q1_ref <= g.Q_plus + 1e-6)).sum()),
            "periods_with_real_gaps": int((g.real_gap_minutes > 0).sum()),
            "truth_feasible_periods": (int(g.mem_truth_feasible.sum()) if g.mem_truth_feasible.notna().all() else None),
            "relaxed_periods": int((g.relax > 0).sum()),
            "bound_status": {str(b): ({k: int(v) for k, v in g[f"B{b}_status"].value_counts().items()}
                                      if f"B{b}_status" in g and g[f"B{b}_status"].notna().all() else
                                      {"ok": int(np.isfinite(g[f"B{b}_hi"]).sum()),
                                       "no_valid_bound": int((~np.isfinite(g[f"B{b}_hi"])).sum())})
                             for b in BLOCKS},
            "TSBref60_range": [float(g.TSBref60.min()), float(g.TSBref60.max())],
            "fixed": fixed, "evidence": evid, "fixed_certified_all": fixed_ok}
    return summ


# ----------------------------------------------------------------------------- summaries
def cert_membership():
    """Decision state at Delta = 60 min (runs without relaxation, as in E20) crossed with the membership state
    of the recorded trajectory in U (s17c) and with its feasibility in U_err (this step)."""
    pos = pd.read_csv(m.RES / "e20_position.csv")
    pos = pos[(pos.pattern != "base") & (pos.relax_Q == 0) & pos.bounds_valid & (pos.relax_B == 0)]
    mem = pd.read_csv(m.RES / "e20_membership.csv")[["dataset", "d0", "target", "r", "pattern", "tier", "state"]]
    err = pd.read_csv(m.RES / "membership_e20_err.csv")
    err = err[err.set == "err"][["dataset", "d0", "target", "r", "pattern", "tier", "truth_feasible"]].rename(
        columns={"truth_feasible": "feasible_err"})
    keys = ["dataset", "d0", "target", "r", "pattern", "tier"]
    d = pos.merge(mem, on=keys, how="left").merge(err, on=keys, how="left")
    out = {"n_runs_unmatched": int(d.state.isna().sum())}
    for e in EPS:
        st = np.where(d.TSB60_hi <= e, "certified", np.where(d.TSB60_lo > e, "proven_violation", "undecided"))
        x = d.assign(dec=st)
        out[str(e)] = {t: {dec: {"n": int(len(gg)), "A": int((gg.state == "A").sum()), "B": int((gg.state == "B").sum()),
                                 "feasible_err": int(gg.feasible_err.fillna(False).sum()),
                                 "truth_tsb_above_eps": int((gg.TSB60_ref > e).sum())}
                           for dec, gg in g.groupby("dec")}
                       for t, g in x.groupby("tier")}
    return out


def mem_summary(d, keys):
    out = {}
    for k, g in d.groupby(keys):
        out["|".join(map(str, k))] = {"n": int(len(g)), "truth_feasible": int(g.truth_feasible.sum()),
                                      "share": float(g.truth_feasible.mean())}
    return out


def main(parts, workers=12):
    if "e6" in parts:
        tasks = e6_tasks()
        print("e6 windows", len(tasks), flush=True)
        with Pool(workers) as pool:
            rows = [r for rr in pool.imap_unordered(run_e6, tasks, chunksize=4) for r in rr]
        d = pd.DataFrame(rows)
        # check the replay against fault_injection.csv: same (dataset, target, length) multiset
        fi = pd.read_csv(m.RES / "fault_injection.csv")
        ref = fi[(fi.tag == "block") & (fi.method == "TRACE")][["dataset", "target", "length"]]
        got = d[(d.tier == "phys") & (d.set == "spec")][["dataset", "target", "length"]]
        match = sorted(map(tuple, ref.values.tolist())) == sorted(map(tuple, got.values.tolist()))
        d.to_csv(m.RES / "membership_e6.csv", index=False)
        cl = d[d.clean_window]
        m.merge_save("E6_membership", {"replay_matches_fault_injection": bool(match), "windows": int(len(got)),
                                       "clean_windows": int(cl[(cl.tier == "phys") & (cl.set == "spec")].shape[0]),
                                       "by_tier_set": mem_summary(cl, ["tier", "set"]),
                                       "by_dataset": mem_summary(cl, ["dataset", "tier", "set"])})
        print("e6 replay match", match, mem_summary(cl, ["tier", "set"]), flush=True)
    if "e20" in parts:
        raw = [x for x in pd.read_pickle(m.RES / "e20_position_raw.pkl") if x["pattern"] != "base"]
        with Pool(workers) as pool:
            rows = [r for rr in pool.imap_unordered(run_e20, raw, chunksize=4) for r in rr]
        d = pd.DataFrame(rows)
        d.to_csv(m.RES / "membership_e20_err.csv", index=False)
        m.merge_save("E20_membership_err", {"by_tier_set": mem_summary(d, ["tier", "set"]),
                                            "by_dataset": mem_summary(d, ["dataset", "tier", "set"])})
        print("e20", mem_summary(d, ["tier", "set"]), flush=True)
    if "ext" in parts:
        tasks = [(n, a, b, u) for n, a, b in ext_specs() for u in ("spec", "err")]
        with Pool(min(workers, len(tasks))) as pool:
            runs = list(pool.imap_unordered(run_ext, tasks))
        pd.to_pickle(runs, m.RES / "e22_external.pkl")
    if "crosstab" in parts or "summary" in parts:
        ct = cert_membership()
        m.merge_save("E20_cert_membership", ct)
        print("crosstab 0.2", ct["0.2"], flush=True)
    if "summary" in parts:
        runs = pd.read_pickle(m.RES / "e22_external.pkl")
        s = ext_summary(runs)
        m.merge_save("E22_external", s)
        for k, v in s.items():
            print(k, {kk: v[kk] for kk in ("periods", "ref_in_Q", "truth_feasible_periods", "relaxed_periods")},
                  {e: (round(v["evidence"][e]["worst_excess_kWh"], 2), v["evidence"][e]["records_per_meter"],
                       v["evidence"][e]["contradicted"]) for e in v["evidence"]},
                  {b: round(v["fixed"][b]["worst_excess_kWh"], 2) for b in v["fixed"]}, flush=True)


if __name__ == "__main__":
    w = [int(a.split("=")[1]) for a in sys.argv[1:] if a.startswith("--workers=")]
    main([a for a in sys.argv[1:] if not a.startswith("--")] or ["e6", "e20", "ext", "summary"], *(w or []))
