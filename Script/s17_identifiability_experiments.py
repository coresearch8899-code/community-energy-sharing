"""Step 17 - identifiability experiments on recorded-reference data (Section 4.8, Supplementary S23–S25).

position      E20: does the position of missing data matter more than its amount?  In 7-day slices of
              adiHOME (1-17 Sep), OPSD Konstanz and Pecan Street, the same share r of a meter's minutes
              (1, 5, 10, 20, 30 %) is removed in different temporal patterns:
                single meter: M1 random 30-min blocks, M2 one continuous outage, M3 blocks with the most
                sign changes of the community net position, M4 blocks of highest PV output of that meter,
                M5 blocks of highest community import;
                every meter:  M6a independent random blocks per meter, M6b the same blocks for all meters.
              Added width of the certified interval of Q_1 (both tiers) and certified bounds B+-_Delta
              (Delta = 15, 60 min) for the three-state decision map (certified / proven violation /
              undecided), with r and the pattern as factors.
architecture  E21: value of metering architectures for the outage patterns M2 and M6b (r = 10 %, 30 %),
              empirical tier: no counters; boundary counters (baseline); interval energy totals of every
              meter at 60 or 15 min (A60, A15); a community aggregate net-energy monitor at 60, 15 or 1 min
              (D60, D15, D1; simulated from the members' meters, class-1 accuracy); A15 + D1.  A local buffer
              recovers the data and gives zero width by construction.
evidence      E22: evidence-dependent settlement on the adiHOME month from the logged components of
              s11 (no new optimisation): per settlement period (days, merged where a component crosses
              midnight) the longest interval whose conservative worst-case TSB (Eq. 12) is within the
              tolerance, against fixed 5-60 min settlement.
Outputs results/identifiability_experiments.json and results/e20_position.csv, results/e21_architecture.csv
"""
import json
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from common import DATA, RES, save_json
from pipeline import Community, clear_sky_shape, solar_elevation
import trace_flex as tf

RATIOS = (0.01, 0.05, 0.10, 0.20, 0.30)
PATTERNS = ("M1", "M2", "M3", "M4", "M5", "M6a", "M6b")
BLK = 30
DELTAS = (15, 60)
EPS = (0.05, 0.10, 0.20)
TL = 30.0
ARCH = ("none", "C", "A60", "A15", "D60", "D15", "D1", "A15+D1")
ARCH_TIER = "phys"      # E21: widest envelope available (device ratings where known, else empirical), level 3
ROBUST_SEEDS = (2, 3, 4, 5, 6)
ARCH_ENV_LEVEL = 3      # of the ladder, with the anchors and net bands of the architecture kept as specified
OUTJ = RES / "identifiability_experiments.json"


# ----------------------------------------------------------------------------- slices
def slice_specs():
    """(dataset, first day, last day + 1, targets) of the 7-day slices (Pecan: its 3 days)."""
    return ([("adiHOME", a, a + 7) for a in (0, 5, 10)] + [("OPSD", a, a + 7) for a in (0, 14, 28, 42)]
            + [("Pecan", 0, 3)])


_DS = {}


def get_ds(name):
    if name not in _DS:
        from s04_fault_injection import ds_adihome, ds_opsd, ds_pecan
        _DS[name] = {"adiHOME": ds_adihome, "OPSD": ds_opsd, "Pecan": ds_pecan}[name]()
    return _DS[name]


def slice_data(name, d0, d1):
    ds = get_ds(name)
    a, b = d0 * 1440, d1 * 1440
    fr = {k: v.iloc[a:b].copy() for k, v in ds["frames"].items()}
    un = {k: v[a:b].copy() for k, v in ds["unk"].items()}
    return ds, fr, un


def build_com(ds, fr, un):
    idx = fr[next(iter(fr))].index
    shape = clear_sky_shape(idx, ds["lat"], ds["lon"], ds["tz"])
    elev = solar_elevation(idx, ds["lat"], ds["lon"], ds["tz"])
    return Community(fr, un, shape, quantum=ds["q"], elev=elev)


# ----------------------------------------------------------------------------- missingness patterns
def patterns(fr, un, target, r, pat, rng):
    """Dict house -> bool array of injected minutes (on minutes observed in the data)."""
    hs = list(fr)
    T = len(fr[hs[0]])
    U = np.column_stack([un[h] for h in hs])
    allobs = ~U.any(1)
    nb = T // BLK
    ok = np.array([allobs[max(b * BLK - 1, 0): min((b + 1) * BLK + 1, T)].all() for b in range(nb)])
    cand = np.where(ok)[0]
    k = max(1, int(round(r * T / BLK)))
    k = min(k, len(cand))
    P = np.column_stack([fr[h]["P"].values for h in hs]).astype(float)
    S = np.nansum(np.clip(-P, 0, None), 1); D = np.nansum(np.clip(P, 0, None), 1)
    out = {h: np.zeros(T, bool) for h in hs}

    def put(h, blocks):
        for b in blocks:
            out[h][b * BLK:(b + 1) * BLK] = True

    j = hs.index(target)
    if pat == "M1":
        put(target, rng.choice(cand, k, replace=False))
    elif pat == "M2":
        L = k * BLK
        okt = ~un[target]
        starts = [s for s in range(1, T - L - 1, 15) if okt[s - 1:s + L + 1].all()]
        if not starts:
            return None
        s = int(rng.choice(starts)); out[target][s:s + L] = True
    elif pat in ("M3", "M4", "M5"):
        if pat == "M3":
            sg = np.sign(S - D)
            score = np.array([np.sum(np.abs(np.diff(sg[b * BLK:(b + 1) * BLK])) > 0) for b in cand], float)
        elif pat == "M4":
            G = fr[target]["G"].values.astype(float)
            score = np.array([np.nanmean(G[b * BLK:(b + 1) * BLK]) for b in cand])
        else:
            score = np.array([np.mean(D[b * BLK:(b + 1) * BLK]) for b in cand])
        score = score + 1e-9 * rng.random(len(cand))          # random tie-break
        put(target, cand[np.argsort(-score)[:k]])
    elif pat == "M6a":
        for h in hs:
            put(h, rng.choice(cand, k, replace=False))
    elif pat == "M6b":
        bl = rng.choice(cand, k, replace=False)
        for h in hs:
            put(h, bl)
    elif pat == "M6c":                       # one continuous joint outage of every meter (s17f)
        L = k * BLK
        starts = [s for s in range(1, T - L - 1, 15) if allobs[s - 1:s + L + 1].all()]
        if not starts:
            return None
        s = int(rng.choice(starts))
        for h in hs:
            out[h][s:s + L] = True
    for h in hs:
        out[h] &= ~un[h]
    return out


# ----------------------------------------------------------------------------- certified quantities
TIERS = ("data", "phys")
_BASE = {}


def base_run(name, d0, d1):
    """Certified Q and B_60 of a slice with its real data gaps only (cached on disk per slice and tier)."""
    key = f"{name}_{d0}"
    f = RES / "e20_base" / f"{key}.pkl"
    if key in _BASE:
        return _BASE[key]
    if f.exists():
        _BASE[key] = pd.read_pickle(f)
        return _BASE[key]
    ds, fr, un = slice_data(name, d0, d1)
    com = build_com(ds, fr, un)
    out, fl = {}, {}
    for tier in TIERS:
        com.set_tier(tier); com.relax_floor = dict(fl); com.relax_used = {}
        iv = com.interval(time_limit=TL)
        bi = com.bias_interval(60, time_limit=TL)
        out[tier] = {"Q": [tuple(c[:4]) for c in iv["components"]],
                     "B": [(c[0], c[1], c[2], c[3], c[9]) for c in bi["components"]],
                     "Q_minus": iv["Q_minus"], "Q_plus": iv["Q_plus"],
                     "relaxed": int(sum(c[7] > 0 for c in iv["components"]))}
        if tier == TIERS[0]:
            fl = dict(com.relax_used)
    f.parent.mkdir(exist_ok=True)
    pd.to_pickle(out, f)
    _BASE[key] = out
    return out


def known_parts(com, block=60):
    """Sharing of minutes without unknowns, and fixed bias / settled value of blocks without unknowns."""
    I = np.clip(np.nan_to_num(com.P), 0, None); X = np.clip(-np.nan_to_num(com.P), 0, None)
    S, D = X.sum(1), I.sum(1)
    known = ~com.unk.any(1)
    qk = float(np.minimum(S[known], D[known]).sum() / 60e3)
    nB = com.T // block
    Sb, Db = S.reshape(nB, block), D.reshape(nB, block)
    bunk = com.unk.any(1).reshape(nB, block).any(1)
    fixed = float((np.minimum(Sb.sum(1), Db.sum(1)) - np.minimum(Sb, Db).sum(1))[~bunk].sum() / 60e3)
    qdk = float(np.minimum(Sb.sum(1), Db.sum(1))[~bunk].sum() / 60e3)
    return qk, fixed, qdk, bunk, I, X


def _ladder(solve_fn, anchors, com, sl, n):
    """Relaxation ladder of the paper (Section 3.4): 0 as specified, 1 anchor tolerances x10, 2 no anchors,
    3 widest tier.  Returns the results and the level that made every problem feasible."""
    for lev in range(4):
        env = com._env(sl, lev, n)
        res = solve_fn(com._anchors_at(anchors, lev), env)
        if all(r["status"] != "Infeasible" for r in res):
            return res, lev
    return res, 4


def touched_run(com, inj_any, base, block=60):
    """Q and B_60 bounds of the slice after injection: only the components that contain injected
    minutes are solved again; all other components are those of the base run (same data)."""
    qk, fixed, qdk, bunk, I, X = known_parts(com, block)
    qspans, qlo, qhi, valid, stat, qlev = [], 0.0, 0.0, True, set(), 0
    for s, e in com.components():
        if not inj_any[s:e + 1].any():
            continue
        sl = slice(s, e + 1)
        anchors = [{"house": j, "s": gs, "e": ge, **com.anchors(j, s + gs, s + ge)}
                   for j in range(com.N) for gs, ge in tf.gap_segments(com.unk[sl, j])]

        def q_fn(anc, env, sl=sl):
            args = (I[sl], X[sl], com.unk[sl], env[0], env[1], env[2], anc)
            xs = None if com.x_slack is None else com.x_slack[sl]
            return (tf.sharing_interval(*args, sense=1, time_limit=TL, Gmin=env[3], x_slack=xs),
                    tf.sharing_interval(*args, sense=-1, time_limit=TL, Gmin=env[3], x_slack=xs))
        (lo, hi), lev = _ladder(q_fn, anchors, com, sl, e - s + 1)
        qlev = max(qlev, lev)
        valid &= bool(lo.get("bound_valid") and hi.get("bound_valid")); stat |= {lo["status"], hi["status"]}
        qlo += lo["value"]; qhi += hi["value"]; qspans.append((s, e))
    cov = lambda s, e, spans: any(a <= s and e <= b for a, b in spans)
    Qm = qk + qlo + sum(c[2] for c in base["Q"] if not cov(c[0], c[1], qspans))
    Qp = qk + qhi + sum(c[3] for c in base["Q"] if not cov(c[0], c[1], qspans))
    W_add = (qhi - qlo) - sum(c[3] - c[2] for c in base["Q"] if cov(c[0], c[1], qspans))
    bspans, blo, bhi, bqd, blev = [], 0.0, 0.0, 0.0, 0
    injb = inj_any.reshape(-1, block).any(1)
    for b0, b1 in tf.gap_segments(bunk):
        if not injb[b0:b1 + 1].any():
            continue
        s, e = b0 * block, (b1 + 1) * block - 1
        sl = slice(s, e + 1)
        anchors = [{"house": j, "s": gs, "e": ge, **com.anchors(j, s + gs, s + ge)}
                   for j in range(com.N) for gs, ge in tf.gap_segments(com.unk[sl, j])]

        def b_fn(anc, env, sl=sl):
            args = (I[sl], X[sl], com.unk[sl], env[0], env[1], env[2], anc, block)
            xs = None if com.x_slack is None else com.x_slack[sl]
            return (tf.bias_interval(*args, sense=1, time_limit=TL, Gmin=env[3], x_slack=xs),
                    tf.bias_interval(*args, sense=-1, time_limit=TL, Gmin=env[3], x_slack=xs),
                    tf.bias_interval(*args, sense=-1, time_limit=TL, Gmin=env[3], settled_upper=True, x_slack=xs))
        (lo, hi, qd), lev = _ladder(b_fn, anchors, com, sl, e - s + 1)
        blev = max(blev, lev)
        valid &= bool(lo.get("bound_valid") and hi.get("bound_valid") and qd.get("bound_valid"))
        stat |= {lo["status"], hi["status"], qd["status"]}
        blo += max(lo["value"], 0.0); bhi += hi["value"]; bqd += qd["value"]; bspans.append((s, e))
    rest = [c for c in base["B"] if not cov(c[0], c[1], bspans)]
    Bm = fixed + blo + sum(max(c[2], 0.0) for c in rest)
    Bp = min(fixed + bhi + sum(c[3] for c in rest), qdk + bqd + sum(c[4] for c in rest) - Qm)
    return {"Q_minus": Qm, "Q_plus": Qp, "W_add": W_add, "B60": [Bm, Bp], "bounds_valid": valid,
            "statuses": sorted(stat), "n_touched": len(qspans), "relax_Q": qlev, "relax_B": blev}


def truth_tsb(fr, b):
    hs = list(fr)
    P = np.column_stack([fr[h]["P"].values for h in hs]).astype(float)
    ok = np.isfinite(P).all(1)
    S = np.clip(-np.nan_to_num(P), 0, None).sum(1); D = np.clip(np.nan_to_num(P), 0, None).sum(1)
    q1 = np.minimum(S, D).sum() / 60e3
    T = len(S) // b * b
    qd = np.minimum(S[:T].reshape(-1, b).sum(1), D[:T].reshape(-1, b).sum(1)).sum() / 60e3
    return q1, (qd - q1) / qd if qd > 0 else np.nan, float(ok.mean())


def run_position(args):
    name, d0, d1, target, r, pat, seed = args
    rng = np.random.default_rng(seed)
    ds, fr, un = slice_data(name, d0, d1)
    t0 = time.time()
    inj = patterns(fr, un, target, r, pat, rng) if pat != "base" else {h: np.zeros(len(un[h]), bool) for h in un}
    if inj is None:
        return None
    un2 = {h: un[h] | inj[h] for h in un}
    base = base_run(name, d0, d1)
    inj_any = np.column_stack([inj[h] for h in fr]).any(1)
    if pat == "base":
        res = {t: {"Q_minus": base[t]["Q_minus"], "Q_plus": base[t]["Q_plus"], "W_add": 0.0} for t in TIERS}
    else:
        com = build_com(ds, fr, un2)
        res = {}
        for tier in TIERS:
            com.set_tier(tier)
            res[tier] = touched_run(com, inj_any, base[tier])
    q1, tsb60, _ = truth_tsb(fr, 60)
    return dict(dataset=name, d0=d0, target=target, r=r, pattern=pat, seed=seed, n_houses=len(fr),
                missing_records=int(sum(v.sum() for v in inj.values())), missing_minutes=int(inj_any.sum()),
                Q1_ref=q1, TSB60_ref=tsb60, res=res, runtime=time.time() - t0)


# ----------------------------------------------------------------------------- metering architectures
def sub_anchors(com, j, s, e, k, real_unk):
    """Anchors of a gap s..e of house j when every meter also stores its counters at the end of each
    k-min interval (interval energy totals); readings inside real data gaps are not available."""
    if k is None:
        an = com.anchors(j, s, e)
        return [dict(s=s, e=e, **an)]
    bnd = [t for t in range(s, e) if (t + 1) % k == 0 and not real_unk[t, j]]
    if not bnd:
        an = com.anchors(j, s, e)
        return [dict(s=s, e=e, **an)]
    P, G = com.P[:, j], com.G[:, j]
    obs = {"I": np.clip(P, 0, None) / 60, "X": np.clip(-P, 0, None) / 60, "G": G / 60}
    segs = [(s, bnd[0])] + [(bnd[i] + 1, bnd[i + 1]) for i in range(len(bnd) - 1)] + [(bnd[-1] + 1, e)]
    out = []
    for u, v in segs:
        rec = {}
        for ch, cc in (("I", "CI"), ("X", "CX"), ("G", "CG")):
            C = com.cnt[cc][:, j]
            readable = (np.isfinite(C) & ~com.unk[:, j])
            readable[bnd] = np.isfinite(C[bnd])
            if v == e:          # last piece: the usual anchor to the next valid reading after the gap
                a = tf.anchors_for_gap(u, v, C, readable, obs[ch], gain=com.gain[cc][j], q=com.q[j])
                rec[ch] = None if a is None else (a[0], a[1])
                continue
            a = u - 1
            while a >= 0 and not readable[a]:
                a -= 1
            if a < 0 or not np.isfinite(C[v]):
                rec[ch] = None
                continue
            known = np.arange(a + 1, u)
            E = (C[v] - C[a]) / com.gain[cc][j] - np.nansum(obs[ch][known])
            rec[ch] = (max(E, 0.0), 2 * com.q[j] + 0.01 * abs(E))
        out.append(dict(s=u, e=v, **rec))
    return out


def interval_arch(com, arch, truthP, real_unk, inj_any):
    """[Q-, Q+] over the components that contain injected minutes, for one metering architecture."""
    I = np.clip(np.nan_to_num(com.P), 0, None); X = np.clip(-np.nan_to_num(com.P), 0, None)
    parts = set(arch.split("+"))
    kA = 60 if "A60" in parts else 15 if "A15" in parts else None
    kD = 1 if "D1" in parts else 15 if "D15" in parts else 60 if "D60" in parts else None
    net_true = np.where(np.isfinite(truthP), truthP, np.nan)
    netok = np.isfinite(truthP).all(1)
    net = -np.nansum(net_true, 1)                 # S - D (W): export positive
    out, valid = [], True
    for s, e in com.components():
        if not inj_any[s:e + 1].any():
            continue
        sl = slice(s, e + 1)
        anchors = []
        if arch != "none":
            for j in range(com.N):
                for gs, ge in tf.gap_segments(com.unk[sl, j]):
                    # interval totals are added to the boundary counters, never substituted for them, so the
                    # feasible set of an architecture with interval totals is a subset of the baseline set
                    # a meter that stores readings every k min also has the readings of every coarser
                    # interval (60 is a multiple of 15), so the 60-min pieces are kept for A15 (nesting)
                    pieces = sub_anchors(com, j, s + gs, s + ge, None, real_unk)
                    for k_ in [k for k in (60, 15) if kA is not None and k >= kA]:
                        pieces += [a for a in sub_anchors(com, j, s + gs, s + ge, k_, real_unk)
                                   if (a["s"], a["e"]) != (s + gs, s + ge)]
                    for a in pieces:
                        anchors.append({"house": j, "s": a["s"] - s, "e": a["e"] - s,
                                        **{c: a.get(c) for c in ("I", "X", "G")}})
        band = None
        if kD is not None:
            band = []
            # a monitor recording every kD min also gives the totals of the coarser intervals (nesting)
            for b0, kk in [(b, k) for k in (60, 15, 1) if k >= kD for b in range(s - s % k, e + 1, k)]:
                t0, t1 = max(b0, s), min(b0 + kk - 1, e)
                # minutes of a monitor block outside the component are observed, so the clipped part
                # is known exactly from the block total; blocks that touch real data gaps are skipped
                if t1 < t0 or not netok[t0:t1 + 1].all():
                    continue
                E = net[t0:t1 + 1].sum() / 60
                tol = 0.01 * np.abs(net[t0:t1 + 1]).sum() / 60 + 1.0
                band.append((t0 - s, t1 - s, E - tol, E + tol))
        env = com._env(sl, ARCH_ENV_LEVEL, e - s + 1)
        args = (I[sl], X[sl], com.unk[sl], env[0], env[1], env[2], anchors)
        lo = tf.sharing_interval(*args, sense=1, time_limit=TL, Gmin=env[3], net_band=band)
        hi = tf.sharing_interval(*args, sense=-1, time_limit=TL, Gmin=env[3], net_band=band)
        valid &= bool(lo.get("bound_valid") and hi.get("bound_valid"))
        out.append((s, e, lo["value"], hi["value"], lo["status"], hi["status"]))
    return out, valid


def run_arch(args):
    name, d0, d1, target, r, pat, seed = args
    rng = np.random.default_rng(seed)
    ds, fr, un = slice_data(name, d0, d1)
    inj = patterns(fr, un, target, r, pat, rng)
    if inj is None:
        return None
    hs = list(fr)
    real_unk = np.column_stack([un[h] for h in hs])
    truthP = np.column_stack([np.where(un[h], np.nan, fr[h]["P"].values) for h in hs]).astype(float)
    inj_any = np.column_stack([inj[h] for h in hs]).any(1)
    un2 = {h: un[h] | inj[h] for h in hs}
    com = build_com(ds, fr, un2)
    com.set_tier(ARCH_TIER)
    rows = []
    # base widths inside the same spans (real gaps only, boundary counters, same tier); the components of
    # the real gaps are nested in those of the injected data, so every base component lies inside a span
    com_b = build_com(ds, fr, un)
    com_b.set_tier(ARCH_TIER)
    span_mask = np.zeros(len(inj_any), bool)
    for s, e in com.components():
        if inj_any[s:e + 1].any():
            span_mask[s:e + 1] = True
    base, base_valid = interval_arch(com_b, "C", truthP, real_unk, span_mask)
    for arch in ARCH:
        t0 = time.time()
        comps, valid = interval_arch(com, arch, truthP, real_unk, inj_any)
        valid &= base_valid
        spans = [(c[0], c[1]) for c in comps]
        w = sum(c[3] - c[2] for c in comps) - sum(c[3] - c[2] for c in base
                                                 if any(a <= c[0] and c[1] <= b for a, b in spans))
        rows.append(dict(dataset=name, d0=d0, target=target, r=r, pattern=pat, seed=seed, arch=arch,
                         added_width=w, radius=w / 2, bounds_valid=valid, n_comp=len(comps),
                         statuses=";".join(sorted({c[4] for c in comps} | {c[5] for c in comps})),
                         runtime=time.time() - t0))
    return rows


# ----------------------------------------------------------------------------- evidence-dependent settlement
def part_evidence():
    """Per-period conservative certification from the logged month components (statistical and device tiers)."""
    rec = pd.read_pickle(DATA / "adihome_recon.pkl")
    from s02_reconstruct_adihome import build
    com, _ = build()
    unk = com.unk
    I = np.clip(np.nan_to_num(com.P), 0, None); X = np.clip(-np.nan_to_num(com.P), 0, None)
    S0, D0 = X.sum(1), I.sum(1)
    Pt = rec["P_trace"]
    Sp, Dp = np.clip(-Pt, 0, None).sum(1), np.clip(Pt, 0, None).sum(1)
    T = len(S0); nd = T // 1440
    out = {}
    for tier in ("data", "phys", "hard"):
        log = pd.read_csv(RES / f"solver_log_month_{tier}.csv")
        # settlement periods: days, merged where any logged component crosses midnight
        day_of = np.arange(T) // 1440
        parent = list(range(nd))

        def find(a):
            while parent[a] != a:
                a = parent[a]
            return a
        for s, e in zip(log.s, log.e):
            a, b = find(int(day_of[int(s)])), find(int(day_of[int(e)]))
            for d in range(int(day_of[int(s)]), int(day_of[int(e)]) + 1):
                parent[find(d)] = a
        per = np.array([find(int(d)) for d in day_of])
        pids = sorted(set(per))
        rows = []
        for p in pids:
            m = per == p
            t0, t1 = int(np.where(m)[0][0]), int(np.where(m)[0][-1])
            known = m & ~unk.any(1)
            qk = float(np.minimum(S0[known], D0[known]).sum() / 60e3)
            q = log[(log.kind == "Q") & (log.s >= t0) & (log.e <= t1)]
            Qm = qk + float(q.lo_value.sum())
            Qp = qk + float(q.hi_value.sum())
            r = {"period": int(p), "start_day": int(day_of[t0]) + 1, "days": int((t1 - t0 + 1) / 1440),
                 "unknown_minutes": int(unk[m].any(1).sum()), "Q_minus": Qm, "Q_plus": Qp,
                 "Q1_point": float(np.minimum(Sp[m], Dp[m]).sum() / 60e3)}
            for b in (5, 15, 30, 60):
                nB = (t1 - t0 + 1) // b
                Sb = S0[t0:t1 + 1].reshape(nB, b); Db = D0[t0:t1 + 1].reshape(nB, b)
                bunk = unk[t0:t1 + 1].any(1).reshape(nB, b).any(1)
                fixed = float((np.minimum(Sb.sum(1), Db.sum(1)) - np.minimum(Sb, Db).sum(1))[~bunk].sum() / 60e3)
                qdk = float(np.minimum(Sb.sum(1), Db.sum(1))[~bunk].sum() / 60e3)
                c = log[(log.kind == f"B{b}") & (log.s >= t0) & (log.e <= t1)]
                Bp = min(fixed + float(c.hi_value.sum()), qdk + float(c.qd_value.sum()) - Qm)
                Bm = fixed + float(c.lo_value.clip(lower=0).sum())
                Spb = Sp[t0:t1 + 1].reshape(nB, b).sum(1); Dpb = Dp[t0:t1 + 1].reshape(nB, b).sum(1)
                r[f"B{b}"] = [Bm, Bp]
                r[f"TSBbar{b}"] = Bp / (Qm + Bp) if Qm + Bp > 0 else 0.0
                r[f"Qpoint{b}"] = float(np.minimum(Spb, Dpb).sum() / 60e3)
            rows.append(r)
        pol = {}
        for eps in EPS:
            choice = []
            for r in rows:
                dstar = 1
                for b in (5, 15, 30, 60):      # the conservative TSB is non-decreasing in nested Delta
                    if r[f"TSBbar{b}"] <= eps:
                        dstar = b
                    else:
                        break
                choice.append(dstar)
            pol[str(eps)] = choice
        fixed_cmp = {}
        for b in (5, 15, 30, 60):
            fixed_cmp[str(b)] = {
                "excess_point_kWh": float(sum(r[f"Qpoint{b}"] - r["Q1_point"] for r in rows)),
                "worst_excess_kWh": float(sum(r[f"B{b}"][1] for r in rows)),
                "proven_excess_kWh": float(sum(r[f"B{b}"][0] for r in rows)),
                "records_per_meter": int(T // b),
                "uncertified_periods": {str(eps): int(sum(r[f"TSBbar{b}"] > eps for r in rows)) for eps in EPS}}
        evid = {}
        for eps in EPS:
            ch = pol[str(eps)]
            ex = wex = pex = 0.0; recs = 0
            for r, b in zip(rows, ch):
                recs += r["days"] * 1440 // b
                if b == 1:
                    continue
                ex += r[f"Qpoint{b}"] - r["Q1_point"]; wex += r[f"B{b}"][1]; pex += r[f"B{b}"][0]
            evid[str(eps)] = {"choice": ch, "excess_point_kWh": ex, "worst_excess_kWh": wex, "proven_excess_kWh": pex,
                              "records_per_meter": int(recs), "periods_at_1min": int(sum(b == 1 for b in ch)),
                              "settled_point_kWh": float(sum((r[f"Qpoint{b}"] if b > 1 else r["Q1_point"]) for r, b in zip(rows, ch)))}
        out[tier] = {"periods": rows, "fixed": fixed_cmp, "evidence": evid,
                     "Q1_point": float(sum(r["Q1_point"] for r in rows))}
        print("evidence", tier, len(rows), "periods", {e: evid[e]["choice"] for e in evid}, flush=True)
    return out


# ----------------------------------------------------------------------------- summaries
def _state(lo_tsb, hi_tsb, eps):
    if hi_tsb <= eps:
        return "certified"
    if lo_tsb > eps:
        return "proven_violation"
    return "undecided"


def part_summary():
    from scipy import stats
    raw = pd.read_pickle(RES / "e20_position_raw.pkl")
    rows = []
    for x in raw:
        for tier, r in x["res"].items():
            row = {k: x[k] for k in ("dataset", "d0", "target", "r", "pattern", "n_houses", "missing_records",
                                     "missing_minutes", "Q1_ref", "TSB60_ref")}
            row.update(tier=tier, W_add=r["W_add"], R_add=r["W_add"] / 2, Q_minus=r["Q_minus"], Q_plus=r["Q_plus"],
                       bounds_valid=r.get("bounds_valid", True), statuses=";".join(r.get("statuses", [])),
                       relax_Q=r.get("relax_Q", 0), relax_B=r.get("relax_B", 0))
            if "B60" in r:
                Bm, Bp = r["B60"]
                row.update(B60_minus=Bm, B60_plus=Bp, TSB60_hi=Bp / (r["Q_minus"] + Bp),
                           TSB60_lo=Bm / (r["Q_plus"] + Bm) if r["Q_plus"] + Bm > 0 else 0.0)
            rows.append(row)
    d = pd.DataFrame(rows)
    base = d[d.pattern == "base"].set_index(["dataset", "d0", "tier"])
    for col in ("Q_minus", "Q_plus"):
        d[col + "_base"] = [base.loc[(a, b, t), col] for a, b, t in zip(d.dataset, d.d0, d.tier)]
    d["W_rel"] = d.W_add / d.Q1_ref
    d.to_csv(RES / "e20_position.csv", index=False)
    e_all = d[d.pattern != "base"]
    out = {"n_runs": int(len(e_all)), "all_bounds_valid": bool(e_all.bounds_valid.all())}
    single = ["M1", "M2", "M3", "M4", "M5"]
    for tier in TIERS:
        ta = e_all[e_all.tier == tier]
        o = {"relaxed_share_Q": {p: float((g.relax_Q > 0).mean()) for p, g in ta.groupby("pattern")},
             "relaxed_share_Q_by_r": {str(r): float((g.relax_Q > 0).mean()) for r, g in ta.groupby("r")},
             "relaxed_share_Q_by_dataset": {k: float((g.relax_Q > 0).mean()) for k, g in ta.groupby("dataset")},
             "n_runs": int(len(ta)), "n_unrelaxed": int(((ta.relax_Q == 0) & ta.bounds_valid).sum())}
        # widths and tests on the runs whose evidence was consistent with the tier as specified
        t = ta[(ta.relax_Q == 0) & ta.bounds_valid]
        # medians of the relative added width by pattern and ratio
        o["median_W_rel"] = {p: {str(r): float(g.W_rel.median()) for r, g in t[t.pattern == p].groupby("r")}
                             for p in PATTERNS}
        o["median_W_add"] = {p: {str(r): float(g.W_add.median()) for r, g in t[t.pattern == p].groupby("r")}
                             for p in PATTERNS}
        # Friedman test across the single-meter patterns, blocks = slice x ratio
        piv = t[t.pattern.isin(single)].pivot_table(index=["dataset", "d0", "r"], columns="pattern", values="W_add")
        piv = piv.dropna()
        if len(piv) > 2:
            fr = stats.friedmanchisquare(*[piv[p] for p in single])
            o["friedman_single"] = {"chi2": float(fr.statistic), "p": float(fr.pvalue), "blocks": int(len(piv))}
            o["ratio_to_M1"] = {p: float(np.nanmedian(piv[p] / piv["M1"].where(piv["M1"] > 0))) for p in single}
            # spread across patterns at equal ratio versus spread across ratios for the same pattern
            o["max_over_min_pattern_at_equal_r"] = float(np.nanmedian(piv.max(1) / piv.min(1).clip(lower=1e-9)))
            rr = t[t.pattern.isin(single)].pivot_table(index=["dataset", "d0", "pattern"], columns="r", values="W_add")
            o["W_30_over_W_1_same_pattern"] = float(np.nanmedian(rr[0.30] / rr[0.01].clip(lower=1e-9)))
            o["W_30_over_W_1_pairs"] = int((rr[0.30] / rr[0.01]).notna().sum())
            # variance decomposition of log width: pattern vs ratio (two-way, blocks as slices)
            lt = t[t.pattern.isin(single)].copy(); lt["lw"] = np.log(lt.W_add.clip(lower=1e-6))
            gm = lt.lw.mean()
            ss_tot = float(((lt.lw - gm) ** 2).sum())
            ss_p = float(lt.groupby("pattern").lw.transform("mean").sub(gm).pow(2).sum())
            ss_r = float(lt.groupby("r").lw.transform("mean").sub(gm).pow(2).sum())
            ss_s = float(lt.groupby(["dataset", "d0"]).lw.transform("mean").sub(gm).pow(2).sum())
            o["variance_share_log_width"] = {"pattern": ss_p / ss_tot, "ratio": ss_r / ss_tot, "slice": ss_s / ss_tot}
        p6 = t[t.pattern.isin(["M6a", "M6b"])].pivot_table(index=["dataset", "d0", "r"], columns="pattern", values="W_add").dropna()
        if len(p6) > 5:
            w = stats.wilcoxon(p6["M6b"], p6["M6a"])
            o["joint_vs_independent"] = {"median_ratio": float(np.median(p6["M6b"] / p6["M6a"].clip(lower=1e-9))),
                                         "share_joint_wider": float((p6["M6b"] > p6["M6a"]).mean()),
                                         "wilcoxon_p": float(w.pvalue), "pairs": int(len(p6))}
        # decision map at Delta = 60 min
        dm = {}
        t = t[t.relax_B == 0]
        o["n_decision_runs"] = int(len(t))
        for eps in EPS:
            st = [_state(a, b, eps) for a, b in zip(t.TSB60_lo, t.TSB60_hi)]
            tt = t.assign(state=st)
            dm[str(eps)] = {p: {str(r): g.state.value_counts().to_dict() for r, g in tt[tt.pattern == p].groupby("r")}
                            for p in PATTERNS}
            dm[str(eps) + "_by_dataset"] = {ds: g.state.value_counts().to_dict() for ds, g in tt.groupby("dataset")}
            truth_ok = (t.TSB60_ref <= eps)
            dm[str(eps) + "_certified_but_truth_violates"] = int(((np.array(st) == "certified") & ~truth_ok.values).sum())
        o["decision_map_60"] = dm
        o["by_dataset_median_W_rel"] = {ds: float(g.W_rel.median()) for ds, g in t.groupby("dataset")}
        out[tier] = o
    # E21 architectures
    a0 = pd.read_csv(RES / "e21_architecture.csv")
    a0["key"] = a0.dataset + "_" + a0.d0.astype(str) + "_" + a0.r.astype(str) + "_" + a0.pattern
    # complete cases: every architecture of a configuration gave valid bounds
    ok = a0.groupby("key").bounds_valid.transform("all") & (a0.groupby("key").arch.transform("nunique") == len(ARCH))
    a = a0[ok].copy()
    arch = {"tier": ARCH_TIER, "all_bounds_valid": bool(a0.bounds_valid.all()), "n": int(len(a0)),
            "n_valid": int(a0.bounds_valid.sum()), "n_configs": int(a0.key.nunique()),
            "n_complete_configs": int(a.key.nunique()),
            "invalid_by_arch": {k: int((~g.bounds_valid).sum()) for k, g in a0.groupby("arch")},
            "time_limit_share": float(a0.statuses.fillna("").str.contains("Time limit").mean())}
    # pairwise matched analysis: every configuration in which both the architecture and the baseline
    # gave valid bounds (no complete-case restriction)
    pv_all = a0[a0.bounds_valid].pivot_table(index="key", columns="arch", values="added_width")
    arch["pairwise_vs_baseline"] = {
        k: {"n": int((pv_all[k].notna() & pv_all["C"].notna()).sum()),
            "median_share": float(np.nanmedian((pv_all[k] / pv_all["C"].clip(lower=1e-9))[pv_all["C"].notna()]))}
        for k in pv_all if k in ARCH}
    # reason of an invalid row: its own programme infeasible (evidence inconsistent with the set), or its own
    # bounds valid but the baseline (boundary counters on the real gaps) infeasible, so that the added width
    # relative to the baseline is undefined; anything else would be a numerical validation failure
    c_bad = a0[a0.arch == "C"].set_index("key").statuses.fillna("").str.contains("Infeasible")

    def _reason(row):
        if row.bounds_valid:
            return ""
        if "Infeasible" in str(row.statuses):
            return "infeasible"
        if c_bad.get(row.key, False):
            return "baseline infeasible"
        return "numerical"
    a0["invalid_reason"] = a0.apply(_reason, axis=1)
    arch["invalid_reasons"] = {k: int(v) for k, v in a0[~a0.bounds_valid].invalid_reason.value_counts().items()}
    a0.drop(columns="key").to_csv(RES / "e21_architecture.csv", index=False)
    arch["configs_table"] = [
        {"key": k, "dataset": g.dataset.iloc[0], "r": float(g.r.iloc[0]), "pattern": g.pattern.iloc[0],
         "complete": bool(ok[g.index].all()),
         "invalid": ";".join(f"{x}:{s}" for x, s, v in zip(g.arch, g.invalid_reason, g.bounds_valid) if not v),
         "time_limited": ";".join(x for x, s in zip(g.arch, g.statuses.fillna("")) if "Time limit" in s)}
        for k, g in a0.groupby("key")]
    # matched comparison: configurations in which the baseline, 15-min totals and the 1-min monitor are all valid
    mt = pv_all[["C", "A15", "D1"]].dropna()
    arch["matched_C_A15_D1"] = {"n": int(len(mt)),
                                "A15": float(np.median(mt.A15 / mt.C.clip(lower=1e-9))),
                                "D1": float(np.median(mt.D1 / mt.C.clip(lower=1e-9))),
                                "D1_below_A15": int((mt.D1 < mt.A15).sum())}
    piv = a.pivot_table(index="key", columns="arch", values="added_width")
    arch["median_width"] = {k: float(v) for k, v in piv.median().items()}
    arch["median_share_of_baseline"] = {k: float(np.median(piv[k] / piv["C"].clip(lower=1e-9))) for k in piv}
    for pat in ("M2", "M6b"):
        sub = a[a.pattern == pat].pivot_table(index="key", columns="arch", values="added_width")
        arch[f"median_share_of_baseline_{pat}"] = {k: float(np.median(sub[k] / sub["C"].clip(lower=1e-9))) for k in sub}
    arch["by_dataset_share"] = {ds: {k: float(np.median(g.pivot_table(index='key', columns='arch', values='added_width')[k]
                                                         / g.pivot_table(index='key', columns='arch', values='added_width')['C'].clip(lower=1e-9)))
                                     for k in ARCH} for ds, g in a.groupby("dataset")}
    # cross-dataset minimax radius of the gap-injection windows (E4-E6 intervals of s04)
    fi = pd.read_csv(RES / "fault_injection.csv")
    iv = fi[fi.method.str.startswith("interval_") & (fi.tag == "block")].copy()
    iv["radius_Wh"] = (iv.Q_hi - iv.Q_lo) / 2 * 1000
    iv["radius_per_min_Wh"] = iv.radius_Wh / iv.length
    cross = {}
    for (ds, m), g in iv.groupby(["dataset", "method"]):
        cross[f"{ds}_{m.split('_')[1]}"] = {str(L): {"median_radius_Wh": float(gg.radius_Wh.median()),
                                                      "median_radius_rel_Q": float(((gg.Q_hi - gg.Q_lo) / 2 / gg.Q_true.where(gg.Q_true > 0)).median())}
                                            for L, gg in g.groupby("length")}
    out["E21_architecture"] = arch
    out["cross_dataset_radius"] = cross
    merge_save("E20_E21_summary", out)
    print(json.dumps({k: out[k] for k in ("n_runs", "all_bounds_valid")}, indent=1))


def part_robust_summary(tier="phys", reps=2000):
    """Paired M3/M1 ratio over seeds (target meter and placement) with a cluster bootstrap over slices."""
    raw = [x for x in pd.read_pickle(RES / "e20_position_raw.pkl") if x["pattern"] in ("M1", "M3")
           and x["r"] in (0.05, 0.10, 0.20)]
    rp = RES / "e20_robust_raw.pkl"
    raw += pd.read_pickle(rp) if rp.exists() else []
    rows = []
    for x in raw:
        r = x["res"][tier]
        ok = r.get("relax_Q", 0) == 0 and r.get("bounds_valid", True)
        rows.append(dict(dataset=x["dataset"], d0=x["d0"], seed=x["seed"] // 1000, r=x["r"], pattern=x["pattern"],
                         W=r["W_add"] if ok else np.nan))
    d = pd.DataFrame(rows)
    pv = d.pivot_table(index=["dataset", "d0", "seed", "r"], columns="pattern", values="W").dropna()
    pv = pv[pv.M1 > 1e-6]
    pv["ratio"] = pv.M3 / pv.M1
    rng = np.random.default_rng(20261229)
    sl = pv.reset_index().groupby(["dataset", "d0"])
    groups = [g.ratio.values for _, g in sl]
    boots = [np.median(np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]))
             for _ in range(reps)]
    out = {"tier": tier, "pairs": int(len(pv)), "slices": len(groups), "seeds": int(pv.reset_index().seed.nunique()),
           "median_ratio": float(pv.ratio.median()), "ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
           "share_M3_wider": float((pv.ratio > 1).mean()),
           "by_dataset": {k: {"pairs": int(len(g)), "median_ratio": float(g.ratio.median()),
                              "share_M3_wider": float((g.ratio > 1).mean())}
                          for k, g in pv.reset_index().groupby("dataset")},
           "by_r": {str(k): {"pairs": int(len(g)), "median_ratio": float(g.ratio.median())}
                    for k, g in pv.reset_index().groupby("r")}}
    merge_save("E20_robust", out)
    print(out)


# ----------------------------------------------------------------------------- driver
def tasks_position(seeds=(1,)):
    tk = []
    for name, d0, d1 in slice_specs():
        ds = get_ds(name)
        targets = ds["targets"]
        k0 = 0
        for seed in seeds:
            tg = targets[(d0 // 7 + seed + k0) % len(targets)]
            tk.append((name, d0, d1, tg, 0.0, "base", 0))
            for r in RATIOS:
                for pat in PATTERNS:
                    tk.append((name, d0, d1, tg, r, pat, 1000 * seed + int(100 * r)))
    return list(dict.fromkeys(tk))


def tasks_arch():
    tk = []
    for name, d0, d1 in slice_specs():
        tg = get_ds(name)["targets"][0]
        for r in (0.10, 0.30):
            for pat in ("M2", "M6b"):
                tk.append((name, d0, d1, tg, r, pat, 7000 + int(100 * r)))
    return tk


def _base_task(spec):
    base_run(*spec)
    print("  base", spec, flush=True)


def merge_save(key, val):
    try:
        cur = json.load(open(OUTJ, encoding="utf-8"))
    except FileNotFoundError:
        cur = {}
    cur[key] = val
    save_json(cur, OUTJ.name)


def main(parts, workers=14):
    if "evidence" in parts:
        merge_save("E22_evidence", part_evidence())
    if "position" in parts or "architecture" in parts:
        with Pool(workers) as pool:          # base runs (real gaps only), one per slice, cached on disk
            list(pool.imap_unordered(_base_task, slice_specs()))
        print("base runs done", flush=True)
    if "position" in parts:
        tk = tasks_position()
        rows = []
        raw = RES / "e20_position_raw.pkl"
        if raw.exists():                     # resume: keep finished tasks
            rows = pd.read_pickle(raw)
            done = {(x["dataset"], x["d0"], x["target"], x["r"], x["pattern"], x["seed"]) for x in rows}
            tk = [t for t in tk if (t[0], t[1], t[3], t[4], t[5], t[6]) not in done]
        print("position tasks", len(tk), "remaining", flush=True)
        with Pool(workers) as pool:
            for i, r in enumerate(pool.imap_unordered(run_position, tk)):
                if r is not None:
                    rows.append(r)
                if i % 20 == 0:
                    print("  position", i, "/", len(tk), flush=True)
                    pd.to_pickle(rows, RES / "e20_position_raw.pkl")
        pd.to_pickle(rows, RES / "e20_position_raw.pkl")
    if "robust" in parts:
        # E20 robustness: five further seeds (each with a different target meter) for M1 and M3 at
        # r = 5, 10 and 20%; seed 1 is the main run
        tk = [t for t in tasks_position(seeds=ROBUST_SEEDS)
              if t[5] in ("M1", "M3") and t[4] in (0.05, 0.10, 0.20)]
        raw = RES / "e20_robust_raw.pkl"
        rows = pd.read_pickle(raw) if raw.exists() else []
        done = {(x["dataset"], x["d0"], x["target"], x["r"], x["pattern"], x["seed"]) for x in rows}
        tk = [t for t in tk if (t[0], t[1], t[3], t[4], t[5], t[6]) not in done]
        print("robust tasks", len(tk), "remaining", flush=True)
        with Pool(workers) as pool:
            for i, r in enumerate(pool.imap_unordered(run_position, tk)):
                if r is not None:
                    rows.append(r)
                if i % 10 == 0:
                    print("  robust", i, "/", len(tk), flush=True)
                    pd.to_pickle(rows, raw)
        pd.to_pickle(rows, raw)
    if "architecture" in parts:
        tk = tasks_arch()
        rows = []
        out_csv = RES / "e21_architecture.csv"
        if out_csv.exists():                 # resume: keep finished configurations
            old = pd.read_csv(out_csv)
            rows = old.to_dict("records")
            done = set(zip(old.dataset, old.d0, old.r, old.pattern))
            tk = [t for t in tk if (t[0], t[1], t[4], t[5]) not in done]
        print("architecture tasks", len(tk), "remaining", flush=True)
        with Pool(workers) as pool:
            for i, r in enumerate(pool.imap_unordered(run_arch, tk)):
                if r:
                    rows += r
                print("  architecture", i, "/", len(tk), flush=True)
                pd.DataFrame(rows).to_csv(RES / "e21_architecture.csv", index=False)
    if "summary" in parts:
        part_summary()


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--workers=")]
    nw = int(next((a.split("=")[1] for a in sys.argv[1:] if a.startswith("--workers=")), 14))
    main(tuple(args) if args else ("evidence", "position", "architecture", "summary"), workers=nw)
