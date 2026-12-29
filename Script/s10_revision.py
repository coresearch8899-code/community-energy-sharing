"""Step 10 - revision experiments (E14-E17).

E14  sequential heuristic vs joint solution of Eq. (9) (convex relaxation = lower bound on the
     MIQP optimum; sign-pattern polish = feasible upper bound), on all adiHOME gaps and on the
     gap-injection replicates (shared-energy error of both).
E15  trust-tier ladder U_hard > U_emp > U_stat: certified sharing interval of the adiHOME month.
E16  certified temporal aggregation bias [B-, B+] per settlement interval and tier, the certified
     TSB range and the largest settlement interval whose worst-case TSB stays below a tolerance.
E17  value of meter information: width reduction from tiers, counter anchors and a local buffer
     that would have bridged the communication outage.
Also: paired block-bootstrap comparison of the benchmark methods.
Outputs results/revision.json
"""
import sys
import time
import json
import numpy as np
import pandas as pd
from common import RES, save_json
import trace_flex as tf
from s02_reconstruct_adihome import build

BLOCKS = (5, 15, 30, 60)
TIERS = ("hard", "phys", "data")


def q1(P):
    I = np.clip(P, 0, None); X = np.clip(-P, 0, None)
    return tf.sharing(X.sum(1) / 1000, I.sum(1) / 1000, 1)


def qb(P, b):
    I = np.clip(P, 0, None); X = np.clip(-P, 0, None)
    return tf.sharing(X.sum(1) / 1000, I.sum(1) / 1000, b)


def e14_adihome(out):
    com, _ = build()
    com.set_tier("data")
    Pt, Gt, st = com.reconstruct("trace", diagnose=True)
    d = pd.DataFrame(com.diag)
    Pj, Gj, stj = com.reconstruct("joint")
    ok = d.J_lb.notna() & d.seq_feasible
    rel = ((d.J_seq - d.J_lb) / d.J_lb)[ok]
    out["E14_adihome"] = {
        "n_gaps": int(len(d)), "n_compared": int(ok.sum()),
        "rel_gap_median": float(rel.median()), "rel_gap_p90": float(rel.quantile(0.9)),
        "rel_gap_max": float(rel.max()), "share_within_0p1pct": float((rel <= 1e-3).mean()),
        "share_within_1pct": float((rel <= 1e-2).mean()),
        "polish_gap_median": float(((d.J_ub - d.J_lb) / d.J_lb)[ok & d.J_ub.notna()].median()),
        "relax_complementary": int(d.relax_complementary.sum()),
        "seq_infeasible": int((~d.seq_feasible).sum()),
        "seq_anchor_unreachable": int(d.status_seq.str.startswith("anchor").sum()),
        "unreachable_joint_feasible": int((d.status_seq.str.startswith("anchor") & (d.status_joint == "Optimal")).sum()),
        "unreachable_joint_infeasible": int((d.status_seq.str.startswith("anchor") & (d.status_joint != "Optimal")).sum()),
        "Q1_seq_kWh": q1(Pt), "Q1_joint_kWh": q1(Pj), "Q60_seq_kWh": qb(Pt, 60), "Q60_joint_kWh": qb(Pj, 60),
        "weighted_rel_gap": float((d.J_seq - d.J_lb)[ok].sum() / d.J_lb[ok].sum()),
    }
    print("E14", out["E14_adihome"], flush=True)


def e15_e17(out, time_limit=120):
    com, _ = build()
    com.set_tier("data")
    P, G, _ = com.reconstruct("trace")
    pointB = {b: qb(P, b) - q1(P) for b in BLOCKS}
    res = {"point": {"Q1": q1(P), **{f"B{b}": pointB[b] for b in BLOCKS}, **{f"Q{b}": qb(P, b) for b in BLOCKS}}}
    for tier in TIERS:
        t = time.time()
        com.set_tier(tier)
        iv = com.interval(time_limit=time_limit)
        r = {"Q_minus": iv["Q_minus"], "Q_plus": iv["Q_plus"], "Q_known": iv["Q_known"],
             "relaxed_components": int(sum(c[7] > 0 for c in iv["components"])),
             "max_mip_gap": float(max(c[6] for c in iv["components"]))}
        comp = pd.DataFrame(iv["components"], columns=["s", "e", "lo", "hi", "st_lo", "st_hi", "gap", "relax"])
        comp["w"] = comp.hi - comp.lo
        big = comp.loc[comp.w.idxmax()]
        r["largest_component"] = {"s": int(big.s), "e": int(big.e), "width": float(big.w)}
        print(tier, "interval", round(r["Q_minus"], 3), round(r["Q_plus"], 3), round(time.time() - t), "s", flush=True)
        for b in BLOCKS:
            bi = com.bias_interval(b, time_limit=time_limit)
            # B+ = min(direct MILP bound, max Q_Delta - min Q_1): both are valid upper bounds
            bplus = min(bi["B_plus_milp"], bi["QD_plus"] - r["Q_minus"])
            r[f"B{b}"] = [bi["B_minus"], bplus, bi["B_known"]]
            r[f"B{b}_detail"] = {"B_plus_milp": bi["B_plus_milp"], "QD_plus": bi["QD_plus"]}
            r[f"B{b}_maxgap"] = float(max([max(c[6], c[7]) for c in bi["components"]] + [0]))
            print(tier, b, [round(x, 3) for x in r[f"B{b}"]], r[f"B{b}_detail"], round(time.time() - t), "s", flush=True)
        res[tier] = r
        save_json({**out, "E15_E16": res}, "revision.json")
    # E17 value of meter information (statistical tier)
    com.set_tier("data")
    cnt = {k: v.copy() for k, v in com.cnt.items()}
    for k in com.cnt:
        com.cnt[k][:] = np.nan
    iv0 = com.interval(time_limit=time_limit)
    com.cnt = cnt
    voi = {"no_counters": [iv0["Q_minus"], iv0["Q_plus"]],
           "buffer_outage_width_kWh": res["data"]["largest_component"]["width"],
           "buffer_outage_minutes": res["data"]["largest_component"]["e"] - res["data"]["largest_component"]["s"] + 1}
    res["E17"] = voi
    print("E17", voi, flush=True)
    out["E15_E16"] = res


def window_cert(out, days=17, time_limit=120):
    """E16 on 1-17 September (before the joint outage of adiHOME 2 and 4): certified interval and
    bias per tier on the sub-record, and the certified settlement interval."""
    import copy
    com, _ = build()
    T = days * 1440
    sub = copy.copy(com); sub.T = T
    for a in ("P", "G", "L", "unk", "Gmax", "Gmin", "Lmin", "Lmax", "Gmax_phys", "Gmax_hard", "Lmax_hard"):
        setattr(sub, a, getattr(com, a)[:T].copy())
    sub.cnt = {k: v[:T] for k, v in com.cnt.items()}; sub.idx = com.idx[:T]; sub.shape = com.shape[:T]
    sub.set_tier("data")
    P, _, _ = sub.reconstruct("trace")
    res = {"days": days, "point": {"Q1": q1(P), **{f"B{b}": qb(P, b) - q1(P) for b in BLOCKS},
                                   **{f"Q{b}": qb(P, b) for b in BLOCKS}}}
    for tier in TIERS:
        sub.set_tier(tier)
        iv = sub.interval(time_limit=time_limit)
        r = {"Q_minus": iv["Q_minus"], "Q_plus": iv["Q_plus"]}
        for b in BLOCKS:
            bi = sub.bias_interval(b, time_limit=time_limit)
            r[f"B{b}"] = [bi["B_minus"], min(bi["B_plus_milp"], bi["QD_plus"] - r["Q_minus"]), bi["B_known"]]
        res[tier] = r
        print("window", tier, {k: (np.round(v, 3) if not isinstance(v, dict) else v) for k, v in r.items()}, flush=True)
    res["choice"] = settlement_choice(res)
    out["E16_window"] = res


def tighten_nested(res):
    """Theorem 1 with min(a+b, c+d) >= min(a, c) + min(b, d): Q_D is non-decreasing over nested
    settlement partitions (5 | 15 | 30 | 60 min) on every trajectory, so B+_D <= B+_D' and
    B-_D' >= B-_D for D | D'. Bounds from time-limited MILPs are tightened accordingly."""
    for tier in TIERS:
        r = res[tier]
        for b in BLOCKS:
            r.setdefault(f"B{b}_raw", list(r[f"B{b}"]))
        for i, b in enumerate(BLOCKS):
            raw = r[f"B{b}_raw"]
            hi = min(r[f"B{c}_raw"][1] for c in BLOCKS[i:])
            lo = max(max(r[f"B{c}_raw"][0] for c in BLOCKS[:i + 1]), 0.0)
            r[f"B{b}"] = [lo, hi] + list(raw[2:])
    return res


def post(out, win):
    """Apply the nested-partition tightening to the full-month and window results and recompute the choice."""
    tighten_nested(out["E15_E16"]); out["E16_choice"] = settlement_choice(out["E15_E16"])
    w = win["E16_window"]; tighten_nested(w); w["choice"] = settlement_choice(w)


def settlement_choice(res, eps=(0.05, 0.10, 0.20)):
    """Largest interval whose worst-case TSB <= eps: TSB_sup = B+ / (Q1- + B+)."""
    out = {}
    for tier in TIERS:
        r = res[tier]
        sup = {b: r[f"B{b}"][1] / (r["Q_minus"] + r[f"B{b}"][1]) for b in BLOCKS}
        inf = {b: max(r[f"B{b}"][0], 0) / (r["Q_plus"] + max(r[f"B{b}"][0], 0)) for b in BLOCKS}
        ch = {}
        for e in eps:
            ok = [b for b in BLOCKS if sup[b] <= e]
            ch[str(e)] = max(ok) if ok else 1
        out[tier] = {"TSB_sup": sup, "TSB_inf": inf, "choice": ch}
    pt = res["point"]
    out["point"] = {"TSB": {b: pt[f"B{b}"] / pt[f"Q{b}"] for b in BLOCKS}}
    return out


def e14_benchmark(out):
    """Replay the block replicates of s04 (same seeds) with reconstruction only: two-stage vs joint."""
    import s04_fault_injection as s4
    from pipeline import Community, clear_sky_shape, solar_elevation
    rows = []
    t0 = time.time()
    for ds in (s4.ds_adihome(), s4.ds_opsd(), s4.ds_pecan()):
        for L in s4.LENGTHS:
            if ds["name"] == "Pecan" and L > 240:
                continue
            for r in range(s4.REPS):
                tg = ds["targets"][r % len(ds["targets"])]
                s = s4.sample_start(ds, tg, L)
                if s is None:
                    continue
                T = len(next(iter(ds["frames"].values())))
                d_s = max(0, (s // 1440 - 3) * 1440); d_e = min(T, (s // 1440 + 4) * 1440)
                fr, un = s4.window_frames(ds, d_s, d_e)
                idx = fr[tg].index
                inj = np.zeros(len(idx), bool); inj[s - d_s: s - d_s + L] = True
                inj &= ~un[tg]
                truthP = fr[tg]["P"].values.copy()
                un2 = dict(un); un2[tg] = un[tg] | inj
                com = Community(fr, un2, clear_sky_shape(idx, ds["lat"], ds["lon"], ds["tz"]), quantum=ds["q"],
                                elev=solar_elevation(idx, ds["lat"], ds["lon"], ds["tz"]))
                j = com.h.index(tg)
                com.set_tier("data")
                Ps, _, _ = com.reconstruct("trace", diagnose=True)
                dg = pd.DataFrame(com.diag)
                Pj, _, _ = com.reconstruct("joint")
                Iall = np.clip(np.nan_to_num(com.P), 0, None); Xall = np.clip(-np.nan_to_num(com.P), 0, None)
                win = np.where(inj)[0]; w0, w1 = win.min(), win.max()
                oI = np.delete(Iall, j, axis=1)[w0:w1 + 1].sum(1); oX = np.delete(Xall, j, axis=1)[w0:w1 + 1].sum(1)
                Qw = lambda P_: float(np.minimum(oX + np.clip(-P_[w0:w1 + 1], 0, None),
                                                 oI + np.clip(P_[w0:w1 + 1], 0, None)).sum() / 60e3)
                Qt = Qw(truthP)
                tgt = dg[(dg.house == tg) & (dg.s <= w1) & (dg.e >= w0)]
                rows.append(dict(dataset=ds["name"], target=tg, length=int(inj.sum()), Q_true=Qt,
                                 err_seq=Qw(Ps[:, j]) - Qt, err_joint=Qw(Pj[:, j]) - Qt,
                                 mae_seq=float(np.mean(np.abs(Ps[inj, j] - truthP[inj]))),
                                 mae_joint=float(np.mean(np.abs(Pj[inj, j] - truthP[inj]))),
                                 J_seq=float(tgt.J_seq.sum()), J_lb=float(tgt.J_lb.sum())))
            print("  ", ds["name"], L, round(time.time() - t0), "s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(RES / "joint_vs_seq_benchmark.csv", index=False)
    lg = df[df.length >= 120]
    out["E14_benchmark"] = {
        "n": int(len(df)),
        "mean_absQ_seq_Wh_long": float(lg.err_seq.abs().mean() * 1000),
        "mean_absQ_joint_Wh_long": float(lg.err_joint.abs().mean() * 1000),
        "mean_absQ_seq_Wh_all": float(df.err_seq.abs().mean() * 1000),
        "mean_absQ_joint_Wh_all": float(df.err_joint.abs().mean() * 1000),
        "mae_seq_W": float(df.mae_seq.mean()), "mae_joint_W": float(df.mae_joint.mean()),
        "boot_long_joint_minus_seq_Wh": paired_boot(lg.err_joint.abs().values * 1000, lg.err_seq.abs().values * 1000,
                                                     lg.dataset.values),
    }
    print("E14 benchmark", out["E14_benchmark"], flush=True)


def paired_boot(a, b, strata, B=5000, seed=1):
    """Mean of a - b with a stratified paired bootstrap 95% interval and a sign-flip p-value."""
    rng = np.random.default_rng(seed)
    d = np.asarray(a) - np.asarray(b)
    strata = np.asarray(strata)
    groups = [np.where(strata == s)[0] for s in np.unique(strata)]
    bs = np.empty(B)
    for k in range(B):
        idx = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups])
        bs[k] = d[idx].mean()
    flips = np.array([(d * rng.choice([-1, 1], len(d))).mean() for _ in range(B)])
    p = float((np.abs(flips) >= abs(d.mean())).mean())
    return {"mean": float(d.mean()), "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "p": p,
            "n": int(len(d))}


def bench_stats(out):
    fi = pd.read_csv(RES / "fault_injection.csv")
    blk = fi[(fi.tag == "block") & fi.method.isin(["LI", "KS", "XGB", "EB", "TRACE"])].copy()
    blk["aQ"] = blk.Q_err.abs() * 1000
    # replicate key: same dataset/target/length/order within method
    blk["rep"] = blk.groupby(["dataset", "method"]).cumcount()
    wide = blk.pivot_table(index=["dataset", "rep"], columns="method", values="aQ").reset_index()
    lenmap = blk[blk.method == "TRACE"].set_index(["dataset", "rep"]).length
    wide["length"] = lenmap.reindex(pd.MultiIndex.from_frame(wide[["dataset", "rep"]])).values
    lg = wide[wide.length >= 120].dropna()
    st = {}
    for m in ("EB", "LI", "KS", "XGB"):
        st[m] = paired_boot(lg["TRACE"].values, lg[m].values, lg.dataset.values)
        st[m]["by_dataset"] = {d: paired_boot(g["TRACE"].values, g[m].values, g.dataset.values, B=2000)
                               for d, g in lg.groupby("dataset")}
    out["bench_stats_long"] = st
    print("bench stats", json.dumps({k: (v["mean"], v["ci"], v["p"]) for k, v in st.items()}), flush=True)


def identity_check(out, n=200, seed=3):
    """Exact curtailment-loss identity under random export curtailment that may exceed the
    community surplus: each exporting house curtails a random share of its own export."""
    r = pd.read_pickle(RES.parent / "data" / "adihome_recon.pkl")
    P = r["P_trace"]
    rng = np.random.default_rng(seed)
    errs, losses = [], []
    for _ in range(n):
        X = np.clip(-P, 0, None); I = np.clip(P, 0, None)
        u = rng.uniform(0, 1, X.shape) * (rng.uniform(0, 1, (X.shape[0], 1)) < 0.5)
        cx = u * X
        S, D = X.sum(1), I.sum(1); c = cx.sum(1)
        loss = (np.minimum(S, D) - np.minimum(S - c, D)).sum() / 60e3
        pred = np.clip(c - np.clip(S - D, 0, None), 0, None).sum() / 60e3
        errs.append(abs(loss - pred)); losses.append(loss)
    out["curtail_identity"] = {"trials": n, "max_abs_err_kWh": float(max(errs)),
                               "loss_range_kWh": [float(min(losses)), float(max(losses))]}
    print("identity", out["curtail_identity"], flush=True)


def main(parts):
    if "window" in parts:
        o = {}
        window_cert(o); save_json(o, "revision_window.json"); return
    if "post" in parts:
        o = json.load(open(RES / "revision.json", encoding="utf-8"))
        w = json.load(open(RES / "revision_window.json", encoding="utf-8"))
        post(o, w); save_json(o, "revision.json"); save_json(w, "revision_window.json"); return
    if "identity" in parts:
        o = json.load(open(RES / "revision.json", encoding="utf-8")) if (RES / "revision.json").exists() else {}
        identity_check(o); save_json(o, "revision_identity.json"); return
    try:
        out = json.load(open(RES / "revision.json", encoding="utf-8"))
    except FileNotFoundError:
        out = {}
    if "stats" in parts:
        bench_stats(out); save_json(out, "revision.json")
    if "e14" in parts:
        e14_adihome(out); save_json(out, "revision.json")
    if "tiers" in parts:
        e15_e17(out); out["E16_choice"] = settlement_choice(out["E15_E16"]); save_json(out, "revision.json")
    if "bench" in parts:
        e14_benchmark(out); save_json(out, "revision.json")


if __name__ == "__main__":
    main(sys.argv[1:] if len(sys.argv) > 1 else ["stats", "e14", "tiers", "bench"])
