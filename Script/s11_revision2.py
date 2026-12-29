"""Step 11 - second revision experiments.

full     Full-month trust tiers with one relaxation level per component shared by all tiers (so the
         relaxed sets stay nested), solver statistics per component, value of meter information,
         and the joint worst-case TSB test Phi(eps) (E16b) on the ladder of settlement intervals.
window   The same on 1-17 September, with a bracket [R-, R+] of the exact worst-case TSB R* per
         tier and interval (Dinkelbach steps on Phi).
stalesens Sensitivity of the certificate to a 250 Wh staleness allowance for adiHOME 2 and 4 (E19).
anchor   Sensitivity of the certified bias B-_60 to removing the adiHOME 1 generation counter
         (hybrid-inverter channel-definition check).
starts   Exact replicate starts of s04 (same random stream), verified against fault_injection.csv.
bench    Two-stage vs joint on the exact replicates (E14) + day-clustered paired statistics.
coverage Certified coverage of all three tiers on the adiHOME replicates (device tier, key "hard", needs ratings).
Outputs results/revision2.json, results/solver_log_*.csv, results/replicate_starts.csv
"""
import sys
import copy
import time
import json
import numpy as np
import pandas as pd
from common import RES, save_json
import trace_flex as tf
from s02_reconstruct_adihome import build, RATED_W, BATT_W, SERVICE_W
from s10_revision import q1, qb, tighten_nested, settlement_choice

BLOCKS = (5, 15, 30, 60)
ORDER = ("data", "phys", "hard")          # narrowest first: its relaxation levels are imposed on the others
EPS = (0.05, 0.10, 0.20)
OUT = RES / "revision2.json"
# Staleness allowance of a counter refreshed every 10 min, per channel, at the device rating of that
# channel (certification only; the point reconstruction keeps the tighter s02 tolerance, and its
# trajectory lies in the wider set): import at the service limit, export and generation at the inverter rating.
REFRESH_MIN = 10
# Per house (adiHOME 1-4), channel and logging regime, from the empirical lag check of s14:
#  * adiHOME 1 and 3, independent registers with 10-min refresh: device rating x 10 min, applied from
#    the start of the day of the regime change (the first lag beyond 2q occurs 12-27 min before the
#    dated change), i.e. 19 and 21 September 00:00;
#  * adiHOME 2 and 4: counters lag the logged power by at most 77 Wh (s14), so 100 Wh on every
#    channel over the whole month.
LAG_24 = 100.0
STALE_CH = {"I": [SERVICE_W * REFRESH_MIN / 60, LAG_24, SERVICE_W * REFRESH_MIN / 60, LAG_24],
            "X": [RATED_W * REFRESH_MIN / 60, LAG_24, RATED_W * REFRESH_MIN / 60, LAG_24],
            "G": [RATED_W * REFRESH_MIN / 60, LAG_24, RATED_W * REFRESH_MIN / 60, LAG_24]}
STALE_FROM = [pd.Timestamp("2026-09-19 00:00"), None, pd.Timestamp("2026-09-21 00:00"), None]


def cert_setup(com):
    """Certification-only staleness: per-house, per-channel allowance and per-house start index.
    Called after the point reconstruction, which keeps the tighter s02 tolerances."""
    com.stale_ch = STALE_CH
    com.regime_idx = np.array([int(com.idx.searchsorted(t)) if t is not None else 0 for t in STALE_FROM])


def stale_record():
    return {"per_house_Wh": {k: list(v) for k, v in STALE_CH.items()},
            "from": [str(t) if t is not None else "start" for t in STALE_FROM]}


def load():
    try:
        return json.load(open(OUT, encoding="utf-8"))
    except FileNotFoundError:
        return {}


def save(o):
    """Merge this process's keys into revision2.json (several parts may run in parallel)."""
    cur = load(); cur.update(o); save_json(cur, OUT.name)


def solver_summary(log):
    d = pd.DataFrame(log)
    rows = {}
    for kind, g in d.groupby("kind"):
        r = {"components": int(len(g)), "relaxed": int((g.relax > 0).sum())}
        for p in ("lo", "hi", "qd", "phi"):
            if f"{p}_value" not in g:
                continue
            gg = g[g[f"{p}_value"].notna()]
            if gg.empty:
                continue
            st = gg[f"{p}_status"].astype(str)
            r[p] = {"runtime_s": float(gg[f"{p}_runtime"].sum()), "dual_kWh": float(gg[f"{p}_value"].sum()),
                    "primal_kWh": float(gg[f"{p}_primal"].replace([np.inf, -np.inf], np.nan).sum()),
                    "abs_gap_kWh": float(gg[f"{p}_abs_gap"].replace([np.inf, -np.inf], np.nan).sum()),
                    "max_rel_gap": float(gg[f"{p}_gap"].replace([np.inf, -np.inf], np.nan).max()),
                    "optimal": int((st == "Optimal").sum()), "time_limit": int(st.str.contains("Time").sum()),
                    "other": int((~st.isin(["Optimal", "no_unknown"]) & ~st.str.contains("Time")).sum()),
                    "max_residual": float(gg[f"{p}_residual"].max())}
        rows[kind] = r
    return rows


def run_tiers(com, time_limit, tag):
    """Intervals and bias bounds for all tiers, narrowest first, with shared relaxation levels."""
    res = {}
    floor = {}
    for tier in ORDER:
        t = time.time()
        com.set_tier(tier)
        com.relax_floor = dict(floor); com.relax_used = {}; com.solver_log = []
        iv = com.interval(time_limit=time_limit)
        comp = pd.DataFrame(iv["components"], columns=["s", "e", "lo", "hi", "st_lo", "st_hi", "gap", "relax"])
        comp["w"] = comp.hi - comp.lo
        big = comp.loc[comp.w.idxmax()]
        r = {"Q_minus": iv["Q_minus"], "Q_plus": iv["Q_plus"], "Q_known": iv["Q_known"],
             "relaxed_components": int((comp.relax > 0).sum()), "n_components": int(len(comp)),
             "relax_levels": {int(k): int(v) for k, v in comp.relax.value_counts().items()},
             "largest_component": {"s": int(big.s), "e": int(big.e), "width": float(big.w)}}
        print(tag, tier, "interval", round(r["Q_minus"], 3), round(r["Q_plus"], 3), r["relax_levels"],
              round(time.time() - t), "s", flush=True)
        for b in BLOCKS:
            bi = com.bias_interval(b, time_limit=time_limit)
            r[f"B{b}"] = [bi["B_minus"], min(bi["B_plus_milp"], bi["QD_plus"] - r["Q_minus"]), bi["B_known"]]
            r[f"B{b}_detail"] = {"B_plus_milp": bi["B_plus_milp"], "QD_plus": bi["QD_plus"]}
            print(tag, tier, b, [round(x, 3) for x in r[f"B{b}"]], round(time.time() - t), "s", flush=True)
        r["solver"] = solver_summary(com.solver_log)
        pd.DataFrame(com.solver_log).to_csv(RES / f"solver_log_{tag}_{tier}.csv", index=False)
        if tier == ORDER[0]:
            floor = dict(com.relax_used)
        r["relax_used"] = {":".join(map(str, k)): v for k, v in com.relax_used.items()}
        res[tier] = r
    # nesting check on the reported values (Prop. 3)
    res["nested_ok"] = bool(all(res["hard"]["Q_minus"] - 1e-6 <= res["phys"]["Q_minus"] <= res["data"]["Q_minus"] + 1e-6
                                and res["data"]["Q_plus"] <= res["phys"]["Q_plus"] + 1e-6 <= res["hard"]["Q_plus"] + 2e-6
                                for _ in [0]))
    return res, floor


def tsb_ladder(com, tier, floor, conservative, time_limit, rstar=False, point=None, tag=None):
    """M3: joint worst-case TSB. Decisions at EPS along the nested ladder of intervals (TSB is
    non-decreasing in Delta on every trajectory) and, if rstar, a bracket of R* per interval."""
    com.set_tier(tier)
    com.relax_floor = dict(floor); com.relax_used = dict(floor); com.solver_log = []
    out = {"choice": {}, "tests": {}}
    # Three outcomes per test: certified (dual bound <= 0), refuted (a verified feasible trajectory with
    # TSB > eps) or undecided. TSB is non-decreasing over the nested ladder on every trajectory, so a
    # refutation at Delta also refutes every longer interval (stop), a certificate at Delta also
    # certifies every shorter one, and an undecided test does not stop the search.
    out["undecided"] = {}
    for e in EPS:
        best = 1; und = []
        for b in BLOCKS:
            if conservative[str(b)] <= e:          # already certified by Eq. (12)
                best = b; out["tests"][f"{b}_{e}"] = "eq12"; continue
            r = com.tsb_test(b, e, time_limit=time_limit)
            out["tests"][f"{b}_{e}"] = r
            print("   ", tier, b, e, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
            if r["certified"]:
                best = b
            elif r["refuted"]:
                break
            else:
                und.append(b)
        out["choice"][str(e)] = best
        out["undecided"][str(e)] = [b for b in und if b > best]
    if rstar:
        out["R"] = {}
        for b in BLOCKS:
            lo, hi = 0.0, conservative[str(b)]
            eps = float(point[str(b)]) if point else 0.5 * hi
            for _ in range(6):
                if hi - lo < 0.005:
                    break
                eps = min(max(eps, lo + 1e-4), hi - 1e-4)
                r = com.tsb_test(b, eps, time_limit=time_limit)
                if r["certified"]:
                    hi = eps; eps = 0.5 * (lo + hi)
                elif r["refuted"]:
                    lo = max(lo, r["tsb_incumbent"]); eps = lo + 0.003     # Dinkelbach step
                else:
                    lo_eps = eps; eps = 0.5 * (eps + hi)
                print("    R*", tier, b, round(lo, 4), round(hi, 4), flush=True)
            out["R"][str(b)] = [lo, hi]
    out["solver"] = solver_summary(com.solver_log) if com.solver_log else {}
    if tag and com.solver_log:      # component-level log of every joint test (decisions and R* brackets)
        pd.DataFrame(com.solver_log).to_csv(RES / f"solver_log_phi_{tag}_{tier}.csv", index=False)
    return out


def tsb_all(com, res, floor, time_limit, rstar=False, tag=None):
    tighten_nested(res)
    ch = settlement_choice(res)
    point = {str(b): v for b, v in ch["point"]["TSB"].items()}
    out = {"M1_point": {str(e): max([b for b in BLOCKS if point[str(b)] <= e] or [1]) for e in EPS},
           "M2_conservative": {t: ch[t]["choice"] for t in ORDER}, "M3_joint": {}}
    for tier in ORDER:
        cons = {str(b): v for b, v in ch[tier]["TSB_sup"].items()}
        out["M3_joint"][tier] = tsb_ladder(com, tier, floor, cons, time_limit, rstar=rstar, point=point, tag=tag)
        print("M3", tier, out["M3_joint"][tier]["choice"], out["M3_joint"][tier].get("R"), flush=True)
    return out, ch


def part_full(o, time_limit=120):
    com, _ = build()
    com.set_tier("data")
    P, _, _ = com.reconstruct("trace")
    cert_setup(com)
    res, floor = run_tiers(com, time_limit, "month")
    res["stale_allowance_Wh"] = {k: v[0] for k, v in STALE_CH.items()}; res["stale"] = stale_record()
    res["point"] = {"Q1": q1(P), **{f"B{b}": qb(P, b) - q1(P) for b in BLOCKS}, **{f"Q{b}": qb(P, b) for b in BLOCKS}}
    # E17: no counters (statistical tier)
    com.set_tier("data"); com.relax_floor = {}; com.relax_used = {}; com.solver_log = []
    cnt = {k: v.copy() for k, v in com.cnt.items()}
    for k in com.cnt:
        com.cnt[k][:] = np.nan
    iv0 = com.interval(time_limit=time_limit)
    com.cnt = cnt
    lc = res["data"]["largest_component"]
    res["E17"] = {"no_counters": [iv0["Q_minus"], iv0["Q_plus"]], "buffer_outage_width_kWh": lc["width"],
                  "buffer_outage_minutes": lc["e"] - lc["s"] + 1}
    print("E17", res["E17"], flush=True)
    o["E15_E16"] = res; save(o)
    tsb, ch = tsb_all(com, res, floor, time_limit, tag="month")
    o["E16_choice"] = ch; o["E16b_month"] = tsb; save(o)


def sub_record(days):
    com, _ = build()
    T = days * 1440
    sub = copy.copy(com); sub.T = T
    for a in ("P", "G", "L", "unk", "Gmax", "Gmin", "Lmin", "Lmax", "Gmax_phys", "Gmax_hard", "Lmax_hard"):
        setattr(sub, a, getattr(com, a)[:T].copy())
    sub.cnt = {k: v[:T] for k, v in com.cnt.items()}; sub.idx = com.idx[:T]; sub.shape = com.shape[:T]
    sub.relax_floor, sub.relax_used, sub.solver_log = {}, {}, []
    return sub


def part_window(o, days=17, time_limit=120):
    sub = sub_record(days)
    sub.set_tier("data")
    P, _, _ = sub.reconstruct("trace")
    cert_setup(sub)
    res, floor = run_tiers(sub, time_limit, "window")
    res["days"] = days
    res["point"] = {"Q1": q1(P), **{f"B{b}": qb(P, b) - q1(P) for b in BLOCKS}, **{f"Q{b}": qb(P, b) for b in BLOCKS}}
    o["E16_window"] = res; save(o)
    tsb, ch = tsb_all(sub, res, floor, time_limit, rstar=True, tag="window")
    res["choice"] = ch
    o["E16_window"] = res; o["E16b_window"] = tsb; save(o)


def _manifest(res):
    """Frozen relaxation manifest of the narrowest tier, as stored in revision2.json."""
    out = {}
    for k, v in res[ORDER[0]]["relax_used"].items():
        p = k.split(":")
        out[("g", *map(int, p[1:])) if p[0] == "g" else tuple(map(int, p))] = int(v)
    return out


def part_phi(o, time_limit=120):
    """Joint TSB tests (M3, R* brackets) only, on the frozen manifest and the stored Q and B bounds of
    E15_E16 (month) and E16_window, writing the component-level logs solver_log_phi_<period>_<tier>.csv."""
    stored = load()
    o["E15_E16"], o["E16_window"] = stored["E15_E16"], stored["E16_window"]
    com, _ = build()
    com.set_tier("data"); com.reconstruct("trace"); cert_setup(com)
    res = o["E15_E16"]
    tsb, ch = tsb_all(com, res, _manifest(res), time_limit, tag="month")
    o["E16_choice"] = ch; o["E16b_month"] = tsb; save(o)
    sub = sub_record(17)
    sub.set_tier("data"); sub.reconstruct("trace"); cert_setup(sub)
    res = o["E16_window"]
    tsb, ch = tsb_all(sub, res, _manifest(res), time_limit, rstar=True, tag="window")
    res["choice"] = ch
    o["E16_window"] = res; o["E16b_window"] = tsb; save(o)


def part_stalesens(o, time_limit=120, lag=250.0):
    """Sensitivity of Q+-, B-_60 to a wider staleness allowance for adiHOME 2 and 4 (the 100 Wh of the
    certificate rests on the measured lag of at most 77 Wh, an empirical, not a physical, bound)."""
    com, _ = build()
    cert_setup(com)
    com.stale_ch = {k: [v[0], lag, v[2], lag] for k, v in STALE_CH.items()}
    out = {"lag_24_Wh": lag}
    floor = {}
    for tier in ORDER:
        com.set_tier(tier); com.relax_floor = dict(floor); com.relax_used = {}; com.solver_log = []
        iv = com.interval(time_limit=time_limit)
        bi = com.bias_interval(60, time_limit=time_limit)
        if tier == ORDER[0]:
            floor = dict(com.relax_used)
        out[tier] = {"Q_minus": iv["Q_minus"], "Q_plus": iv["Q_plus"], "B60_minus": bi["B_minus"]}
        print("stalesens", tier, out[tier], flush=True)
    o["E19_stale_sensitivity"] = out; save(o)


def part_anchor(o, time_limit=120):
    """Remove the adiHOME 1 generation counter (hybrid inverter: PV vs AC output) and recompute B-_60."""
    com, _ = build()
    com.cnt["CG"][:, 0] = np.nan
    cert_setup(com)
    out = {}
    floor = {}
    for tier in ORDER:
        com.set_tier(tier); com.relax_floor = dict(floor); com.relax_used = {}; com.solver_log = []
        iv = com.interval(time_limit=time_limit)
        bi = com.bias_interval(60, time_limit=time_limit)
        if tier == ORDER[0]:
            floor = dict(com.relax_used)
        out[tier] = {"Q_minus": iv["Q_minus"], "Q_plus": iv["Q_plus"], "B60_minus": bi["B_minus"]}
        print("anchor", tier, out[tier], flush=True)
    o["E18_no_H1_gen_counter"] = out; save(o)


# ----------------------------------------------------------------------------- replicates
def part_starts(o):
    """Reproduce the random stream of s04 (block replicates, then the E2 random gaps, per dataset)."""
    import importlib
    import s04_fault_injection as s4
    importlib.reload(s4)
    rows = []
    for ds in (s4.ds_adihome(), s4.ds_opsd(), s4.ds_pecan()):
        k = 0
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
                a, b = s - d_s, s - d_s + L - 1
                P = {h: np.where(un[h], np.nan, fr[h]["P"].values) for h in fr}
                oth = [h for h in fr if h != tg]
                oI = sum(np.clip(np.nan_to_num(P[h][a:b + 1]), 0, None) for h in oth)
                oX = sum(np.clip(-np.nan_to_num(P[h][a:b + 1]), 0, None) for h in oth)
                tp = fr[tg]["P"].values[a:b + 1]
                Qt = float(np.minimum(oX + np.clip(-tp, 0, None), oI + np.clip(tp, 0, None)).sum() / 60e3)
                rows.append(dict(dataset=ds["name"], rep=k, target=tg, length=L, s=int(s),
                                 day=str(fr[tg].index[a].date()), Q_true_check=Qt))
                k += 1
        if ds["name"] != "Pecan":
            for rate in (0.01, 0.05, 0.10, 0.20, 0.30):
                for r in range(5):
                    s4.random_gaps(ds, ds["targets"][r % len(ds["targets"])], rate)
    df = pd.DataFrame(rows)
    fi = pd.read_csv(RES / "fault_injection.csv")
    t = fi[(fi.tag == "block") & (fi.method == "TRACE")].copy()
    t["rep"] = t.groupby("dataset").cumcount()
    m = df.merge(t[["dataset", "rep", "Q_true", "length"]], on=["dataset", "rep"], suffixes=("", "_fi"), how="left")
    m["match"] = np.isclose(m.Q_true_check, m.Q_true, atol=1e-6)
    print(m.groupby("dataset").match.mean(), flush=True)
    m.to_csv(RES / "replicate_starts.csv", index=False)
    o["replicate_starts_match"] = {d: float(g.match.mean()) for d, g in m.groupby("dataset")}
    save(o)


def cluster_boot(a, b, strata, clusters, B=5000, seed=1):
    """Paired difference a - b with clusters = replicates sharing a dataset and start day.
    Primary test: two-sided sign-flip permutation of the cluster sums (replicate-weighted mean).
    CI: percentile bootstrap over clusters, not stratified by dataset (Pecan Street has only three
    day-clusters, so a stratified bootstrap underestimates the variance). Robustness: one-sample t-test
    and Wilcoxon signed-rank test on the cluster means (equal cluster weights)."""
    from scipy import stats
    rng = np.random.default_rng(seed)
    d = np.asarray(a, float) - np.asarray(b, float)
    df = pd.DataFrame({"d": d, "st": strata, "cl": clusters})
    cs = df.groupby(["st", "cl"]).d.agg(["sum", "count", "mean"]).reset_index()
    S, C = cs["sum"].values, cs["count"].values
    bs = np.empty(B)
    for k in range(B):
        idx = rng.integers(0, len(S), len(S))
        bs[k] = S[idx].sum() / C[idx].sum()
    flips = np.array([(S * rng.choice([-1, 1], len(S))).sum() / C.sum() for _ in range(B)])
    p = float((np.abs(flips) >= abs(d.mean())).mean())
    top3 = float(np.sort(np.abs(S))[::-1][:3].sum() / np.abs(S).sum())
    return {"mean": float(d.mean()), "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "p": p,
            "n": int(len(d)), "clusters": int(len(cs)),
            "clusters_by_dataset": {k: int(v) for k, v in cs.groupby("st").size().items()},
            "p_t_cluster_means": float(stats.ttest_1samp(cs["mean"], 0).pvalue),
            "p_wilcoxon_cluster_means": float(stats.wilcoxon(cs["mean"]).pvalue),
            "top3_cluster_share": top3}


def part_stats(o):
    st = pd.read_csv(RES / "replicate_starts.csv")
    fi = pd.read_csv(RES / "fault_injection.csv")
    blk = fi[(fi.tag == "block") & fi.method.isin(["LI", "KS", "XGB", "EB", "TRACE"])].copy()
    blk["aQ"] = blk.Q_err.abs() * 1000
    blk["rep"] = blk.groupby(["dataset", "method"]).cumcount()
    wide = blk.pivot_table(index=["dataset", "rep"], columns="method", values="aQ").reset_index()
    wide = wide.merge(st[["dataset", "rep", "length", "day"]], on=["dataset", "rep"])
    lg = wide[wide.length >= 120].dropna()
    res = {}
    for m in ("EB", "LI", "KS", "XGB"):
        res[m] = cluster_boot(lg["TRACE"].values, lg[m].values, lg.dataset.values,
                              (lg.dataset + "|" + lg.day).values)
    o["bench_stats_long_clustered"] = res
    print("clustered", json.dumps({k: (round(v["mean"], 1), [round(x, 1) for x in v["ci"]], v["p"], v["clusters"])
                                   for k, v in res.items()}), flush=True)
    save(o)


def part_stats2(o):
    """Recompute the clustered statistics of E4 and E14 from the stored replicate results."""
    part_stats(o)
    df = pd.read_csv(RES / "joint_vs_seq_benchmark.csv"); lg = df[df.length >= 120]
    eb = load()["E14_benchmark"]
    eb["boot_long_joint_minus_seq_Wh"] = cluster_boot(lg.err_joint.abs().values * 1000, lg.err_seq.abs().values * 1000,
                                                      lg.dataset.values, (lg.dataset + "|" + lg.day).values)
    o["E14_benchmark"] = eb; print("E14 boot", eb["boot_long_joint_minus_seq_Wh"], flush=True); save(o)


def multiday_clusters(ds, day, mode):
    """Coarser clusters for the dependence between nearby days (each replicate uses a +-3-day context):
    'week'    consecutive 7-day blocks per dataset;
    'overlap' days linked whenever their 7-day context windows overlap (|day difference| <= 6),
              connected components per dataset (no two clusters share any data)."""
    d = pd.to_datetime(pd.Series(day)).values.astype("datetime64[D]").astype(int)
    out = np.empty(len(d), object)
    for name in np.unique(ds):
        m = np.asarray(ds) == name
        dd = d[m]
        if mode == "week":
            lab = (dd - dd.min()) // 7
        else:
            u = np.unique(dd); comp = np.zeros(len(u), int)
            for k in range(1, len(u)):
                comp[k] = comp[k - 1] + (u[k] - u[k - 1] > 6)
            lab = comp[np.searchsorted(u, dd)]
        out[m] = [f"{name}|{x}" for x in lab]
    return out


def part_stats3(o):
    """Sensitivity of the clustered comparison (E4) to dependence between adjacent days."""
    st = pd.read_csv(RES / "replicate_starts.csv")
    fi = pd.read_csv(RES / "fault_injection.csv")
    blk = fi[(fi.tag == "block") & fi.method.isin(["LI", "KS", "XGB", "EB", "TRACE"])].copy()
    blk["aQ"] = blk.Q_err.abs() * 1000
    blk["rep"] = blk.groupby(["dataset", "method"]).cumcount()
    wide = blk.pivot_table(index=["dataset", "rep"], columns="method", values="aQ").reset_index()
    wide = wide.merge(st[["dataset", "rep", "length", "day"]], on=["dataset", "rep"])
    lg = wide[wide.length >= 120].dropna()
    res = {}
    for mode in ("week", "overlap"):
        cl = multiday_clusters(lg.dataset.values, lg.day.values, mode)
        res[mode] = {m: cluster_boot(lg["TRACE"].values, lg[m].values, lg.dataset.values, cl)
                     for m in ("EB", "LI", "KS", "XGB")}
    o["bench_stats_long_multiday"] = res
    print("multiday", json.dumps({md: {k: (round(v["mean"], 1), [round(x, 1) for x in v["ci"]], v["p"], v["clusters"])
                                       for k, v in r.items()} for md, r in res.items()}), flush=True)
    save(o)


def part_bench(o):
    """E14 on the exact replicates: two-stage vs joint, plus three-tier coverage on adiHOME."""
    import s04_fault_injection as s4
    from pipeline import Community, clear_sky_shape, solar_elevation
    st = pd.read_csv(RES / "replicate_starts.csv")
    dss = {d["name"]: d for d in (s4.ds_adihome(), s4.ds_opsd(), s4.ds_pecan())}
    rows, cov = [], []
    pr, pc = RES / "_bench_partial_rows.csv", RES / "_bench_partial_cov.csv"
    if pr.exists():  # resume after an interruption
        rows = pd.read_csv(pr).to_dict("records")
        cov = pd.read_csv(pc).to_dict("records") if pc.exists() and pc.stat().st_size > 2 else []
    done = {(r["dataset"], int(r["rep"])) for r in rows}
    t0 = time.time()
    for _, rr in st.iterrows():
        if (rr.dataset, int(rr.rep)) in done:
            continue
        ds = dss[rr.dataset]; tg, s, L = rr.target, int(rr.s), int(rr.length)
        T = len(next(iter(ds["frames"].values())))
        d_s = max(0, (s // 1440 - 3) * 1440); d_e = min(T, (s // 1440 + 4) * 1440)
        fr, un = s4.window_frames(ds, d_s, d_e)
        idx = fr[tg].index
        inj = np.zeros(len(idx), bool); inj[s - d_s: s - d_s + L] = True
        inj &= ~un[tg]
        truthP = fr[tg]["P"].values.copy()
        un2 = dict(un); un2[tg] = un[tg] | inj
        kw = {}
        if rr.dataset == "adiHOME":
            kw = dict(rated=[RATED_W] * 4, service=[SERVICE_W] * 4, storage_rated=[BATT_W, 0, 0, 0])
        com = Community(fr, un2, clear_sky_shape(idx, ds["lat"], ds["lon"], ds["tz"]), quantum=ds["q"],
                        elev=solar_elevation(idx, ds["lat"], ds["lon"], ds["tz"]), **kw)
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
        rows.append(dict(dataset=rr.dataset, rep=int(rr.rep), day=rr.day, target=tg, length=int(inj.sum()), Q_true=Qt,
                         err_seq=Qw(Ps[:, j]) - Qt, err_joint=Qw(Pj[:, j]) - Qt,
                         mae_seq=float(np.mean(np.abs(Ps[inj, j] - truthP[inj]))),
                         mae_joint=float(np.mean(np.abs(Pj[inj, j] - truthP[inj]))),
                         J_seq=float(tgt.J_seq.sum()), J_lb=float(tgt.J_lb.sum())))
        clean = not np.delete(com.unk, j, axis=1)[w0:w1 + 1].any()
        if rr.dataset == "adiHOME" and clean:
            floor = {}
            rec = dict(rep=int(rr.rep), length=int(inj.sum()), Q_true=Qt)
            for tier in ORDER:
                com.set_tier(tier); com.relax_floor = dict(floor); com.relax_used = {}
                iv = com.interval(time_limit=60, window=(int(w0), int(w1)))
                if tier == ORDER[0]:
                    floor = dict(com.relax_used)
                rec[f"{tier}_lo"], rec[f"{tier}_hi"] = iv["Q_minus"], iv["Q_plus"]
                rec[f"{tier}_cov"] = bool(iv["Q_minus"] - 1e-6 <= Qt <= iv["Q_plus"] + 1e-6)
                rec[f"{tier}_relax"] = int(max([c[7] for c in iv["components"]] + [0]))
            cov.append(rec)
        if len(rows) % 20 == 0:
            print("  ", len(rows), round(time.time() - t0), "s", flush=True)
            pd.DataFrame(rows).to_csv(pr, index=False); pd.DataFrame(cov).to_csv(pc, index=False)
    df = pd.DataFrame(rows); df.to_csv(RES / "joint_vs_seq_benchmark.csv", index=False)
    for f in (pr, pc):
        if f.exists():
            f.unlink()
    cv = pd.DataFrame(cov); cv.to_csv(RES / "coverage_tiers_adihome.csv", index=False)
    lg = df[df.length >= 120]
    o["E14_benchmark"] = {
        "n": int(len(df)),
        "mean_absQ_seq_Wh_long": float(lg.err_seq.abs().mean() * 1000),
        "mean_absQ_joint_Wh_long": float(lg.err_joint.abs().mean() * 1000),
        "mean_absQ_seq_Wh_all": float(df.err_seq.abs().mean() * 1000),
        "mean_absQ_joint_Wh_all": float(df.err_joint.abs().mean() * 1000),
        "mae_seq_W": float(df.mae_seq.mean()), "mae_joint_W": float(df.mae_joint.mean()),
        "boot_long_joint_minus_seq_Wh": cluster_boot(lg.err_joint.abs().values * 1000, lg.err_seq.abs().values * 1000,
                                                      lg.dataset.values, (lg.dataset + "|" + lg.day).values)}
    o["coverage_tiers_adihome"] = {"n": int(len(cv)), **{t: {"covered": int(cv[f"{t}_cov"].sum()),
                                                          "median_width_Wh": float(((cv[f"{t}_hi"] - cv[f"{t}_lo"]) * 1000).median()),
                                                          "relaxed": int((cv[f"{t}_relax"] > 0).sum())} for t in ORDER},
                                   "nested_all": bool(((cv.hard_lo <= cv.phys_lo + 1e-6) & (cv.phys_lo <= cv.data_lo + 1e-6) &
                                                       (cv.data_hi <= cv.phys_hi + 1e-6) & (cv.phys_hi <= cv.hard_hi + 1e-6)).all())}
    print("E14", o["E14_benchmark"], "\ncoverage", o["coverage_tiers_adihome"], flush=True)
    save(o)


def main(parts):
    if sys.platform == "win32":  # keep the machine awake during long runs (ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    o = {}
    for p, f in (("starts", part_starts), ("stats", part_stats), ("anchor", part_anchor), ("window", part_window),
                 ("bench", part_bench), ("full", part_full), ("stalesens", part_stalesens), ("stats2", part_stats2), ("stats3", part_stats3), ("phi", part_phi)):
        if p in parts:
            f(o)


if __name__ == "__main__":
    main(sys.argv[1:])
