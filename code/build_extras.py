"""Build the Supplementary Material, Highlights and cover letter (Word) from the result files."""
import json
import shutil
import numpy as np
import pandas as pd
from pathlib import Path
from docx_helpers import new_document, para, heading, equation, three_line_table, page_break
from docx.shared import Pt

ROOT = Path(__file__).resolve().parents[1]
RES, FIG, OUT = ROOT / "results", ROOT / "figures", ROOT / "manuscript"
J = lambda f: json.load(open(RES / f, encoding="utf-8"))
agg, net, eco, det, aud, rec = (J("aggregation.json"), J("network.json"), J("econ_carbon.json"),
                                J("fault_detection.json"), J("audit_adihome.json"), J("recon_adihome.json"))
fi = pd.read_csv(RES / "fault_injection.csv")
WS = J("weather_season.json")
REV = J("revision.json")
R2 = J("revision2.json")
BVJ = J("battery_value.json")
WCN = J("network_worstcase.json")
E14F = J("e14_feasible.json")
PREV = J("revision2_prev_uniform_stale.json")["E15_E16"]
STL = J("staleness_check.json")
PREV2 = json.load(open(RES / "_backup_before_stale_fix_2026-12-07" / "revision2.json", encoding="utf-8"))["E15_E16"]
STW = R2["E15_E16"].get("stale", {}).get("per_house_Wh",
                                         {"I": [2500.0, 100.0], "X": [935.0, 100.0], "G": [935.0, 100.0]})
TITLE = ("From apparent to certifiable community energy sharing: unified bounds on temporal aggregation, meter "
         "uncertainty and network deliverability")
pct = lambda x, d=1: f"{100 * x:.{d}f}%"


import math
fl = lambda x, d=2: f"{math.floor(x * 10 ** d + 1e-9) / 10 ** d:.{d}f}"
ce = lambda x, d=2: f"{math.ceil(x * 10 ** d - 1e-9) / 10 ** d:.{d}f}"


def pv(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}" if p < 0.01 else f"p = {p:.2f}"


# ============================================================================ Supplementary
doc = new_document(line_numbers=False, spacing=1.15)
para(doc, "Supplementary Material", align="center", size=14, bold=True, after=4)
para(doc, TITLE, align="center", italic=True, after=12)
para(doc, "Contents: S1 Meter audit details; S2 Counter provenance and regime detection; S3 Reconstruction "
          "algorithm; S4 Mixed-integer formulation of the certified interval; S5 Decomposition of the adiHOME "
          "interval; S6 Settlement bias, additional results; S7 Gap-injection benchmark by gap length; S8 Random "
          "missingness; S9 Network results; S10 Fault detection by fault type; S11 Economic and carbon sensitivity; "
          "S12 Parameters and sources; S13 Weather station, ERA5, NASA POWER and the synthetic scenario; S14 Storage; "
          "S15 Sequential heuristic versus joint reconstruction; S16 Paired comparison of the benchmark methods; S17 "
          "Trust tiers, certified bias and settlement-interval rules; S18 Worst-case network tests; S19 Fault "
          "detection summary; S20 Synthetic scenario by month and battery accounting; S21 Solver statistics and "
          "exact worst-case TSB.",
     align="justify")

H = ("H1", "H2", "H3", "H4")
heading(doc, "S1. Meter audit details")
rows = []
for h in H:
    a = aud[h]; g = a["counter_gain_raw"]; p = a["physical"]
    rows.append([f"adiHOME {h[1]}", f"{a['gaps']['records']:,}", f"{a['gaps']['gaps_le_5min']}", f"{a['gaps']['gaps_gt_60min']}",
                 f"{g['CI']['median']:.3f}", f"{g['CX']['median']:.3f}", f"{g['CG']['median']:.3f}",
                 f"{a['counter_scale_applied']['CI']:g}", f"{p['max_G_W']:.0f}", f"{p['min_load_W']:.0f}",
                 f"{a['negative_counter_samples']['CI']:,}"])
three_line_table(doc, "**Table S1.** Gap structure, counter gains and physical checks per house.",
                 ["House", "Records", "Gaps ≤ 5 min", "Gaps > 60 min", "CI gain", "CX gain", "CG gain", "CI scale applied",
                  "Max G (W)", "Min L (W)", "CI < 0 samples"], rows,
                 widths=[1.7, 1.4, 1.3, 1.3, 1.2, 1.2, 1.2, 1.4, 1.3, 1.3, 1.5], font=8,
                 note="Gains are medians of daily ratios of counter increment to integrated power before correction. "
                      "Negative CI samples in adiHOME 3 come from a constant negative register offset that cancels in "
                      "differences and does not affect energies.")
ex = aud["H2"]["alias_examples"]
three_line_table(doc, "**Table S2.** Examples of cross-register aliasing in adiHOME 2.",
                 ["Time", "Channel", "Recorded value", "Explained as"],
                 [[e[0], e[1], f"{e[2]:,.0f}", e[3].replace("x10^", " × 10^")] for e in ex],
                 widths=[4.0, 2.0, 3.5, 4.0], font=9)

heading(doc, "S2. Counter provenance and logging-regime detection")
para(doc, "A counter is classified as logger-derived on a day if its 1-min increments equal the integral of logged "
          "power to within rounding in most active minutes, and as an independent register with 10-min refresh if it "
          "stays unchanged for runs of about ten minutes while power flows. Table S3 gives the shares per house and "
          "channel; the regime changes were dated to 19 September 13:29 (adiHOME 1) and 21 September 17:29 (adiHOME 3) "
          "from the first refresh-type run. After the change, counters are anchored with a resolution of 100 Wh. An "
          "unchanged counter while power flows can also reflect resolution at low power, so the staleness allowance "
          "of the certificate (Eq. (6) of the main text) was set from a direct measurement: the lag of a counter is the "
          "energy that the logged power accumulates while the counter stays unchanged (script s14). Since both anchor "
          "readings can only lag, the anchor error is at most the larger lag, and the certificate needs max lag ≤ "
          "2q + s. Table S3 gives the maximum lag per house, channel and regime. For adiHOME 1 and 3 after the change, "
          f"the lag stayed within 2q + s with s equal to the device rating times 10 min ({STW['I'][0] / 1000:.3f} kWh "
          f"for import, {STW['X'][0] / 1000:.3f} kWh for export and generation); the generation counter of adiHOME 1 "
          "lags by more because it records PV energy while the power channel includes battery discharge, and it is not "
          "used after the change. Lags beyond 2q appeared 12–27 min before the dated changes, so the allowance applies "
          "from the start of the day of the change (19 and 21 September). The counters of adiHOME 2 and 4 lagged by at "
          f"most {max(r['acc_max_Wh'] for r in STL if r['house'] in ('H2', 'H4')):.0f} Wh, more than 2q = 20 Wh, so "
          f"they carry s = {STW['I'][1] / 1000:.1f} kWh on every channel over the whole month. An earlier draft used "
          "no allowance for adiHOME 2 and 4 and dated the allowance of adiHOME 1 and 3 from the regime change; the "
          "certified values of the main text use the allowances above. The sequential point reconstruction keeps the "
          "tighter 0.900 kWh band as its target. The gap-injection coverage tests (Table S10) used no staleness "
          "allowance, i.e. narrower sets than the certificate, and still covered the truth in every adiHOME window.")
STL_ = {(r["house"], r["channel"], r["regime"]): r for r in STL}
rows = []
for h in H:
    for ch in ("CI", "CX", "CG"):
        p = aud[h]["provenance"][ch]
        lag = " / ".join(f"{STL_[(h, ch, rg)]['acc_max_Wh']:.0f}" for rg in ("before", "after") if (h, ch, rg) in STL_)
        rows.append([f"adiHOME {h[1]}" if ch == "CI" else "", ch, pct(p["share_exact_match_active"]),
                     f"{p['days_derived']}", f"{p['days_10min_refresh']}", pct(p["share_unchanged_while_power"]), lag])
three_line_table(doc, "**Table S3.** Counter provenance and measured counter lag.",
                 ["House", "Counter", "Exact match with ∫P", "Days logger-derived", "Days mostly unchanged",
                  "Unchanged while power flows", "Max lag (Wh)"], rows,
                 widths=[2.0, 1.5, 2.4, 2.2, 2.2, 2.6, 2.4], font=9,
                 note="Days mostly unchanged: days on which the counter was unchanged in more than half of the minutes "
                      "with power on that channel (10-min refresh or resolution). Max lag: largest energy accumulated by "
                      "the logged power while the counter stayed unchanged, before / after the regime change for "
                      "adiHOME 1 and 3 (19 September 13:29, 21 September 17:29).")

heading(doc, "S3. Reconstruction algorithm (sequential counter-anchored heuristic)")
para(doc, "For each gap [s, e] of house i with priors Ĝ, L̂, weights w_{G}, w_{L} (one value per house, constant "
          "within the gap), envelopes and counter anchors (E^{c}, τ^{c}):")
steps = [
    "Stage 1, generation. The Karush–Kuhn–Tucker (KKT) conditions of min Σ w_{G}(G_t − Ĝ_t)^{2} under the box and the generation budget "
    "give G_t(λ) = min(max(Ĝ_t − λ/(2w_{G}), G^{min}_t), Ḡ_t); because w_{G} is constant within the gap, the factor "
    "1/(2w_{G}) is absorbed into λ, and the code uses G_t(λ) = min(max(Ĝ_t − λ, G^{min}_t), Ḡ_t). With time-varying "
    "weights the shift would be λ/(2w_{G,t}). The total Σ G_t(λ)Δt is continuous and non-increasing in λ. If the "
    "generation anchor exists and the prior total lies outside [E^{G} − τ^{G}, E^{G} + τ^{G}], bisection finds the λ "
    "that brings the total to the nearest edge of the band; otherwise λ = 0. This stage is an exact projection. If no "
    "λ reaches the band, the anchor is marked unreachable and the closest value is used.",
    "Stage 2, import and export. With G fixed, set I_t(a) = min(max(L̂_t − G_t − (μ + a)/(2w_{L}), 0), L^{max}_t − G_t) "
    "and X_t(b) = min(max(G_t − L̂_t − (μ + b)/(2w_{L}), 0), G_t − L^{min}_t), i.e. each is computed against the load "
    "prior as if the other were zero. Each total is monotone in its multiplier, so two bisections meet the import "
    "and export anchors within their tolerances. This separable surrogate is the exact minimiser of the stage-2 "
    "problem only if I_t and X_t do not overlap and the result also meets the load bounds and the counter anchors "
    "(otherwise it is not a feasible point and its objective is not comparable): the load term w_{L}(G_t + I_t − X_t − L̂_t)^{2} contains the cross "
    "product −2w_{L}I_tX_t, so when the anchors make both positive in a minute (which also violates complementarity "
    "and is recorded) the two bisections are not a joint optimum.",
    "The procedure is therefore a sequential heuristic, not the minimiser of Eq. (9) of the main text: stage 1 "
    "ignores the load term, and stage 2 ignores the cross term. Section S15 bounds the resulting sub-optimality "
    "against the convex relaxation of the joint problem.",
    "The energy-balance baseline uses the same steps with Ĝ_t = 0.5 Ḡ_t, L̂_t equal to the mean load of the house "
    "and unit weights.",
]
for k, s_ in enumerate(steps, 1):
    para(doc, f"Step {k}. {s_}")

heading(doc, "S4. Mixed-integer formulation of the certified interval")
para(doc, "For a component C (a set of minutes and of houses unknown in them), the variables are G_{i,t}, L_{i,t}, "
          "I_{i,t}, X_{i,t} ≥ 0 and binaries u_{i,t} for unknown (i, t); observed houses enter as constants. "
          "Constraints:")
equation(doc, r"I_{i,t}-X_{i,t}=L_{i,t}-G_{i,t},\quad I_{i,t}\leq M_I u_{i,t},\quad X_{i,t}\leq M_X(1-u_{i,t})", "S1")
equation(doc, r"G^{min}_{i,t}\leq G_{i,t}\leq\bar{G}_{i,t},\quad L^{min}_{i,t}\leq L_{i,t}\leq L^{max}_{i,t}", "S2")
equation(doc, r"E^{c}_{i,g}-\tau^{c}_{i,g}\leq\sum_{t\in g}c_{i,t}\Delta t\leq E^{c}_{i,g}+\tau^{c}_{i,g},\quad c\in\{I,X,G\}", "S3")
para(doc, "with S_t = Σ_i X_{i,t} and D_t = Σ_i I_{i,t}. For the upper bound:")
equation(doc, r"Q^{+}_C=\max\sum_{t\in C}q_t\Delta t\quad\mathrm{s.t.}\quad q_t\leq S_t,\;q_t\leq D_t", "S4")
para(doc, "and for the lower bound, with binaries z_t:")
equation(doc, r"Q^{-}_C=\min\sum_{t\in C}q_t\Delta t\quad\mathrm{s.t.}\quad q_t\geq S_t-M_t z_t,\;q_t\geq D_t-M_t(1-z_t),\;q_t\geq 0", "S5")
para(doc, "Big-M constants are the largest feasible values of each term in each minute, computed from the envelopes, "
          "so they are as tight as the bounds allow. HiGHS was run with a limit of 120 s per component and problem for "
          "the adiHOME month and the 1–17 September window (Q^{±}, B^{±}_{Δ} and Φ_{Δ}; Table S25) and of 60 s per "
          "component in the gap-injection coverage tests; the dual bound is reported. The relaxation ladder, applied only to components that the solver proves infeasible (never to time-limit or numerical failures), "
          "multiplies the tolerances by ten, then removes the counter anchors, then uses the widest tier available "
          "(device tier for adiHOME, empirical otherwise). The level of each component is determined in the "
          "statistical tier and imposed on the empirical and device tiers, so the relaxed sets stay nested "
          "(Proposition 3); it is recorded with each result. All powers are in kW and Δt in h in these equations; the "
          "code works in W and converts.")
para(doc, "The joint worst-case TSB test (Eq. (13) of the main text) maximises (1 − ε)Σ_{B} r_{B}Δt − εΣ_{t}(S_{t} − "
          "p_{t})Δt over the constraints of (S7). With the per-minute binaries w_{t}, p_{t} and n_{t} are the exact "
          "positive and negative parts of S_{t} − D_{t}, so S_{t} − p_{t} = min(S_{t}, D_{t}) and the second sum is "
          "Q_{1}; the objective is linear. Observed intervals contribute (1 − ε)B − εQ_{1} as constants. A "
          "non-positive dual bound certifies TSB_{Δ} ≤ ε; a positive incumbent gives a violating trajectory, whose "
          "own TSB is a lower bound of R*_{Δ} and the next value of ε in the Dinkelbach-type search (at most six "
          "steps per interval, bracket width 0.5 percentage points).")
para(doc, "The certified settlement bias (Eq. (11) of the main text) uses the same constraints (S1)–(S3) over a "
          "component made of whole settlement intervals B of length Δ, in the form of Theorem 1. With "
          "p_{t} − n_{t} = S_{t} − D_{t}, p_{t}, n_{t} ≥ 0 and r_{B} for the interval terms, the lower bound is")
equation(doc, r"B^{-}_C=\min\sum_{B}r_B\Delta t\;\;\mathrm{s.t.}\;\;r_B\geq\sum_{t\in B}p_t-M_B y_B,"
              r"\;r_B\geq\sum_{t\in B}n_t-M_B(1-y_B),\;r_B\geq0", "S6")
para(doc, "where minimisation drives p_{t} and n_{t} to the positive and negative parts of S_{t} − D_{t} and the "
          "binary y_{B} selects the smaller sum, so every term is non-negative. The upper bound is")
equation(doc, r"B^{+}_C=\max\sum_{B}r_B\Delta t\;\;\mathrm{s.t.}\;\;r_B\leq\sum_{t\in B}p_t,\;r_B\leq\sum_{t\in B}n_t,"
              r"\;p_t\leq M_t w_t,\;n_t\leq M_t(1-w_t)", "S7")
para(doc, "with one binary w_{t} per minute that contains an unknown value, which prevents p_{t} and n_{t} from both "
          "being inflated. Because the relaxation of (S7) is weak, the reported upper bound is the smaller of its dual "
          "bound and max_{U} Q_{Δ} − Q^{−}, where max_{U} Q_{Δ} is obtained from an exact epigraph "
          "r_{B} ≤ Σ_{B} S_{t}, r_{B} ≤ Σ_{B} D_{t}; both are valid upper bounds. Intervals without unknown minutes "
          "contribute their observed bias.")

heading(doc, "S5. Decomposition of the adiHOME interval")
lgE = pd.read_csv(RES / "solver_log_month_phys.csv"); lgS = pd.read_csv(RES / "solver_log_month_data.csv")
lgD = pd.read_csv(RES / "solver_log_month_hard.csv")
qE, qS, qD = (x[x.kind == "Q"].reset_index(drop=True) for x in (lgE, lgS, lgD))
w = (qE.hi_value - qE.lo_value).values
o = np.argsort(-w)[:10]
idx = pd.date_range("2026-09-01 00:00", periods=41760, freq="min")
rows = []
for i in o:
    rows.append([idx[int(qE.s[i])].strftime("%d Sep %H:%M"), f"{int(qE.e[i] - qE.s[i] + 1):,}",
                 f"{qD.lo_value[i]:.2f}–{qD.hi_value[i]:.2f}", f"{qE.lo_value[i]:.2f}–{qE.hi_value[i]:.2f}",
                 f"{qS.lo_value[i]:.2f}–{qS.hi_value[i]:.2f}", f"{int(qS.relax[i])}"])
three_line_table(doc, f"**Table S4.** The ten widest of the {len(w)} interval components of the empirical tier (kWh).",
                 ["Start", "Minutes", "Device tier", "Empirical tier", "Statistical tier", "Relaxation level"], rows,
                 widths=[2.6, 1.6, 2.8, 2.8, 2.8, 2.2], font=9,
                 note=f"The ten components account for {pct(w[o].sum() / w.sum())} of the empirical-tier width "
                      f"{w.sum():.1f} kWh. The relaxation level is set in the statistical tier and imposed on the other "
                      f"tiers; " + (f"none of the {len(qS)} components needed it. " if int((qS.relax > 0).sum()) == 0 else f"{int((qS.relax > 0).sum())} of {len(qS)} components needed it. ") + f"Status counts of the "
                      "point reconstruction: " + ", ".join(f"{k}: {v}" for k, v in rec["status_counts"].items()) +
                      ". Statuses with '!' mark the channel whose anchor band the sequential heuristic could not reach "
                      "(Section S15).")

heading(doc, "S6. Settlement bias: additional results")
rows = []
for name, key in (("adiHOME", "adihome"), ("OPSD", "opsd"), ("Pecan Street", "pecan")):
    d = agg[key]
    for b in ("5", "15", "30", "60", "1440"):
        rows.append([name if b == "5" else "", b if b != "1440" else "day", f"{d[b]['Q_kWh']:.1f}",
                     f"{d[b]['bias_kWh']:.2f}", pct(d[b]["TSB"]), f"{d[b]['SC_sum_kWh']:.1f}"])
three_line_table(doc, "**Table S5.** Settled shared energy, bias and summed individual self-consumption by interval.",
                 ["Dataset", "Interval (min)", "Q_{Δ} (kWh)", "Bias (kWh)", "TSB", "Σ self-consumption (kWh)"], rows,
                 widths=[2.6, 2.2, 2.2, 2.2, 1.8, 3.6], font=9,
                 note="Σ self-consumption is the sum over houses of settled individual self-consumption, which shows "
                      "the corresponding bias at household level.")
sa = agg["ausgrid"]["size"]
rows = [[n, f"{100 * v['TSB60'][0]:.2f} ({100 * v['TSB60'][1]:.2f}–{100 * v['TSB60'][2]:.2f})",
         f"{100 * v['TSBday'][0]:.1f} ({100 * v['TSBday'][1]:.1f}–{100 * v['TSBday'][2]:.1f})",
         f"{100 * v['shared_over_export'][0]:.1f}", f"{100 * v['shared_over_import'][0]:.1f}"] for n, v in sa.items()]
three_line_table(doc, "**Table S6.** Ausgrid communities of increasing size (median and 10–90% range over random "
                      "draws; TSB relative to 30 min).",
                 ["Homes", "TSB 60 min (%)", "TSB daily (%)", "Shared / export (%)", "Shared / import (%)"], rows,
                 widths=[1.6, 4.0, 3.6, 3.0, 3.0], font=9)
sp = agg["pecan"]["size"]
rows = [[n, f"{100 * v['TSB60_median']:.1f} ({100 * v['TSB60_p10']:.1f}–{100 * v['TSB60_p90']:.1f})",
         f"{100 * v['shared_over_export']:.1f}"] for n, v in sp.items()]
three_line_table(doc, "**Table S7.** Pecan Street sub-communities (TSB relative to 1 min).",
                 ["Homes", "TSB 60 min (%)", "Shared / export (%)"], rows, widths=[2.0, 5.0, 4.0], font=9)
mo = agg["ausgrid"]["monthly_TSB60"]
names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
three_line_table(doc, "**Table S8.** Monthly 60-min TSB of the 300-home Ausgrid community (relative to 30 min).",
                 names, [[f"{100 * mo[str(k)]:.2f}" for k in range(1, 13)]], widths=[1.3] * 12, font=8.5,
                 align=["center"] * 12)

heading(doc, "S7. Gap-injection benchmark by gap length")
blk = fi[(fi.tag == "block") & fi.method.isin(["LI", "KS", "XGB", "EB", "TRACE"])].copy()
bins = [5, 15, 30, 60, 120, 240, 480]
blk["Lb"] = pd.cut(blk.length, [0, 7, 20, 45, 90, 180, 360, 1e9], labels=bins).astype(int)
for d in sorted(set(blk.dataset)):
    x = blk[blk.dataset == d]
    t1 = x.groupby(["Lb", "method"]).mae_P.mean().unstack("method")
    t2 = (x.assign(a=x.Q_err.abs() * 1000)).groupby(["Lb", "method"]).a.mean().unstack("method")
    rows = []
    for L in t1.index:
        rows.append([f"{L}"] + [f"{t1.loc[L, m]:.0f}" for m in ("LI", "KS", "XGB", "EB", "TRACE")] +
                    [f"{t2.loc[L, m]:.1f}" for m in ("LI", "KS", "XGB", "EB", "TRACE")])
    three_line_table(doc, f"**Table S9{'abc'[sorted(set(blk.dataset)).index(d)]}.** {d}: mean MAE of net power (W) and "
                          "mean |ΔQ| of shared energy (Wh) by gap length.",
                     ["Length (min)", "LI", "KS", "XGB", "EB", "TRACE", "LI", "KS", "XGB", "EB", "TRACE"], rows,
                     widths=[1.8] + [1.3] * 10, font=8,
                     note="Columns 2–6: MAE of net power (W); columns 7–11: |ΔQ| (Wh). LI linear interpolation; KS "
                          "Kalman smoother; XGB XGBoost; EB energy-balance projection; TRACE TRACE-Flex point estimate.")
iv = fi[(fi.tag == "block") & fi.method.str.startswith("interval")].copy()
iv["Lb"] = pd.cut(iv.length, [0, 7, 20, 45, 90, 180, 360, 1e9], labels=bins).astype(int)
iv["w"] = (iv.Q_hi - iv.Q_lo) * 1000
rows = []
for d in sorted(set(iv.dataset)):
    for L in bins:
        x = iv[(iv.dataset == d) & (iv.Lb == L)]
        if not len(x):
            continue
        p_ = x[x.method == "interval_phys"]; q_ = x[x.method == "interval_data"]
        rows.append([d if L == bins[0] else "", f"{L}", f"{len(p_)}", pct(p_.covered.mean(), 0), f"{p_.w.mean():.0f}",
                     pct(q_.covered.mean(), 0), f"{q_.w.mean():.0f}"])
three_line_table(doc, "**Table S10.** Certified intervals by gap length.",
                 ["Dataset", "Length (min)", "n", "Coverage emp", "Width emp (Wh)", "Coverage stat", "Width stat (Wh)"],
                 rows, widths=[1.8, 2.0, 1.2, 2.4, 2.6, 2.4, 2.6], font=8.5)

heading(doc, "S8. Random missingness")
rnd = fi[(fi.tag == "random") & fi.method.isin(["LI", "KS", "XGB", "EB", "TRACE"])]
rows = []
for d in sorted(set(rnd.dataset)):
    t = rnd[rnd.dataset == d].groupby(["rate", "method"]).mae_P.mean().unstack("method")
    for r_ in t.index:
        rows.append([d if r_ == t.index[0] else "", f"{100 * r_:.0f}%"] +
                    [f"{t.loc[r_, m]:.0f}" for m in ("LI", "KS", "XGB", "EB", "TRACE")])
three_line_table(doc, "**Table S11.** Mean MAE of net power (W) under random missingness (geometric gaps, mean 10 min, "
                      "four-day windows, five replicates per rate).",
                 ["Dataset", "Missing", "LI", "KS", "XGB", "EB", "TRACE"], rows,
                 widths=[1.8, 1.6, 1.5, 1.5, 1.5, 1.5, 1.6], font=9,
                 note="Certified intervals were not computed for these windows because they overlap real gaps in "
                      "other houses, for which no truth exists.")

heading(doc, "S9. Network results")
rows = []
for nk in ("N1", "N2"):
    for lim in ("1.10", "1.05"):
        for k in (1, 2, 3, 4):
            key = f"vmax{lim}_k{k}"
            if key not in net[nk]:
                continue
            v = net[nk][key]
            rows.append([nk if (lim == "1.10" and k == 1) else "", lim if k == 1 else "", f"{k}",
                         f"{v['L1_60min_kWh'] / (1000 if nk == 'N2' else 1):.2f}",
                         f"{v['L2_sync_kWh'] / (1000 if nk == 'N2' else 1):.2f}",
                         f"{v['L3_network_kWh'] / (1000 if nk == 'N2' else 1):.2f}",
                         f"{v['Vmax_pu']:.3f}", f"{v['Vmax_after_pu']:.3f}",
                         f"{v['curtailed_voltage_kWh'] / (1000 if nk == 'N2' else 1):.2f}",
                         f"{v['curtailed_thermal_kWh'] / (1000 if nk == 'N2' else 1):.2f}",
                         f"{v['trafo_loading_before']:.2f}/{v['trafo_loading_after']:.2f}",
                         f"{v['line_loading_before']:.2f}/{v['line_loading_after']:.2f}",
                         "–" if v["min_margin_kW"] is None else f"{v['min_margin_kW']:.0f}"])
three_line_table(doc, "**Table S12.** Network studies: sharing levels, voltages, curtailment and branch loading.",
                 ["Feeder", "V limit (pu)", "k", "L1 60 min", "L2", "L3", "V_{max} (pu)", "V_{max} after",
                  "Curt. volt.", "Curt. therm.", "Trafo load", "Line load", "Min margin (kW)"], rows,
                 widths=[1.1, 1.2, 0.6, 1.3, 1.3, 1.3, 1.2, 1.2, 1.2, 1.2, 1.4, 1.4, 1.4], font=7.5,
                 note="Energies in kWh for N1 (29 days, 1 min) and MWh for N2 (one year, 30 min). Curt. volt./therm.: "
                      "export curtailed for the voltage limit and for transformer or line ratings. Trafo and line "
                      "load: maximum loading (pu of rating) before/after control; no overload caused by import "
                      "occurred. Min margin is the minimum over curtailed steps of (S_{t} − D_{t}) − c_{t}; the "
                      "sharing loss computed by power flow equalled Eq. (15) in every case (zero).")

heading(doc, "S10. Fault detection: rules and results")
para(doc, "The physical rules flag (i) power outside the physical range of the service; (ii) counters that decrease by "
          "more than 5 Wh; (iii) counter increments larger than one minute at the service limit; (iv) counter values "
          "that depart by more than 5 kWh from their 31-min rolling median or exceed 10^{9}; and (v) a power sample "
          "whose integral differs from the concurrent counter increment by more than five times the typical mismatch. "
          "The statistical comparators are an interquartile range (IQR) rule (1.5 IQR) and a z-score rule (|z| > 3) applied "
          "to power values and counter increments. Summary metrics are in Table S23 (Section S19).")
rows = []
for kname, v in det.items():
    for m, lab in (("TRACE", "Physical rules"), ("IQR", "IQR"), ("Z", "z-score")):
        r_ = v["injected"][m]["recall_by_kind"]
        rows.append([kname if m == "TRACE" else "", lab] + [f"{r_[x]:.2f}" for x in ("alias", "sentinel", "reset", "offset", "spike")] +
                    [f"{v['injected'][m]['false_flags']:.0f}", pct(v["clean_genuine_peaks_flagged"][m], 0)])
three_line_table(doc, "**Table S13.** Recall by injected fault type, false flags per injected series and share of genuine PV "
                      "peaks flagged on clean data.",
                 ["Series", "Detector", "Alias", "Sentinel", "Reset", "Offset", "Spike", "False flags", "Peaks flagged"],
                 rows, widths=[2.2, 2.4, 1.3, 1.5, 1.3, 1.3, 1.3, 1.8, 1.9], font=8.5,
                 note="False flags: mean number of flagged non-injected samples within the corrupted series. Table S23 "
                      "(Section S19) reports instead the share of flagged samples when the detector runs on the uncorrupted series; "
                      "the z-score rule flags fewer clean samples in corrupted series because the injected extremes "
                      "inflate the standard deviation.")

heading(doc, "S11. Economic and carbon sensitivity")
rows = [[f"{s['c_I']:.2f}", f"{s['EF']:.4f}", f"{s['phantom60_THB_yr']:.0f}", f"{s['phantom60_kgCO2e_yr']:.0f}"]
        for s in eco["sensitivity"]]
three_line_table(doc, "**Table S14.** Annual phantom credit of hourly settlement for the adiHOME community.",
                 ["c_{I} (THB/kWh)", "EF (kgCO_{2}e/kWh)", "Phantom credit (THB/yr)", "Phantom carbon (kgCO_{2}e/yr)"],
                 rows, widths=[3.2, 3.6, 4.0, 4.4], font=9,
                 note=f"Buy-back rate c_{{X}} = {eco['params']['c_X']:.2f} THB/kWh; annualised from 29 days.")

heading(doc, "S12. Parameters and sources")
rows = [["Retail import tariff c_{I}", "3.88 THB/kWh (3.5–4.9)", "IEEFA (2026) average residential tariff; tier rates and Ft vary"],
        ["Buy-back rate c_{X}", "2.20 THB/kWh", "Residential rooftop PV buy-back scheme (ERC)"],
        ["Emission factor EF", "0.4750 kgCO_{2}e/kWh (0.4371–0.4999)", "TGO grid emission factor"],
        ["Counter resolution q", "10 Wh (1-min registers), 100 Wh (10-min registers)", "Audit"],
        ["Staleness allowance, certificate", "2.500 kWh import, 0.935 kWh export and generation", "Device rating × 10-min refresh (Eq. (6))"],
        ["Staleness band, point reconstruction", "0.900 kWh", "Audit (10-min refresh at ≤ 5.4 kW)"],
        ["Device tier, inverter output", "5.5 kW × 1.02 above −1° elevation, else 0; adiHOME 1 battery 5 kW at any time",
         "Clipping plateau (audit); battery rating"],
        ["Device tier, load", "0–15 kW (1.6 × largest observed load)", "Deliberately loose service limit"],
        ["Empirical tier, PV envelope", "min(device, 1.1 × LODO max (±15 min) + 50 W)", "This study"],
        ["Empirical tier, load", "0–1.2 × observed maximum", "This study"],
        ["Statistical tier, coherence band", "0.5–99.5% hourly quantiles of deviation from neighbours", "This study"],
        ["Heuristic penalty μ", "w_{L} (W units), discourages simultaneous import and export", "This study"],
        ["Power factor", "0.97", "Network studies"],
        ["Voltage limits", "1.10 pu and 1.05 pu", "EN 50160 and planning practice"]]
three_line_table(doc, "**Table S15.** Parameters.", ["Parameter", "Value", "Source"], rows,
                 widths=[4.0, 5.5, 6.5], align=["left", "left", "left"], font=9)
heading(doc, "S13. Weather station, ERA5 and NASA POWER")
mvs = WS["era5"]["monthly_vs_station"]
rows = [[pd.Period(m).strftime("%b %Y"), f"{v['station_kWh_m2_day']:.2f}", f"{v['era5_same_month']:.2f}",
         f"{v['era5_2021_2025_mean']:.2f}", f"{v['era5_2021_2025_range'][0]:.2f}–{v['era5_2021_2025_range'][1]:.2f}",
         f"{v['era5_tcc_same_month']:.2f}"] for m, v in mvs.items()]
three_line_table(doc, "**Table S16.** Monthly irradiance at the station (plane of array) and ERA5 (horizontal) at the "
                      f"site cell ({WS['era5']['cell'][0]}°N, {WS['era5']['cell'][1]}°E), kWh/m² per day.",
                 ["Month", "Station", "ERA5 same month", "ERA5 2021–2025 mean", "ERA5 2021–2025 range", "ERA5 cloud cover"],
                 rows, widths=[2.2, 1.8, 2.4, 2.8, 3.2, 2.4], font=9,
                 note=f"Hourly correlation station vs ERA5: r = {WS['era5']['hourly_r']:.2f}. Mean ratio ERA5/NASA POWER "
                      f"(2022 monthly means): {WS['nasa_power_2022']['mean_ratio_era5_over_power']:.3f}. Months with less "
                      "than 80% station coverage omitted. The station exceeds ERA5 in the dry season and falls below it "
                      "from May to August, as expected for a south-facing tilted sensor at 19°N.")
db = WS["driver_bias"]
para(doc, f"Driver check: on {db['days']} days with both irradiance and plant output, hourly TSB was "
          f"{100 * db['TSB60_GI']:.1f}% with the irradiance driver and {100 * db['TSB60_Pac']:.1f}% with the plant-output "
          f"driver (1-min correlation of the two per-unit signals r = {db['corr_1min']:.2f}). Performance-ratio "
          "sensitivity of annual hourly TSB: " + ", ".join(f"PR {k}: {100 * v:.1f}%" for k, v in WS["PR_sensitivity_TSB60"].items()) + ".")
heading(doc, "S14. Storage")
sto = WS["storage"]
rows = [[f"{float(k):g}", f"{v:.0f}", f"{v / sto['adihome_month']['phantom60']:.1f}", f"{100 * v / sto['adihome_month']['phantom_day']:.0f}%"]
        for k, v in sto["size_sweep_adihome"].items()]
three_line_table(doc, "**Table S17.** Synchronous sharing added in September 2026 by a community-dispatched battery of "
                      "different sizes (kWh).",
                 ["Capacity (kWh)", "Added sharing (kWh)", "× hourly phantom", "Share of daily phantom"], rows,
                 widths=[3.0, 3.5, 3.5, 3.5], font=9,
                 note=f"Hourly phantom {sto['adihome_month']['phantom60']:.1f} kWh; daily phantom "
                      f"{sto['adihome_month']['phantom_day']:.0f} kWh. Power equal to capacity (1C, as the 5 kWh/5 kW adiHOME 1 unit); 95% "
                      "efficiency per direction; 10% minimum state of charge. Corollary 1 check (ideal within-interval "
                      "storage): " + ", ".join(f"{k} min: {v:.2f} kWh" for k, v in sto["corollary_check"]["ideal_storage"].items()) +
                      f", equal to Q_{{15}} = {sto['corollary_check']['Q15']:.2f}, Q_{{60}} = {sto['corollary_check']['Q60']:.2f} "
                      f"and Q_{{day}} = {sto['corollary_check']['Qday']:.2f} kWh.")
heading(doc, "S15. Sequential heuristic versus joint reconstruction")
e = REV["E14_adihome"]; eb = R2["E14_benchmark"]; ebb = eb["boot_long_joint_minus_seq_Wh"]
para(doc, "For every gap, the sequential heuristic (Section S3) was compared with two solutions of the joint problem, "
          "Eq. (9) of the main text, solved with Clarabel: the convex relaxation without the complementarity "
          "I_{t}X_{t} = 0, whose objective J_{LB} is a lower bound of the optimum of Eq. (9), and the feasible point "
          "obtained by fixing the import/export pattern of the relaxed solution and re-solving, whose objective J_{UB} "
          "is an upper bound. The relative gap (J_{seq} − J_{LB})/J_{LB} bounds the sub-optimality of the heuristic "
          "from above.")
para(doc, f"Exclusions. The relative gap bounds the sub-optimality of a feasible heuristic solution only, so of the "
          f"{E14F['n_gaps']} adiHOME gaps, {E14F['n_compared']} entered the gap statistics. A gap was excluded when the "
          f"relaxed joint problem was infeasible, so that no lower bound exists ({E14F['n_no_lower_bound']} gaps, "
          "contradictory counter anchors), when the heuristic solution violated complementarity or the load bounds "
          f"({E14F['n_seq_violates_complementarity_or_load']} gaps), or when it missed a counter anchor "
          f"({E14F['n_seq_anchor_unreachable']} gaps, of which {e['unreachable_joint_feasible']} were jointly "
          f"feasible); a gap can meet several conditions, {E14F['n_excluded']} were excluded in total. Excluded gaps keep "
          "their heuristic reconstruction in the point estimate; the certified intervals do not depend on the heuristic.")
rows = [["adiHOME gaps compared (feasible heuristic solutions)", f"{E14F['n_compared']} of {E14F['n_gaps']}"],
        ["Relative gap, median / 90th percentile", f"{100 * E14F['rel_gap_median']:.2f}% / {100 * E14F['rel_gap_p90']:.1f}%"],
        ["Gaps within 0.1% / 1% of J_{LB}", f"{pct(E14F['share_within_0p1pct'], 0)} / {pct(E14F['share_within_1pct'], 0)}"],
        ["Objective-weighted relative gap", pct(E14F["weighted_rel_gap"])],
        ["Relaxation already complementary (then J_{LB} is the optimum)", f"{e['relax_complementary']}"],
        ["Median (J_{UB} − J_{LB})/J_{LB}", f"{100 * e['polish_gap_median']:.2f}%"],
        ["Heuristic anchors unreachable: jointly feasible / infeasible",
         f"{e['unreachable_joint_feasible']} / {e['unreachable_joint_infeasible']}"],
        ["Heuristic solutions violating complementarity or load bounds", f"{e['seq_infeasible']}"],
        ["Monthly Q_{1}, heuristic / joint (kWh)", f"{e['Q1_seq_kWh']:.2f} / {e['Q1_joint_kWh']:.2f}"],
        ["Monthly Q_{60}, heuristic / joint (kWh)", f"{e['Q60_seq_kWh']:.2f} / {e['Q60_joint_kWh']:.2f}"],
        [f"Benchmark ({eb['n']} replicates): mean |ΔQ| ≥ 120 min, heuristic / joint (Wh)",
         f"{eb['mean_absQ_seq_Wh_long']:.0f} / {eb['mean_absQ_joint_Wh_long']:.0f}"],
        ["Benchmark ≥ 120 min: joint minus heuristic, mean (95% CI; p)",
         f"{ebb['mean']:.0f} ({ebb['ci'][0]:.0f} to {ebb['ci'][1]:.0f}; {pv(ebb['p'])})"],
        ["Benchmark: mean |ΔQ| all lengths, heuristic / joint (Wh)",
         f"{eb['mean_absQ_seq_Wh_all']:.0f} / {eb['mean_absQ_joint_Wh_all']:.0f}"],
        ["Benchmark: MAE of net power, heuristic / joint (W)", f"{eb['mae_seq_W']:.0f} / {eb['mae_joint_W']:.0f}"]]
three_line_table(doc, "**Table S18.** Sequential heuristic against the joint problem (statistical tier).",
                 ["Quantity", "Value"], rows, widths=[10.5, 5.5], align=["left", "left"], font=9,
                 note="Benchmark replicates are the exact replicates of Table S7 (same random stream, verified against "
                      "the stored true shared energy). CI and p: day-clustered bootstrap and sign-flip test (Section S16).")

heading(doc, "S16. Paired comparison of the benchmark methods")
bs = R2["bench_stats_long_clustered"]
rows = [[lab, f"{bs[m]['n']}", f"{bs[m]['clusters']}", f"{bs[m]['mean']:.0f}",
         f"{bs[m]['ci'][0]:.0f} to {bs[m]['ci'][1]:.0f}", pv(bs[m]['p']), pv(bs[m]['p_t_cluster_means']),
         pv(bs[m]['p_wilcoxon_cluster_means'])]
        for m, lab in (("EB", "Energy balance"), ("LI", "Linear interpolation"), ("KS", "Kalman smoother"),
                       ("XGB", "XGBoost"))]
three_line_table(doc, "**Table S19.** Paired difference of the absolute shared-energy error, TRACE-Flex minus "
                      "baseline, for gaps of 120 min or more (Wh; negative favours TRACE-Flex).",
                 ["Baseline", "Replicates", "Clusters", "Mean", "95% CI", "p, permutation", "p, t (clusters)",
                  "p, Wilcoxon (clusters)"], rows,
                 widths=[3.0, 1.7, 1.5, 1.4, 2.6, 2.0, 1.9, 2.1], font=8.5,
                 note="Replicates whose gaps start on the same day of the same dataset share their context window "
                      "(three days on either side), so they are not independent. They are grouped into clusters "
                      f"(dataset × start day): {', '.join(f'{k} {v}' for k, v in bs['LI']['clusters_by_dataset'].items())}. "
                      "Primary test: two-sided sign-flip permutation of the cluster sums (5,000 flips), which keeps the "
                      "replicate-weighted mean of the table. 95% CI: percentile bootstrap over all clusters (5,000 "
                      "resamples), not stratified by dataset. A bootstrap stratified by dataset, used in an earlier "
                      "draft, resampled Pecan Street from only three clusters, underestimated the variance and gave "
                      "intervals that excluded zero for energy balance and XGBoost although the permutation test did "
                      "not; the unstratified bootstrap agrees with the permutation test. Robustness: one-sample t-test "
                      "and Wilcoxon signed-rank test on the cluster means (equal cluster weights). The three largest "
                      f"clusters carry {pct(bs['EB']['top3_cluster_share'], 0)}–{pct(bs['XGB']['top3_cluster_share'], 0)} "
                      "of the absolute difference, so the averages are dominated by a few long-gap days.")
MD = R2["bench_stats_long_multiday"]
para(doc, "Dependence between nearby days. Each replicate uses a context of three days on either side, so clusters on "
          "nearby days can share data, and the sign-flip test assumes that the cluster differences are symmetric under "
          "the null hypothesis. With 7-day blocks per dataset as clusters (" + f"{MD['week']['LI']['clusters']}" +
          " clusters) the differences were " + "; ".join(
              f"{lab} {MD['week'][m]['mean']:.0f} Wh (95% CI {MD['week'][m]['ci'][0]:.0f} to {MD['week'][m]['ci'][1]:.0f}, "
              f"{pv(MD['week'][m]['p'])})" for m, lab in (("LI", "linear interpolation"), ("KS", "Kalman smoother"),
                                                          ("XGB", "XGBoost"), ("EB", "energy balance"))) +
          ". Merging every pair of days whose context windows overlap leaves "
          f"{MD['overlap']['LI']['clusters']} clusters (one per dataset), too few for any test (the smallest attainable "
          "two-sided sign-flip p is 0.25); a fully independent comparison would need more separated test days.")

heading(doc, "S17. Trust tiers, certified bias and settlement-interval rules")
TRr = R2["E15_E16"]; CHr = R2["E16_choice"]; M3r = R2["E16b_month"]
TL = (("hard", "Device"), ("phys", "Empirical"), ("data", "Statistical"))
gsum = lambda t, k, p, f: TRr[t].get("solver", {}).get(k, {}).get(p, {}).get(f, float("nan"))
rows = []
for tier, lab in TL:
    t = TRr[tier]
    for b in (5, 15, 30, 60):
        rows.append([lab if b == 5 else "", f"{fl(t['Q_minus'])}–{ce(t['Q_plus'])}" if b == 5 else "", f"{b}",
                     fl(t[f'B{b}'][0]), ce(t[f'B{b}'][1]), f"{t[f'B{b}'][2]:.2f}",
                     ce(100 * CHr[tier]["TSB_sup"][str(b)]) + "%", f"{gsum(tier, f'B{b}', 'hi', 'abs_gap_kWh'):.2f}"])
three_line_table(doc, "**Table S20.** Certified sharing and settlement bias of the adiHOME month by tier and interval (kWh).",
                 ["Tier", "[Q^{−}, Q^{+}]", "Δ (min)", "B^{−}", "B^{+}", "Observed part", "TSB bound, Eq. (12)",
                  "Abs. gap of B^{+}"],
                 rows, widths=[2.0, 2.6, 1.4, 1.6, 1.6, 2.0, 2.4, 2.2], font=8.5,
                 note="Observed part: bias of settlement intervals without unknown minutes. Abs. gap: summed difference "
                      "between the dual bound and the best incumbent over all components; the reported bounds are "
                      "dual bounds, valid whatever the solver status; optimality is proven only where the gap is closed (Table S25). Relaxed components "
                      "(shared level from the statistical tier): " +
                      ", ".join(f"{lab.lower()} {TRr[t]['relaxed_components']} of {TRr[t]['n_components']}" for t, lab in TL) +
                      f"; nesting of the reported intervals verified: {'yes' if TRr.get('nested_ok') else 'no'}. "
                      f"Point reconstruction: B_{{5}} = {TRr['point']['B5']:.2f}, B_{{15}} = {TRr['point']['B15']:.2f}, "
                      f"B_{{30}} = {TRr['point']['B30']:.2f}, B_{{60}} = {TRr['point']['B60']:.2f} kWh. Value of the counters "
                      f"(statistical tier): interval without anchors {fl(TRr['E17']['no_counters'][0], 2)}–"
                      f"{ce(TRr['E17']['no_counters'][1], 2)} kWh.")
dlist = lambda d: ", ".join(f"ε = {100 * float(k):.0f}% → {v} min" for k, v in d.items())
para(doc, "Longest certified settlement interval Δ*(ε) for the month. M1 (point reconstruction): "
     + dlist(M3r["M1_point"]) + ". M2 (conservative bound, Eq. (12)): " +
     "; ".join(f"{lab.lower()} tier {dlist(M3r['M2_conservative'][t])}" for t, lab in TL) +
     ". M3 (joint test, Eq. (13)): " +
     "; ".join(f"{lab.lower()} tier {dlist(M3r['M3_joint'][t]['choice'])}" for t, lab in TL) +
     ". Only M2 and M3 are certificates; M1 is reported for comparison.")
_cert = lambda R_, t: (f"[{fl(R_[t]['Q_minus'])}, {ce(R_[t]['Q_plus'])}] kWh, B^{{−}}_{{60}} ≥ "
                       f"{fl(R_[t]['B60'][0])} kWh")
para(doc, "Counter staleness (Eq. (6)) across drafts. The certificate now uses the per-house, per-channel and "
          "per-regime allowances of Section S2. Two earlier drafts differed: (a) a uniform 0.9 kWh allowance with "
          "relaxation decided per component, and (b) device rating × 10 min for adiHOME 1 and 3 from the dated regime "
          "change but no allowance for adiHOME 2 and 4. Certificates (a) → (b) → present: " +
          "; ".join(f"{lab.lower()} tier {_cert(PREV, t)} → {_cert(PREV2, t)} → {_cert(TRr, t)}" for t, lab in TL) +
          ". These differences are not evidence that a wider tolerance reduces uncertainty. Proposition 3 compares "
          "nested sets within one run; the drafts did not use nested sets. In (a) the relaxation level was decided "
          "separately for each bias component, so anchors kept in the Q problem were relaxed in some B components; "
          "in (b) gaps whose anchors could not be met were relaxed, i.e. their counter bands were widened by the "
          "ladder, whereas the present allowance makes most of them feasible without relaxation (relaxed components: "
          + ", ".join(f"{lab.lower()} {PREV2[t]['relaxed_components']} → {TRr[t]['relaxed_components']}" for t, lab in TL)
          + "). In addition, all values are dual bounds of time-limited problems (absolute gap of B^{−}_{60}: "
          + ", ".join(f"{lab.lower()} {gsum(t, 'B60', 'lo', 'abs_gap_kWh'):.2f} kWh" for t, lab in TL)
          + "; Table S25), so differences smaller than the gap reflect solver performance, not information.")
E18x = R2["E18_no_H1_gen_counter"]
para(doc, "Hybrid-inverter counter check (E18). The generation counter of adiHOME 1 may record PV-side or AC-side "
          "energy of the hybrid inverter. Removing it from the anchors gives " +
          "; ".join(f"{lab.lower()} tier [{fl(E18x[t]['Q_minus'], 2)}, {ce(E18x[t]['Q_plus'], 2)}] kWh with B^{{−}}_{{60}} = "
                    f"{fl(E18x[t]['B60_minus'], 2)} kWh (with the counter: {fl(TRr[t]['B60'][0], 2)})" for t, lab in TL) +
          ".")
E19x = R2.get("E19_stale_sensitivity")
if E19x:
    para(doc, "Staleness-allowance sensitivity (E19). The 0.1 kWh allowance of adiHOME 2 and 4 rests on the "
              "measured lag (at most "
              f"{max(r['acc_max_Wh'] for r in STL if r['house'] in ('H2', 'H4')):.0f} Wh), an empirical, not a "
              f"physical, bound. With {E19x['lag_24_Wh'] / 1000:.2f} kWh instead: " +
              "; ".join(f"{lab.lower()} tier [{fl(E19x[t]['Q_minus'], 2)}, {ce(E19x[t]['Q_plus'], 2)}] kWh with "
                        f"B^{{−}}_{{60}} ≥ {fl(E19x[t]['B60_minus'], 2)} kWh (with 0.1 kWh: [{fl(TRr[t]['Q_minus'], 2)}, "
                        f"{ce(TRr[t]['Q_plus'], 2)}] and {fl(TRr[t]['B60'][0], 2)})" for t, lab in TL) + ".")
RWx = R2["E16_window"]; M3w_ = R2["E16b_window"]
rows = []
for tier, lab in TL:
    t = RWx[tier]
    rows.append([lab, f"{fl(t['Q_minus'], 2)}–{ce(t['Q_plus'], 2)}"] +
                [f"{fl(t[f'B{b}'][0], 2)}–{ce(t[f'B{b}'][1], 2)}" for b in (5, 15, 30, 60)] +
                [f"{RWx['choice'][tier]['choice'][k]} / {M3w_['M3_joint'][tier]['choice'][k]}" for k in ("0.1", "0.2")])
p_ = RWx["point"]
rows.append(["Point", f"{p_['Q1']:.2f}"] + [f"{p_[f'B{b}']:.2f}" for b in (5, 15, 30, 60)] +
            [str(M3w_["M1_point"][k]) for k in ("0.1", "0.2")])
three_line_table(doc, "**Table S21.** Certified sharing and bias for 1–17 September 2026, before the joint outage (kWh), "
                      "and the longest certified settlement interval Δ* (min).",
                 ["Tier", "[Q^{−}, Q^{+}]", "B_{5}", "B_{15}", "B_{30}", "B_{60}", "Δ* (10%) M2 / M3",
                  "Δ* (20%) M2 / M3"], rows,
                 widths=[2.0, 2.2, 1.8, 1.8, 1.8, 1.8, 2.3, 2.3], font=8.5,
                 note="M2: Eq. (12); M3: joint test, Eq. (13); Point row: M1. Δ* = 1 min means that no interval longer "
                      "than the meter step met the tolerance in the worst case. Brackets of the exact worst-case TSB "
                      "are in Table S26.")

heading(doc, "S18. Worst-case network tests")
wc = net["N1"]["worst_case_certificate"]
rows = [["Export, " + ("profiled" if bg == "profile" else "zero") + " background" if k == 1 else "", f"{k}", "0",
         f"{wc[f'{bg}_k{k}']['Vmax_pu']:.3f}", "–", f"{wc[f'{bg}_k{k}']['max_loading']:.2f}",
         f"{wc[f'{bg}_k{k}']['viol_105']}", "–", f"{wc[f'{bg}_k{k}']['thermal_viol']}"]
        for bg in ("profile", "zero") for k in (1, 2, 3, 4)]
for case, lab in (("export", "Export, slack offset"), ("import", "Import at service limit")):
    for i, dv in enumerate(("-0.02", "+0.00", "+0.02")):
        w_ = WCN[f"{case}_dv{dv}"]
        rows.append([lab if i == 0 else "", "1", f"{float(dv):+.2f}".replace("+0.00", "0"), f"{w_['Vmax_pu']:.3f}",
                     f"{w_['Vmin_pu']:.3f}", f"{w_['max_loading']:.2f}", f"{w_['steps_V_above_105']}",
                     f"{w_['steps_V_below_095']}", f"{w_['steps_overload']}"])
three_line_table(doc, "**Table S22.** Worst-case tests on N1 for the device tier U_{dev}: every adiHOME house at its maximum "
                      "AC output (5.61 kW × k in daylight; adiHOME 1 also 5 kW at night) with zero house load, and every "
                      "house importing at its 15 kW service limit.",
                 ["Case", "k", "ΔV_{0} (pu)", "V_{max} (pu)", "V_{min} (pu)", "Max loading (pu)", "Steps > 1.05 pu",
                  "Steps < 0.95 pu", "Steps overloaded"],
                 rows, widths=[3.4, 0.8, 1.6, 1.6, 1.6, 1.9, 1.8, 1.8, 1.8], font=8.5,
                 note=f"Nonlinear backward/forward sweep, balanced three-phase feeder, nominal source voltage "
                      f"{WCN['v0_nominal_pu']:.3f} pu, power factor 0.97. Export rows with k: 1-min steps; slack and import "
                      "rows: 15-min steps. Under the linearised DistFlow model, voltages and reverse branch flows are "
                      "non-decreasing in nodal export, which extends the export result to every trajectory of U_{dev} "
                      "on this feeder; the nonlinear values above are reported because the linear model is not exact. "
                      "Phase imbalance, reactive-power control and source voltages outside ±0.02 pu are not covered, so "
                      "the result is a model-conditional feasibility certificate for the benchmark feeder, supported by nonlinear AC "
                      "checks at the extreme operating points, not a proof of AC feasibility for every trajectory.")
id_ = J("revision_identity.json")["curtail_identity"]
para(doc, f"Curtailment-loss identity (Eq. (15)): in {id_['trials']} random curtailment patterns applied to the "
          f"reconstructed adiHOME month (each exporting house curtailing a random share of its export in half of the "
          f"minutes), the sharing lost ranged from {id_['loss_range_kWh'][0]:.2f} to {id_['loss_range_kWh'][1]:.2f} "
          f"kWh and differed from Eq. (15) by at most {id_['max_abs_err_kWh']:.1e} kWh.")
heading(doc, "S19. Fault detection: summary metrics")
rows8 = []
for kname, v in det.items():
    for m, lab in (("TRACE", "Physical rules"), ("IQR", "IQR (1.5)"), ("Z", "z-score (3)")):
        x = v["injected"][m]
        rows8.append([kname if m == "TRACE" else "", lab, f"{x['precision']:.3f}", f"{x['recall']:.3f}",
                      f"{x['F1']:.3f}", pct(v["clean_false_flag_rate"][m], 2),
                      f"{x['recall_by_kind']['reset']:.2f}", f"{x['recall_by_kind']['spike']:.2f}"])
three_line_table(doc, "**Table S23.** Detection of injected meter faults (alias, sentinel, reset, offset, spike).",
                 ["Series", "Detector", "Precision", "Recall", "F1", "False flags, clean", "Recall, reset", "Recall, spike"],
                 rows8, widths=[2.2, 2.6, 1.7, 1.5, 1.4, 2.3, 1.8, 1.8], font=8.5,
                 note="Precision, recall and F1: means over the injected replicates. False flags, clean: share of "
                      "samples flagged when the detector runs on the uncorrupted series.")

heading(doc, "S20. Synthetic weather-driven scenario: monthly results and battery accounting")
mon = WS["monthly"]; smon = WS["storage"]["synthetic_monthly"]
f3 = lambda v: f"{100 * v[0]:.1f} ({100 * v[1]:.1f}–{100 * v[2]:.1f})"
rows = [[pd.Period(m).strftime("%b %Y"), f"{v['days']}", f"{v['insolation_kWh_m2_day']:.2f}", f3(v["TSB5"]), f3(v["TSB15"]),
         f3(v["TSB60"]), f3(v["TSBday"]), f"{smon[m]['battery_added'] / smon[m]['phantom60']:.1f}" if m in smon else "–"]
        for m, v in mon.items()]
an = WS["annual"]
rows.append(["Scenario", f"{WS['storage']['synthetic_annual']['days']}", "", f3(an["TSB5"]), f3(an["TSB15"]),
             f3(an["TSB60"]), f3(an["TSBday"]),
             f"{WS['storage']['synthetic_annual']['battery_added'] / WS['storage']['synthetic_annual']['phantom60']:.1f}"])
three_line_table(doc, "**Table S24.** Settlement bias (TSB, %) of the weather-driven synthetic community scenario by month.",
                 ["Month", "Days", "Insolation (kWh/m² d)", "TSB_{5}", "TSB_{15}", "TSB_{60}", "TSB_{day}",
                  "Battery / hourly phantom"], rows, widths=[2.0, 1.1, 2.3, 2.3, 2.3, 2.3, 2.3, 2.0], font=8,
                 note="Measured 1-min station irradiance on the days with valid data, adiHOME load profiles resampled "
                      "by day type; median and 5th–95th percentile over the load-resampling replicates. The scenario "
                      "is synthetic: it describes how the bias responds to measured weather, not the bias of a "
                      "measured community year. Battery / hourly phantom: synchronous sharing added by the 5 kWh "
                      "battery divided by the hourly phantom sharing.")
for nm, lab in (("synthetic_year", f"synthetic scenario ({WS['storage']['synthetic_annual']['days']} simulated days)"),
                ("adihome_month", "adiHOME, September 2026")):
    b_ = BVJ[nm]; tr_ = BVJ["tariff_THB_per_kWh"]
    para(doc, f"Battery accounting, {lab} (hypothetical additional community battery with the specification of the "
              "adiHOME 1 battery: 5 kWh nominal, 4.5 kWh usable above a 10% minimum state of charge, 5 kW, 95% "
              f"charge and discharge efficiency): discharged {b_['E_dis_kWh']:.3f} kWh, charged {b_['E_ch_kWh']:.3f} kWh "
              f"(round-trip loss {b_['round_trip_loss_kWh']:.3f} kWh), state of charge {b_['SOC0_kWh']:.3f} → "
              f"{b_['SOCend_kWh']:.3f} kWh. The balance SOC_{{end}} = SOC_{{0}} + ηE_{{ch}} − E_{{dis}}/η holds at full "
              f"resolution ({b_['SOC0_kWh'] + BVJ['battery']['eta'] * b_['E_ch_kWh'] - b_['E_dis_kWh'] / BVJ['battery']['eta']:.3f} kWh; rounding the "
              "energies to 0.1 kWh changes it by up to 0.1 kWh; checked in tests/test_core.py). Value net of the charging energy, "
              f"V = c_{{I}}E_{{dis}} − c_{{X}}E_{{ch}} + c_{{I}}(SOC_{{end}} − SOC_{{0}}) with c_{{I}} = {tr_['import']:.2f} "
              f"and c_{{X}} = {tr_['export']:.2f} THB/kWh: {b_['value_net_THB']:,.0f} THB, against "
              f"{b_['value_gross_THB']:,.0f} THB when the charging energy is valued at the spread without losses. "
              "The last term values the energy left in the battery at the import tariff. The value is for the period "
              "shown, before investment and degradation, and is not a profit." +
              ((lambda mc: f" Minute-level check of the dispatch ({mc['minutes']:,} min): the SOC recursion is reproduced "
                f"to {mc['max_SOC_recursion_error_kWh']:.0e} kWh, the SOC stays within {mc['SOC_min_kWh']:.2f}–"
                f"{mc['SOC_max_kWh']:.2f} kWh and the power within {mc['max_power_kW']:.1f} kW, the battery charges only "
                "from surplus and discharges only into deficit, never both in one minute, and the loss is "
                f"{100 * mc['loss_share_of_charge']:.2f}% of the charged energy (1 − η² = {100 * mc['expected_loss_share_if_cycled']:.2f}% "
                f"for a full cycle; {mc['equivalent_full_cycles']:.0f} equivalent full cycles).")
               (BVJ[nm + "_minute_checks"]) if (nm + "_minute_checks") in BVJ else ""))
para(doc, "Baseline of the battery cases. The measured net profiles of September 2026 already contain the operation "
          "of the existing adiHOME 1 battery, whose charge and discharge were not metered separately, so a "
          "battery-free baseline cannot be constructed for that month; the September case is therefore an additional "
          "battery dispatched on the existing net profiles, not a re-dispatch of the installed one. The synthetic "
          "scenario combines synthetic PV with load profiles derived as L = I − X + G, in which the discharge of the "
          "existing battery appears in G and cancels; there the simulated battery is the only storage, although any "
          "residual effect of the existing battery on the derived load of adiHOME 1 (for example, charging from the "
          "grid) is not removed.")

heading(doc, "S21. Solver statistics, common feasible set and exact worst-case TSB")
rows = []
KL = {"Q": "Q interval", "B5": "B_{5}", "B15": "B_{15}", "B30": "B_{30}", "B60": "B_{60}"}
for tier, lab in TL:
    sv = TRr[tier].get("solver", {})
    first = True
    for k, kl in KL.items():
        for p_, pl in (("lo", "lower"), ("hi", "upper")):
            s_ = sv.get(k, {}).get(p_)
            if not s_:
                continue
            rows.append([lab if first else "", kl if p_ == "lo" else "", pl, f"{s_['runtime_s']:.0f}",
                         f"{s_['dual_kWh']:.2f}", f"{s_['primal_kWh']:.2f}", f"{s_['abs_gap_kWh']:.3f}",
                         pct(s_['max_rel_gap'], 2) if s_['max_rel_gap'] == s_['max_rel_gap'] else "–",
                         f"{s_['optimal']}/{s_['time_limit']}/{s_['other']}", f"{s_['max_residual']:.0e}"])
            first = False
three_line_table(doc, "**Table S25.** HiGHS statistics of the certified intervals and bias bounds for the adiHOME month, "
                      "summed over the components.",
                 ["Tier", "Problem", "Bound", "Runtime (s)", "Dual bound (kWh)", "Incumbent (kWh)", "Abs. gap (kWh)",
                  "Max rel. gap", "Optimal / limit / other", "Max residual"], rows,
                 widths=[1.7, 1.5, 1.2, 1.4, 1.7, 1.7, 1.5, 1.5, 2.0, 1.5], font=8,
                 note="Time limit 120 s per component. The dual bound is the reported certified value; the incumbent "
                      "is the best feasible trajectory found, so the true extreme lies between them. Status: number of "
                      "components solved to optimality, stopped at the time limit (dual bound still valid), or other. "
                      "Max residual: largest violation of a row or column bound by the incumbent. Components without "
                      "unknown minutes are not solved and are omitted.")
import glob as _glob
import pandas as _pd
_logs = [_pd.read_csv(f) for f in sorted(_glob.glob(str(RES / "solver_log_*.csv")))]
_maxlev = max(int(d_["relax"].max()) for d_ in _logs) if _logs else 0
_st = set()
for d_ in _logs:
    for c_ in d_.columns:
        if c_.endswith("_status"):
            _st |= set(d_[c_].dropna().astype(str))
_nrows = sum(len(d_) for d_ in _logs)
para(doc, "Common feasible set. The relaxation level is stored for every gap (house, start, end) when Q^{±} is "
          "computed and frozen: every B^{±}_{Δ} and Φ_{Δ} component reuses it gap by gap, so a component that merges "
          "several gaps keeps the individual level of each, and a bias component that were infeasible on the frozen "
          "set would stop the run instead of being relaxed further. The level is raised only when HiGHS proves a "
          "component infeasible; a time limit or numerical failure without a bound is solved again with a four-fold "
          "time limit and otherwise stops the run, so a solver failure is never treated as contradictory evidence. "
          + (f"In the present runs no component needed relaxation (level 0 in all {_nrows:,} logged components)"
             if _maxlev == 0 else f"The largest level used was {_maxlev}") +
          f", and every solve ended with status {' or '.join(sorted(_st))}. "
          "Hence Q^{±}, B^{±}_{Δ} and Φ_{Δ} are optimised over the same set. A bound is accepted only after a normal "
          "termination with a finite dual bound; for subproblems without integer variables (the settled upper bound "
          "of Eq. S7 in some components) the optimal LP objective is the bound. An incumbent is accepted only if HiGHS "
          "reports a feasible primal solution and its residual and integrality violations are below 10^{−6}. The joint "
          "test certifies only if the summed dual bound plus a margin δ = 10^{−4} kWh is ≤ 0; the HiGHS feasibility "
          "tolerances correspond to less than 2·10^{−6} kWh over the largest component, and the certified tests had "
          "dual bounds far below −δ. The reported dual bounds are valid outer certificates under the stated "
          "feasible-set assumptions. Because the time limit is in wall-clock time, a component stopped at the limit "
          "can end with a different, equally valid dual bound when the run is repeated: in the final rerun the "
          "5,100-min outage component of B^{+}_{5} (statistical tier) found a verified incumbent and a tighter dual "
          "bound (21.59 against 33.71 kWh in the previous run), so B^{+}_{5} fell from 34.25 to "
          f"{ce(TRr['data']['B5'][1])} kWh; no other bound changed by more than 0.04 kWh. The joint tests were then rerun on the same frozen bounds "
          "to log every component: in the month run the same outage component stopped at the time limit without a "
          "valid primal solution in three tests, so its incumbent was rejected and the 5-min tests at 5% (device "
          "tier) and 10% (statistical tier), refuted in the earlier run, are reported as undecided; Δ* and all "
          "decisions for 1–17 September are unchanged. Optimality is established only where the solver closed the gap "
          "within its numerical tolerance (status optimal); an open gap means that optimality was not proven, not "
          "that the bound is loose. The gap-level relaxation manifest (relax_used in revision2.json) and the "
          "per-component logs (solver_log_<period>_<tier>.csv for Q and B, solver_log_phi_<period>_<tier>.csv for "
          "every joint test), checked component by component by s15_verify_results.py (gap-by-gap relaxation levels, "
          "solver status, bound and incumbent validity, test margins, nesting), are produced by the published code and are available "
          "with the data on request.")
rows = []
RWc = RWx["choice"]
for tier, lab in TL:
    R_ = M3w_["M3_joint"][tier].get("R", {})
    for b in (5, 15, 30, 60):
        br = R_.get(str(b))
        rows.append([lab if b == 5 else "", f"{b}", pct(RWc["point"]["TSB"][str(b)]),
                     ce(100 * RWc[tier]["TSB_sup"][str(b)]) + "%",
                     f"{fl(100 * br[0])}–{ce(100 * br[1])}%" if br else "–"])
three_line_table(doc, "**Table S26.** Exact worst-case settlement bias R^{*}_{Δ} = max B/(Q_{1} + B) for 1–17 September "
                      "2026: bracket from the joint test, against the point value and the conservative bound.",
                 ["Tier", "Δ (min)", "TSB, point (M1)", "Bound, Eq. (12) (M2)", "Bracket of R^{*} (M3)"], rows,
                 widths=[2.4, 1.6, 3.0, 3.4, 3.6], font=9,
                 note="The lower end of the bracket is the TSB of a feasible trajectory found by the joint test (a "
                      "witness), the upper end the smallest ε certified by Eq. (13). The search alternates "
                      "Dinkelbach steps from refuting incumbents with bisection and stops when the bracket is "
                      "narrower than 0.5 percentage points or after six tests.")
doc.save(OUT / "Supplementary_Material_TRACE-Flex.docx")

# ============================================================================ Highlights
WS = J("weather_season.json")
tsb60 = [agg[k]["60"]["TSB"] for k in ("adihome", "opsd", "pecan")]
HL = ["Settling shared energy over intervals inflates it by an exact, provable bias",
      f"{100 * min(tsb60):.0f}–{100 * max(tsb60):.0f}% of hourly-settled sharing was phantom in three 1-min datasets",
      "Mixed-integer bounds certify shared energy and its bias under meter gaps",
      "A joint worst-case test gives the longest certified settlement interval",
      "Meter information value: counters and ratings narrow the certified interval"]
for h in HL:
    assert len(h) <= 85, (len(h), h)
d = new_document(line_numbers=False, spacing=1.5)
para(d, "Highlights", bold=True, size=12)
for h in HL:
    p = para(d, "• " + h, align="left")
d.save(OUT / "Highlights.docx")
print("highlights:", [len(h) for h in HL])

# ============================================================================ Cover letter
A = agg["adihome"]
d = new_document(line_numbers=False, spacing=1.15)
for t in ("[Date]", "", "The Editor-in-Chief", "Applied Energy", ""):
    para(d, t, align="left", after=0)
para(d, f"Dear Editor,", align="left")
para(d, f"The manuscript “{TITLE}” is submitted for consideration as a Full Length Research Article in Applied Energy.")
para(d, "Energy communities are paid for the energy their members share, but the shared energy is computed from "
        "meter data that are averaged over settlement intervals and are often incomplete or faulty. Three "
        "contributions are made. First, an exact identity shows that interval settlement inflates shared energy "
        f"by a computable amount: {100 * A['60']['TSB']:.1f}% of hourly-settled sharing in a real 1-min Thai community and "
        f"{100 * agg['pecan']['60']['TSB']:.1f}–{100 * agg['opsd']['60']['TSB']:.1f}% in German and US data had no "
        "synchronous counterpart. Second, mixed-integer programming over nested trust tiers (device ratings, "
        "historical envelopes, neighbour coherence) certifies, jointly, how much sharing the imperfect data "
        "guarantee and how large the settlement bias can be on every trajectory consistent with the meters, with "
        "solver gaps reported. Third, a joint worst-case test of the bias ratio gives the longest settlement interval "
        "that is certified for a stated tolerance, and the value of each meter channel follows from the width of "
        "the certificate it removes.")
para(d, "Supporting analyses show, on a benchmark feeder and conditional on its balanced model, that export "
        "curtailment did not remove shared energy, that physical rules detect field-type register faults, and, in "
        "a weather-driven synthetic scenario built on measured 1-min irradiance, how the bias varies with season and "
        "how it compares with a hypothetical additional 5 kWh battery net of its charging energy. The work is "
        "considered to fit the scope of Applied Energy (energy communities; data analytics for energy problems) "
        "because a certified method is provided for regulators and community operators to separate phantom from "
        "physical sharing, with consequences for tariffs, allocation keys and settlement design. The method is "
        "validated on four datasets from four continents. The code is openly available, and the field data are "
        "available on request.")
para(d, "The manuscript has not been published and is not under consideration elsewhere. All authors approved the "
        "submission and declare no competing interests. Suggested reviewers: [to be added by the authors].")
para(d, "Yours sincerely,", align="left")
para(d, "Thanapon Saengsuwan (corresponding author), on behalf of all authors", align="left")
para(d, "Program in Energy Engineering and Electrical Technology, Faculty of Industrial Technology, Chiang Rai "
        "Rajabhat University, Chiang Rai 57100, Thailand. E-mail: thanapon.sae@crru.ac.th", align="left")
d.save(OUT / "Cover_letter.docx")

# ============================================================================ figure files for submission
order = [("Fig1_framework", "Figure1"), ("Fig2_audit", "Figure2"), ("Fig4_aggregation", "Figure3"),
         ("Fig5_benchmark", "Figure4"), ("Fig3_reconstruction", "Figure5"), ("Fig6_hierarchy", "Figure6"),
         ("Fig7_network", "Figure7"), ("Fig8_economics", "Figure8"), ("Fig9_season_storage", "Figure9"),
         ("Fig10_frontier", "Figure10")]
fd = OUT / "Figures"
fd.mkdir(exist_ok=True)
for src, dst in order:
    for ext in (".png", ".pdf"):
        shutil.copy(FIG / (src + ext), fd / (dst + ext))
print("done")
