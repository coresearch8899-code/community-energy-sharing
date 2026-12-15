"""Step 08 - figures (600 dpi PNG + vector PDF). Panel letters only, no panel titles."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from common import DATA, RES, FIG, load_json

plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.linewidth": 0.6, "axes.edgecolor": "#666666",
                     "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666",
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5, "lines.linewidth": 1.6, "axes.axisbelow": True})
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2 = "#191919", "#666666"
W1, W2 = 3.5, 7.2   # single / double column width (in)


def letter(ax, s, x=-0.14, y=1.04):
    ax.text(x, y, f"({s})", transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left", color=INK)


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=600, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


# --------------------------------------------------------------------------- Fig 1 framework
def fig1():
    fig, ax = plt.subplots(figsize=(W2, 2.9))
    ax.set_xlim(0, 100); ax.set_ylim(0, 40); ax.axis("off")
    def box(x, y, w, h, title, body, col):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc="white", ec=col, lw=1.2))
        ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=7.5, fontweight="bold", color=INK)
        ax.text(x + w / 2, y + h - 6.0, body, ha="center", va="top", fontsize=6.3, color=INK2, linespacing=1.25)
    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.9))
    box(1, 23, 18, 16, "Meter channels", "net power P\ngenerator power G\nimport, export and\ngeneration counters\n(1 min, imperfect)", C[0])
    box(22, 23, 18, 16, "Forensic audit", "gaps, register aliasing,\nsentinels, x10 scale,\nprovenance (derived vs\nindependent counters),\nregime changes", C[0])
    box(43, 23, 17, 16, "Reconstruction", "counter-anchored\nsequential heuristic,\nneighbour PV prior,\ndiurnal load prior,\nreliability weights", C[1])
    box(63, 23, 16, 16, "Trust tiers", "U_dev: counters,\nratings, physics\n$\\supseteq$ U_emp: + history\n$\\supseteq$ U_stat: + neigh-\nbour coherence", C[2])
    box(82, 23, 17, 16, "Certificates", "[Q-, Q+] of sharing\n[B-, B+] of the\nsettlement bias,\njoint TSB test\n(MILP, HiGHS)", C[2])
    for x in (19.4, 40.4, 60.4, 79.4):
        arrow(x, 31, x + 2.4, 31)
    # hierarchy
    levels = [("Level 1", "apparent: settled per\n15 min, 60 min or day", C[4]),
              ("Level 2", "synchronous:\n1-min min(S, D)", C[0]),
              ("Level 3", "network-deliverable:\nvoltage + thermal limits", C[1]),
              ("Level 4", "certified network-\ndeliverable floor over U", C[2])]
    for i, (t, b, col) in enumerate(levels):
        x = 3 + i * 25
        box(x, 1, 20, 12, t, b, col)
        if i < 3:
            ax.text(x + 22.5, 7, "\u2265", ha="center", va="center", fontsize=12, color=INK)
    ax.text(50, 17.6, "Theorem 1 (exact aggregation bias)   Prop. 2 (gaps act as local coarsening)   Prop. 3 (nested trust tiers)   Prop. 4 (curtailment loss identity)",
            ha="center", va="center", fontsize=6.4, color=INK, style="italic")
    save(fig, "Fig1_framework")


# --------------------------------------------------------------------------- Fig 2 audit
def fig2():
    clean = pd.read_pickle(DATA / "adihome_clean.pkl")
    audit = load_json("audit_adihome.json")
    from common import load_adihome_raw
    fig = plt.figure(figsize=(W2, 4.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15], hspace=0.45, wspace=0.28)
    ax = fig.add_subplot(gs[0, :])
    for j, h in enumerate(["H1", "H2", "H3", "H4"]):
        d = clean[h]
        bad = (d["missing"] | d["flag_any"]).values
        t = (d.index - d.index[0]).total_seconds().values / 86400
        ax.fill_between(t, j - 0.38, j + 0.38, where=~bad, color=C[0], lw=0, step="mid")
        ax.fill_between(t, j - 0.38, j + 0.38, where=bad, color=C[7], lw=0, step="mid")
        ax.text(29.3, j, f"{100 * audit[h]['gaps']['completeness']:.2f}%", va="center", fontsize=7, color=INK)
    for h, day, lab in (("H1", 18.56, "H1 regime change"), ("H3", 20.73, "H3 regime change")):
        jj = ["H1", "H2", "H3", "H4"].index(h)
        ax.plot([day, day], [jj - 0.45, jj + 0.45], color=INK, lw=1.0)
    ax.set_yticks(range(4)); ax.set_yticklabels(["adiHOME 1", "adiHOME 2", "adiHOME 3", "adiHOME 4"])
    ax.set_xlim(0, 29); ax.set_xlabel("Day of September 2026"); ax.grid(False)
    ax.set_xticks(range(0, 30, 2)); ax.set_xticklabels([str(i + 1) for i in range(0, 30, 2)])
    ax.plot([], [], color=C[0], lw=6, label="valid record"); ax.plot([], [], color=C[7], lw=6, label="missing or faulty")
    ax.plot([], [], color=INK, lw=1, label="logging-regime change")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=3)
    letter(ax, "a", -0.08, 1.02)
    # (b) cross-register alias in raw data of H2
    ax = fig.add_subplot(gs[1, 0])
    raw = load_adihome_raw(2).loc["2026-09-01 10:30":"2026-09-01 11:05"]
    t = np.arange(len(raw))
    ax.plot(t, raw.CG / 1000, color=C[0], marker="o", ms=2.5, lw=0.8, label="generation counter CG")
    ax.plot(t, raw.CI / 10000, color=C[1], marker="o", ms=2.5, lw=0.8, label="import counter CI / 10")
    ax.plot(t, raw.CX / 1000, color=C[2], marker="o", ms=2.5, lw=0.8, label="export counter CX")
    ax.set_yscale("log"); ax.set_ylabel("Counter reading (kWh)"); ax.set_xlabel("Minutes after 10:30, 1 Sep 2026 (adiHOME 2)")
    ii = int(np.where((raw.CG.values / 1000) < 2000)[0][0]) - 1
    ax.annotate("CG = CI/10\n(register alias)", xy=(t[ii + 1], raw.CG.iloc[ii + 1] / 1000), xytext=(t[ii + 1] + 3, 1700),
                fontsize=6.5, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    ax.legend(loc="center right", fontsize=6.3, bbox_to_anchor=(1.0, 0.62))
    letter(ax, "b")
    # (c) daily counter-to-power gain
    ax = fig.add_subplot(gs[1, 1])
    for j, h in enumerate(["H1", "H2", "H3", "H4"]):
        g = audit[h]["daily_G_gain"]
        days = np.arange(len(g)) + 1
        v = np.array([x if x is not None else np.nan for x in g.values()])
        ax.plot(days, v, marker="o", ms=2.6, lw=1.0, color=C[j], label=f"adiHOME {j + 1}")
    ax.axhline(1, color=INK2, lw=0.6, ls="--")
    ax.set_ylabel("Counter / integrated power (CG)"); ax.set_xlabel("Day of September 2026")
    ax.legend(ncol=2, fontsize=6.3, loc="upper left")
    letter(ax, "c", -0.24)
    save(fig, "Fig2_audit")


# --------------------------------------------------------------------------- Fig 3 reconstruction in the long gap
def fig3():
    r = pd.read_pickle(DATA / "adihome_recon.pkl")
    from s02_reconstruct_adihome import build
    com, _ = build()
    com.set_tier("data")
    idx = r["index"]
    sl = (idx >= "2026-09-17 12:00") & (idx < "2026-09-22 00:00")
    t = (idx[sl] - idx[sl][0]).total_seconds() / 3600
    fig, axs = plt.subplots(2, 1, figsize=(W2, 4.0), sharex=True)
    for k, (ax, j) in enumerate(zip(axs, (1, 3))):
        unk = r["unknown"][sl, j]
        ax.fill_between(t, 0, com.Gmax[sl, j] / 1000, where=unk, color=C[2], alpha=0.18, lw=0, label="PV envelope in U_data")
        ax.fill_between(t, com.Gmin[sl, j] / 1000, com.Gmax[sl, j] / 1000, where=unk, color=C[2], alpha=0.35, lw=0,
                        label="PV coherence band")
        ax.plot(t, np.where(~unk, r["G_trace"][sl, j], np.nan) / 1000, color=C[0], lw=0.8, label="measured generation")
        ax.plot(t, np.where(unk, r["G_trace"][sl, j], np.nan) / 1000, color=C[1], lw=0.8, label="reconstructed generation")
        ax.plot(t, -np.where(unk, np.clip(-r["P_trace"][sl, j], 0, None), np.nan) / 1000, color=C[6], lw=0.7,
                label="reconstructed export (negative)")
        ax.plot(t, -np.where(~unk, np.clip(-r["P_trace"][sl, j], 0, None), np.nan) / 1000, color=INK2, lw=0.6,
                label="measured export (negative)")
        ax.set_ylabel(f"adiHOME {j + 1} (kW)")
        letter(ax, "ab"[k], -0.07, 1.0)
    axs[0].legend(ncol=3, fontsize=6.3, loc="upper center", bbox_to_anchor=(0.5, 1.33))
    axs[1].set_xlabel("Hours from 12:00, 17 September 2026")
    save(fig, "Fig3_reconstruction")


# --------------------------------------------------------------------------- Fig 4 aggregation
def fig4():
    a = load_json("aggregation.json")
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.8))
    ax = axs[0]
    names = {"adihome": "adiHOME (TH, 4 homes)", "opsd": "OPSD (DE, 5 homes)", "pecan": "Pecan Street (US, 10 homes)",
             "ausgrid": "Ausgrid (AU, 300 homes)"}
    for k, (ds, lab) in enumerate(names.items()):
        bs = [b for b in ("5", "15", "30", "60") if b in a[ds] and a[ds][b]["TSB"] is not None and int(b) > (30 if ds == "ausgrid" else 1)]
        x = [int(b) for b in bs]; y = [100 * a[ds][b]["TSB"] for b in bs]
        lo = [100 * a[ds][b]["TSB_ci"][0] for b in bs]; hi = [100 * a[ds][b]["TSB_ci"][1] for b in bs]
        ax.plot(x, y, marker="o", ms=4, color=C[k], label=lab)
        ax.fill_between(x, lo, hi, color=C[k], alpha=0.15, lw=0)
    ax.set_xscale("log"); ax.set_xticks([5, 15, 30, 60]); ax.set_xticklabels(["5", "15", "30", "60"])
    ax.set_xlabel("Settlement interval (min)"); ax.set_ylabel("Temporal sharing bias, TSB (%)")
    ax.legend(fontsize=6.3, loc="upper left")
    letter(ax, "a")
    ax = axs[1]
    p = a["pecan"]["size"]; g = a["ausgrid"]["size"]
    n = [int(k) for k in p]; y = [100 * p[k]["TSB60_median"] for k in p]
    ax.plot(n, y, marker="o", ms=4, color=C[2], label="Pecan Street, 60 min vs 1 min")
    ax.fill_between(n, [100 * p[k]["TSB60_p10"] for k in p], [100 * p[k]["TSB60_p90"] for k in p], color=C[2], alpha=0.15, lw=0)
    n = [int(k) for k in g]; y = [100 * g[k]["TSB60"][0] for k in g]
    ax.plot(n, y, marker="s", ms=4, color=C[3], label="Ausgrid, 60 min vs 30 min")
    ax.fill_between(n, [100 * g[k]["TSB60"][1] for k in g], [100 * g[k]["TSB60"][2] for k in g], color=C[3], alpha=0.15, lw=0)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Community size (homes)"); ax.set_ylabel("TSB (%)")
    ax.legend(fontsize=6.3, loc="lower left")
    letter(ax, "b")
    fig.tight_layout()
    save(fig, "Fig4_aggregation")


# --------------------------------------------------------------------------- Fig 5 benchmark
def fig5():
    d = pd.read_csv(RES / "fault_injection.csv")
    b = d[(d.tag == "block") & d.method.isin(["LI", "KS", "XGB", "EB", "TRACE"])].copy()
    b["L"] = b.length.clip(upper=480)
    bins = [5, 15, 30, 60, 120, 240, 480]
    b["Lb"] = pd.cut(b.L, [0, 7, 20, 45, 90, 180, 360, 1e9], labels=bins).astype(int)
    labs = {"LI": "linear interpolation", "KS": "Kalman smoother", "XGB": "XGBoost", "EB": "energy balance",
            "TRACE": "TRACE-Flex"}
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.6))
    for k, m in enumerate(labs):
        s = b[b.method == m].groupby("Lb")
        axs[0].plot(bins, s.mae_P.mean().reindex(bins) / 1000, marker="o", ms=3, color=C[k], label=labs[m])
        axs[1].plot(bins, s.Q_err.apply(lambda x: np.mean(np.abs(x)) * 1000).reindex(bins), marker="o", ms=3, color=C[k])
    for ax in axs:
        ax.set_xscale("log"); ax.set_xticks(bins); ax.set_xticklabels([str(x) for x in bins], fontsize=6.5)
        ax.minorticks_off()
        ax.set_xlabel("Gap length (min)")
    axs[0].set_ylabel("MAE of net power (kW)"); axs[1].set_ylabel("Mean |error| of shared energy (Wh)")
    axs[1].set_yscale("log")
    axs[0].legend(fontsize=6.0, loc="lower right")
    iv = d[(d.tag == "block") & d.method.str.startswith("interval")].copy()
    iv["Lb"] = pd.cut(iv.length, [0, 7, 20, 45, 90, 180, 360, 1e9], labels=bins).astype(int)
    iv["w"] = (iv.Q_hi - iv.Q_lo) * 1000
    for k, (m, lab) in enumerate((("interval_phys", "U_emp"), ("interval_data", "U_stat"))):
        s = iv[iv.method == m]
        w = s.groupby("Lb").w.mean().reindex(bins)
        axs[2].plot(bins, w, marker="o", ms=3, color=C[5 + k],
                    label=f"{lab} width ({100 * s.covered.mean():.1f}% covered)")
    s = b[b.method == "TRACE"].groupby("Lb")
    axs[2].plot(bins, s.Q_err.apply(lambda x: np.mean(np.abs(x)) * 1000).reindex(bins), ls="--", marker="o", ms=3,
                color=C[4], label="TRACE-Flex |error|")
    axs[2].set_yscale("log")
    axs[2].set_ylabel("Shared energy (Wh)")
    axs[2].legend(fontsize=5.8, loc="lower right")
    for ax, l in zip(axs, "abc"):
        letter(ax, l, -0.2)
    fig.tight_layout()
    save(fig, "Fig5_benchmark")


# --------------------------------------------------------------------------- Fig 6 hierarchy
def fig6():
    e = load_json("econ_carbon.json")
    lv = e["levels_kWh"]; cq = e["certified_kWh"]
    fig, ax = plt.subplots(figsize=(W1, 2.8))
    names = ["L1 hourly", "L1 15 min", "L2 synchronous", "L3 network", "L4 certified"]
    vals = [lv["60min"], lv["15min"], lv["1min"], lv["1min"], cq["Q_minus_phys"]]
    cols = [C[4], C[4], C[0], C[1], C[2]]
    x = np.arange(len(names))
    ax.bar(x, vals, width=0.6, color=cols, edgecolor="white", linewidth=1)
    for xi, v in zip(x, vals):
        ax.text(xi - (0.17 if xi == 2 else 0), v + 1.2, f"{v:.1f}", ha="right" if xi == 2 else "center", fontsize=7, color=INK)
    ax.errorbar([2], [lv["1min"]], yerr=[[lv["1min"] - cq["Q_minus_data"]], [cq["Q_plus_data"] - lv["1min"]]],
                fmt="none", ecolor=INK, capsize=3, lw=0.8)
    ax.text(2.33, cq["Q_plus_data"], f"U_stat upper {cq['Q_plus_data']:.1f}", fontsize=6.3, color=INK2, va="center")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=25, ha="right")
    ax.set_ylabel("Community shared energy, 1-29 Sep (kWh)")
    ax.text(0.02, 0.97, f"daily settlement (L1): {lv['day']:.0f} kWh", transform=ax.transAxes, fontsize=6.5, va="top", color=INK2)
    ax.set_ylim(0, max(cq["Q_plus_data"], lv["60min"]) * 1.15)
    save(fig, "Fig6_hierarchy")


# --------------------------------------------------------------------------- Fig 7 network
def fig7():
    n = load_json("network.json")
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.6))
    for k, (net, ks, lab) in enumerate((("N1", [1, 2, 3, 4], "N1: adiHOME on 1-LV-rural1, 1 min"),
                                       ("N2", [1, 2, 3], "N2: 99 Ausgrid homes on 1-LV-rural2, 30 min"))):
        axs[0].plot(ks, [n[net][f"vmax1.10_k{x}"]["Vmax_pu"] for x in ks], marker="o", ms=4, color=C[k], label=lab)
    axs[0].axhline(1.05, color=C[7], lw=0.8, ls="--"); axs[0].axhline(1.10, color=C[7], lw=0.8, ls=":")
    axs[0].text(1.0, 1.052, "1.05 pu", fontsize=6.3, color=INK2); axs[0].text(1.0, 1.102, "1.10 pu", fontsize=6.3, color=INK2)
    axs[0].set_xlabel("PV multiplier k"); axs[0].set_ylabel("Maximum voltage without curtailment (pu)")
    axs[0].legend(fontsize=6.3, loc="upper left", bbox_to_anchor=(0.0, 0.93))
    ks = [1, 2, 3]
    cur = [n["N2"][f"vmax1.05_k{x}"]["curtailed_kWh"] / 1000 for x in ks]
    l2 = [n["N2"][f"vmax1.05_k{x}"]["L2_sync_kWh"] / 1000 for x in ks]
    l3 = [n["N2"][f"vmax1.05_k{x}"]["L3_network_kWh"] / 1000 for x in ks]
    xx = np.arange(3)
    axs[1].bar(xx - 0.2, l2, 0.38, color=C[0], label="L2 synchronous sharing", edgecolor="white")
    axs[1].bar(xx + 0.2, l3, 0.38, color=C[1], label="L3 network-deliverable sharing", edgecolor="white")
    axs[1].plot(xx, cur, marker="D", ms=4, color=C[7], lw=1.2, label="PV export curtailed (1.05 pu + thermal)")
    axs[1].set_xticks(xx); axs[1].set_xticklabels([f"k = {x}" for x in ks])
    axs[1].set_ylabel("Energy per year, N2 (MWh)"); axs[1].legend(fontsize=6.3, loc="upper left")
    for ax, l in zip(axs, "ab"):
        letter(ax, l, -0.24)
    fig.tight_layout()
    save(fig, "Fig7_network")


# --------------------------------------------------------------------------- Fig 8 economics
def fig8():
    e = load_json("econ_carbon.json")
    f = 365 / e["params"]["days"]
    lv = e["levels_kWh"]
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.6))
    lab = ["15 min", "60 min", "day"]
    ph = [(lv[k] - lv["1min"]) * f for k in ("15min", "60min", "day")]
    lo = [(lv[k] - lv["1min"]) * (e["params"]["c_I_range"][0] - e["params"]["c_X"]) * f for k in ("15min", "60min", "day")]
    hi = [(lv[k] - lv["1min"]) * (e["params"]["c_I_range"][1] - e["params"]["c_X"]) * f for k in ("15min", "60min", "day")]
    base = [(lv[k] - lv["1min"]) * (e["params"]["c_I"] - e["params"]["c_X"]) * f for k in ("15min", "60min", "day")]
    real = lv["1min"] * (e["params"]["c_I"] - e["params"]["c_X"]) * f
    x = np.arange(3)
    axs[0].bar(x, base, 0.55, color=C[4], edgecolor="white", label="phantom credit (base tariff)")
    axs[0].errorbar(x, base, yerr=[np.array(base) - lo, np.array(hi) - base], fmt="none", ecolor=INK, capsize=3, lw=0.8)
    axs[0].axhline(real, color=C[0], lw=1.2, label="value of synchronous sharing")
    axs[0].set_yscale("log"); axs[0].set_xticks(x); axs[0].set_xticklabels(lab)
    axs[0].set_xlabel("Settlement interval"); axs[0].set_ylabel("THB per year (4-home community)")
    axs[0].legend(fontsize=6.3, loc="upper left")
    t = e["TSB"]
    names = {"adihome": "adiHOME", "opsd": "OPSD", "pecan": "Pecan", "ausgrid": "Ausgrid*"}
    xx = np.arange(4)
    for k, b in enumerate(("15", "60")):
        vals = [100 * (t[d].get(b) or 0) for d in names]
        axs[1].bar(xx + (k - 0.5) * 0.38, vals, 0.36, color=C[k], edgecolor="white", label=f"{b}-min settlement")
    axs[1].set_xticks(xx); axs[1].set_xticklabels(list(names.values()))
    axs[1].set_ylabel("Phantom share of settled sharing (%)"); axs[1].legend(fontsize=6.3)
    for ax, l in zip(axs, "ab"):
        letter(ax, l, -0.17)
    fig.tight_layout()
    save(fig, "Fig8_economics")


# --------------------------------------------------------------------------- Fig 9 season, mechanism, storage
def fig9():
    w = load_json("weather_season.json")
    a = load_json("aggregation.json")["adihome"]
    mon = w["monthly"]
    ms = list(mon)
    x = np.arange(len(ms))
    lab = [pd.Period(m).strftime("%b\n%y") if i in (0, len(ms) - 1) or pd.Period(m).month == 1 else pd.Period(m).strftime("%b")
           for i, m in enumerate(ms)]
    fig, axs = plt.subplots(2, 2, figsize=(W2, 5.0))
    ax = axs[0, 0]
    for k, (key, nm) in enumerate((("TSB60", "60 min"), ("TSB15", "15 min"), ("TSB5", "5 min"))):
        med = np.array([100 * mon[m][key][0] for m in ms])
        lo = np.array([100 * mon[m][key][1] for m in ms]); hi = np.array([100 * mon[m][key][2] for m in ms])
        ax.fill_between(x, lo, hi, color=C[k], alpha=0.18, lw=0)
        ax.plot(x, med, marker="o", ms=3, color=C[k], label=f"{nm} (synthetic year)")
    js = ms.index("2024-09")
    for k, (key, b) in enumerate((("TSB60", "60"), ("TSB15", "15"), ("TSB5", "5"))):
        ax.plot([js + 0.25], [100 * a[b]["TSB"]], marker="D", ms=4.5, color=C[k], mec="white", mew=0.8,
                label="adiHOME, Sep 2026 (measured)" if k == 0 else None, ls="none")
    ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=6.5)
    ax.set_ylabel("TSB (%)"); ax.set_ylim(0, 60)
    ax.legend(fontsize=6.0, loc="upper right", ncol=2)
    letter(ax, "a", -0.13)
    ax = axs[0, 1]
    dd = pd.read_pickle(DATA / "synthetic_days.pkl")
    g = dd[dd.driver == "GI"]
    ax.scatter(g.Kt, 100 * g.TSB60, s=7, color=C[0], alpha=0.55, lw=0, label="day (station irradiance)")
    rs = w["mechanism"]["spearman_Kt"][0]
    ax.text(0.03, 0.95, f"Spearman ρ = {rs:.2f}", transform=ax.transAxes, fontsize=7, va="top", color=INK)
    ax.set_xlabel("Daily clearness (plane-of-array irradiance / clear-sky GHI)"); ax.set_ylabel("Daily TSB, 60 min (%)")
    letter(ax, "b", -0.13)
    ax = axs[1, 0]
    hm = w["mechanism"]["phantom_share_by_hour_adihome"]; hs = w["mechanism"]["phantom_share_by_hour_synthetic"]
    hrs = np.arange(5, 20)
    ax.bar(hrs - 0.2, [100 * hm.get(str(h), 0) for h in hrs], 0.4, color=C[0], edgecolor="white", label="adiHOME, Sep 2026")
    ax.bar(hrs + 0.2, [100 * hs.get(str(h), 0) for h in hrs], 0.4, color=C[1], edgecolor="white", label="synthetic year")
    ax.set_xticks(hrs[::2]); ax.set_xlabel("Hour of day (start of settlement hour)")
    ax.set_ylabel("Share of hourly phantom sharing (%)"); ax.legend(fontsize=6.3, loc="upper center")
    letter(ax, "c", -0.13)
    ax = axs[1, 1]
    sm = w["storage"]["synthetic_monthly"]
    ph = [sm[m]["phantom60"] for m in ms]; bt = [sm[m]["battery_added"] for m in ms]
    ax.bar(x - 0.2, ph, 0.4, color=C[4], edgecolor="white", label="hourly phantom sharing")
    ax.bar(x + 0.2, bt, 0.4, color=C[2], edgecolor="white", label="added by a 5 kWh battery")
    ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=6.5)
    ax.set_ylabel("Energy per month (kWh)"); ax.set_ylim(0, 200); ax.legend(fontsize=6.3, loc="upper left", ncol=2)
    letter(ax, "d", -0.13)
    fig.tight_layout()
    save(fig, "Fig9_season_storage")


if __name__ == "__main__":
    import sys
    todo = sys.argv[1:] or ["1", "2", "3", "4", "5", "6", "7", "8", "9"]
    for k in todo:
        globals()["fig" + k]()
