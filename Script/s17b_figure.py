"""Step 17b - Fig. 10: identifiability experiments E20-E22 (600 dpi PNG + vector PDF, panel letters only)."""
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import RES, FIG

plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.linewidth": 0.6, "axes.edgecolor": "#666666",
                     "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666",
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5, "lines.linewidth": 1.6,
                     "axes.axisbelow": True})
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK = "#191919"
LAB = {"M1": "M1 random blocks", "M2": "M2 one outage", "M3": "M3 net sign changes", "M4": "M4 PV peak",
       "M5": "M5 import peak", "M6a": "M6a all meters, independent", "M6b": "M6b all meters, joint"}
ARCH = [("none", "no counters"), ("C", "boundary counters"), ("A60", "meter totals 60 min"),
        ("A15", "meter totals 15 min"), ("D60", "community net 60 min"), ("D15", "community net 15 min"),
        ("D1", "community net 1 min"), ("A15+D1", "A15 + D1")]


def letter(ax, s, x=-0.18, y=1.03):
    ax.text(x, y, f"({s})", transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left", color=INK)


def main(tier="phys"):
    d = pd.read_csv(RES / "e20_position.csv")
    d = d[(d.pattern != "base") & (d.tier == tier) & (d.relax_Q == 0) & d.bounds_valid]
    a = pd.read_csv(RES / "e21_architecture.csv")
    a["key"] = a.dataset + a.d0.astype(str) + a.r.astype(str) + a.pattern
    a = a[a.groupby("key").bounds_valid.transform("all")]          # complete cases, as in the summary
    ev = json.load(open(RES / "identifiability_experiments.json", encoding="utf-8"))["E22_evidence"]["data"]
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 3.5), gridspec_kw={"width_ratios": [1.0, 1.25, 1.0]})
    # (a) position versus amount
    ax = axs[0]
    for k, p in enumerate(LAB):
        g = d[d.pattern == p].groupby("r").W_rel.median()
        g = g[g > 0]
        ax.plot(100 * g.index, 100 * g.values, marker="o", ms=3, lw=1.2, color=C[k], label=LAB[p])
    ax.set_xlabel("Missing share r of each affected meter (%)")
    ax.set_ylabel("Added certified width / $Q_1$ (%)")
    ax.set_yscale("log")
    ax.set_xticks([1, 5, 10, 20, 30])
    ax.legend(fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, handlelength=1.6,
              columnspacing=0.8)
    letter(ax, "a")
    # (b) metering architectures, linear axis; the off-scale bar of "no counters" is labelled
    ax = axs[1]
    xmax = 130
    for k, (pat, lab) in enumerate((("M2", "one-meter outage (M2)"), ("M6b", "joint outage (M6b)"))):
        sub = a[a.pattern == pat].pivot_table(index="key", columns="arch", values="added_width")
        share = np.array([100 * np.median(sub[x] / sub["C"].clip(lower=1e-9)) if x in sub else np.nan
                          for x, _ in ARCH])
        y = np.arange(len(ARCH)) + (k - 0.5) * 0.38
        ax.barh(y, np.minimum(share, xmax), height=0.36, color=C[k], label=lab)
        for yy, v in zip(y, share):
            if v > xmax:
                ax.text(xmax - 2, yy, f"{v:.0f}%", fontsize=5.5, color="white", va="center", ha="right")
    ax.set_yticks(np.arange(len(ARCH)))
    ax.set_yticklabels([l for _, l in ARCH], fontsize=6.5)
    ax.invert_yaxis()
    ax.set_xlim(0, xmax)
    ax.axvline(100, color="#666666", lw=0.6, ls=":")
    ax.set_xlabel("Added width, % of boundary counters")
    ax.legend(fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1)
    letter(ax, "b", x=-0.62)
    # (c) settlement records versus certified worst-case over-credit
    ax = axs[2]
    off = {"5": (4, -8), "15": (4, 3), "30": (2, -12), "60": (-5, 0)}
    for b in ("5", "15", "30", "60"):
        f = ev["fixed"][b]
        ax.scatter(f["records_per_meter"] / 1000, f["worst_excess_kWh"], color=C[2], s=16, zorder=3)
        ax.annotate(f"{b} min", (f["records_per_meter"] / 1000, f["worst_excess_kWh"]), fontsize=6,
                    xytext=off[b], textcoords="offset points", ha="right" if b == "60" else "left", va="center" if b == "60" else "baseline")
    for e in ("0.05", "0.1", "0.2"):
        v = ev["evidence"][e]
        ax.scatter(v["records_per_meter"] / 1000, v["worst_excess_kWh"], color=C[6], marker="D", s=16, zorder=3)
        ax.annotate(f"ε = {100 * float(e):.0f}%", (v["records_per_meter"] / 1000, v["worst_excess_kWh"]),
                    fontsize=6, xytext=(-5, 0), textcoords="offset points", ha="right", va="center")
    ax.scatter([], [], color=C[2], s=16, label="fixed interval")
    ax.scatter([], [], color=C[6], marker="D", s=16, label="evidence-dependent (ex post)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.2, 80)
    ax.set_xlabel("Records per meter (thousands)")
    ax.set_ylabel("Certified worst-case over-credit (kWh)")
    ax.legend(fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1)
    letter(ax, "c")
    fig.tight_layout(w_pad=1.0)
    fig.savefig(FIG / "Fig11_identifiability.png", dpi=600, bbox_inches="tight")
    fig.savefig(FIG / "Fig11_identifiability.pdf", bbox_inches="tight")
    print("saved Fig11_identifiability")


if __name__ == "__main__":
    main()
