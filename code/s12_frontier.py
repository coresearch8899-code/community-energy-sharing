"""Step 12 - certified settlement decision frontier (1-17 September 2026).

For each trust tier and tolerance eps, the longest certified settlement interval
    Delta*_cert(eps) = max{Delta in D : U_delta <= eps for every delta <= Delta in the ladder}
where U is the TSB of the point reconstruction (M1, not a certificate), the conservative bound of
Eq. (12) (M2) or the certified upper end of the joint-test bracket of R* (M3, Eq. 13).
Uses results/revision2.json only (no new optimisation).
Outputs figures/Fig10_frontier.(png|pdf) and results/decision_frontier.json
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import RES, FIG
import s08_figures as f8

LADDER = (1, 5, 15, 30, 60)
TIERS = (("hard", "Device"), ("phys", "Empirical"), ("data", "Statistical"))


def bounds(R):
    ch = R["E16_window"]["choice"]; m3 = R["E16b_window"]["M3_joint"]
    out = {"M1": {b: float(ch["point"]["TSB"][str(b)]) for b in LADDER[1:]}}
    for t, _ in TIERS:
        out[f"M2_{t}"] = {b: float(ch[t]["TSB_sup"][str(b)]) for b in LADDER[1:]}
        out[f"M3_{t}"] = {b: float(m3[t]["R"][str(b)][1]) for b in LADDER[1:]}
    return out


def dstar(U, eps):
    """Longest certified interval. TSB is non-decreasing over the nested ladder on every trajectory,
    so a certificate U[b] <= eps at b also certifies every shorter interval: take the largest such b."""
    ok = [b for b in LADDER[1:] if U[b] <= eps]
    return max(ok) if ok else 1


def gains(U2, U3):
    """Tolerance ranges [eps_lo, eps_hi) in which M3 certifies a longer interval than M2.

    Both frontiers are step functions whose steps lie at the bound values themselves, so the
    ranges are evaluated between consecutive bound values and their ends are full-resolution
    bound values (no grid). Reporting must round eps_lo up and eps_hi down."""
    bps = sorted({0.0, *U2.values(), *U3.values()})
    rows = []
    for k, lo in enumerate(bps):
        hi = bps[k + 1] if k + 1 < len(bps) else None
        e = 0.5 * (lo + hi) if hi is not None else lo + 1.0
        d2, d3 = dstar(U2, e), dstar(U3, e)
        if d3 > d2:
            if rows and rows[-1]["from_min"] == d2 and rows[-1]["to_min"] == d3 and rows[-1]["eps_hi"] == lo:
                rows[-1]["eps_hi"] = hi
            else:
                rows.append({"from_min": d2, "to_min": d3, "eps_lo": float(lo), "eps_hi": hi})
    return rows


def main():
    R = json.load(open(RES / "revision2.json", encoding="utf-8"))
    U = bounds(R)
    eps = np.linspace(0, 0.6, 1201)
    res = {"bounds": {k: {str(b): v for b, v in d.items()} for k, d in U.items()}, "gains": {}}
    fig, axs = plt.subplots(1, 3, figsize=(f8.W2, 2.3), sharey=True)
    for k, (ax, (t, lab)) in enumerate(zip(axs, TIERS)):
        for key, name, col, ls in (("M1", "M1 point (not certified)", f8.INK2, (0, (3, 2))),
                                   (f"M2_{t}", "M2 conservative, Eq. (12)", f8.C[1], "-"),
                                   (f"M3_{t}", "M3 joint test, Eq. (13)", f8.C[0], "-")):
            y = [LADDER.index(dstar(U[key], e)) for e in eps]
            ax.step(100 * eps, y, where="post", color=col, ls=ls, lw=1.6 if key != "M1" else 1.2, label=name)
        res["gains"][t] = gains(U[f"M2_{t}"], U[f"M3_{t}"])
        ax.set_yticks(range(len(LADDER))); ax.set_yticklabels([f"{b}" for b in LADDER])
        ax.set_xlim(0, 60); ax.set_xlabel("TSB tolerance ε (%)")
        if k == 0:
            ax.set_ylabel("Longest certified interval Δ* (min)")
        f8.letter(ax, "abc"[k])
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, fontsize=7, handlelength=2.4, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout(w_pad=1.0)
    f8.save(fig, "Fig10_frontier")
    json.dump(res, open(RES / "decision_frontier.json", "w", encoding="utf-8"), indent=1)
    for t, g in res["gains"].items():
        print(t, [(r["from_min"], r["to_min"], round(100 * r["eps_lo"], 2), round(100 * r["eps_hi"], 2)) for r in g])


if __name__ == "__main__":
    main()
