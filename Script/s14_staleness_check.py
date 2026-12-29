"""Step 14 - empirical counter staleness per house, channel and logging regime (check of Eq. 6).

For every counter, the energy that the logged power accumulates while the counter stays unchanged
(acc_t, reset at each counter increment) is the amount by which a reading can lag. A counter that
tracks power within its resolution q has acc <= q (plus gain error); a register refreshed every
10 min lags by up to 10 min of energy. The anchor of a gap uses two readings, so its worst-case
lag error is bounded by the largest acc at either end, and the certificate is valid if
    tau = 2q + 0.01 E + s  >=  acc(a) + acc(b).
The check reports, per house, channel and regime (before / after the regime change of
adiHOME 1 and 3), the 99.9th percentile and maximum of acc, the run length of unchanged readings,
and compares max(acc) against the per-end tolerance q + s/2 used by the certificate.
Outputs results/staleness_check.json and results/staleness_check.csv
"""
import json
import numpy as np
import pandas as pd
from common import DATA, RES

REGIME = {"H1": pd.Timestamp("2026-09-19 13:29"), "H3": pd.Timestamp("2026-09-21 17:29")}
QUANTUM = {"H1": 100, "H2": 10, "H3": 100, "H4": 10}                  # Wh, as in s02
SERVICE_W, RATED_W, REFRESH_MIN = 15000.0, 5610.0, 10
STALE = {"CI": SERVICE_W * REFRESH_MIN / 60, "CX": RATED_W * REFRESH_MIN / 60, "CG": RATED_W * REFRESH_MIN / 60}
STALE_HOUSES = ("H1", "H3")                                            # houses whose allowance is s > 0 after regime


def acc_series(C, e):
    """Energy accumulated (Wh) since the last counter change, over consecutive valid minutes."""
    dc = C.diff()
    acc = np.zeros(len(C)); run = np.zeros(len(C), int)
    a = 0.0; r = 0
    for k in range(len(C)):
        if not (np.isfinite(dc.iat[k]) and np.isfinite(e.iat[k])):
            a = 0.0; r = 0
        elif dc.iat[k] != 0:
            a = 0.0; r = 0
        else:
            a += e.iat[k]; r += 1 if e.iat[k] > 5 / 60 else 0
        acc[k] = a; run[k] = r
    return pd.Series(acc, C.index), pd.Series(run, C.index)


def main():
    clean = pd.read_pickle(DATA / "adihome_clean.pkl")
    audit = json.load(open(RES / "audit_adihome.json", encoding="utf-8"))
    rows = []
    for h in ("H1", "H2", "H3", "H4"):
        d = clean[h] if isinstance(clean, dict) else clean.loc[h]
        d = d["frame"] if isinstance(d, dict) and "frame" in d else d
        I = d.P.clip(lower=0) / 60; X = (-d.P).clip(lower=0) / 60; G = d.G.clip(lower=0) / 60
        for c, e in (("CI", I), ("CX", X), ("CG", G)):
            if d[c].notna().sum() == 0:
                continue
            g = audit[h]["counter_gain_raw"][c]["median"] or 1.0
            g = g * audit[h]["counter_scale_applied"][c] if abs(np.log10(g)) > 0.5 else g
            acc, run = acc_series(d[c] / g, e)
            cut = REGIME.get(h)
            for reg, m in (("before", d.index < cut if cut is not None else np.ones(len(d), bool)),
                           ("after", d.index >= cut if cut is not None else np.zeros(len(d), bool))):
                if m.sum() == 0:
                    continue
                a = acc[m]; r = run[m]
                s = STALE[c] if (h in STALE_HOUSES and reg == "after") else 0.0
                per_end = QUANTUM[h] + s / 2
                # days with any lag beyond the per-end tolerance
                over = a > per_end
                rows.append({"house": h, "channel": c, "regime": reg, "minutes": int(m.sum()),
                             "acc_p999_Wh": float(np.nanpercentile(a, 99.9)), "acc_max_Wh": float(np.nanmax(a)),
                             "run_max_min": int(r.max()), "q_Wh": QUANTUM[h], "s_Wh": s,
                             "per_end_tol_Wh": per_end, "minutes_over_tol": int(over.sum()),
                             "days_over_tol": sorted({str(t.date()) for t in a.index[over]}),
                             "first_over": str(a.index[over][0]) if over.any() else None})
    df = pd.DataFrame(rows)
    df.drop(columns=["days_over_tol"]).to_csv(RES / "staleness_check.csv", index=False)
    json.dump(rows, open(RES / "staleness_check.json", "w", encoding="utf-8"), indent=1)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(df.drop(columns=["days_over_tol"]))
    for r in rows:
        if r["minutes_over_tol"]:
            print(r["house"], r["channel"], r["regime"], "days over tol:", r["days_over_tol"])


if __name__ == "__main__":
    main()
