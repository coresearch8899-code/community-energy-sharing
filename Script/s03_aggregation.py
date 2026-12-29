"""Step 03 - temporal-aggregation bias of community sharing (Theorem 1; experiments E5, E6, E10).

Datasets: adiHOME (reconstructed, 1 min), OPSD Konstanz (complete days, 1 min), Pecan Street
(1 min, 3 days), Ausgrid (30 min, 300 homes; community-size scaling).
Outputs results/aggregation.json
"""
import numpy as np
import pandas as pd
from common import DATA, save_json, load_opsd, load_pecan, load_ausgrid
import trace_flex as tf

RES_MIN = [1, 5, 15, 30, 60, 1440]
rng = np.random.default_rng(2026)


def metrics(I, X, G, L, step_min, blocks_min, days):
    """I, X, G, L in kW [T, N] at step_min resolution.  Returns per resolution: community shared
    energy Q, bias (exact Theorem-1 value), TSB, sum of house self-consumption SC.
    Bootstrap (day blocks) 95% CI of TSB."""
    S, D = X.sum(1), I.sum(1)
    dt = step_min / 60
    per_day = int(1440 / step_min)
    out = {}
    q_fine_d = np.minimum(S, D).reshape(-1, per_day).sum(1) * dt
    for b in blocks_min:
        if b < step_min or b % step_min:
            continue
        k = b // step_min
        bias, qc, qf = tf.aggregation_bias(S, D, k, dt)
        # per-day coarse values (blocks never cross days for b <= 1440)
        qc_d = np.minimum(S.reshape(-1, k).sum(1), D.reshape(-1, k).sum(1)).reshape(days, -1).sum(1) * dt
        sc_c = sum(tf.sharing(G[:, j], L[:, j], k, dt) for j in range(G.shape[1])) if G is not None else None
        boots = []
        for _ in range(1000):
            ii = rng.integers(0, days, days)
            c, f = qc_d[ii].sum(), q_fine_d[ii].sum()
            boots.append((c - f) / c if c > 0 else np.nan)
        out[str(b)] = {"Q_kWh": qc, "bias_kWh": bias, "TSB": bias / qc if qc > 0 else None,
                       "TSB_ci": [float(np.nanpercentile(boots, 2.5)), float(np.nanpercentile(boots, 97.5))],
                       "SC_sum_kWh": sc_c}
    out["fine_Q_kWh"] = float(np.minimum(S, D).sum() * dt)
    out["export_kWh"] = float(S.sum() * dt)
    out["import_kWh"] = float(D.sum() * dt)
    return out


def adihome():
    r = pd.read_pickle(DATA / "adihome_recon.pkl")
    P = r["P_trace"] / 1000; G = r["G_trace"] / 1000
    I = np.clip(P, 0, None); X = np.clip(-P, 0, None); L = np.clip(G + P, 0, None)
    return metrics(I, X, G, L, 1, RES_MIN, 29)


def opsd():
    h = load_opsd()
    idx = h["R3"].index
    bad = np.zeros(len(idx), bool)
    for d in h.values():
        bad |= d["interp"].values | d[["I", "X", "G"]].isna().any(axis=1).values
        bad |= (d[["I", "X", "G"]] < -1).any(axis=1).values | (d[["I", "X", "G"]] > 30000).any(axis=1).values
    day = idx.floor("D")
    bad_day = pd.Series(bad, index=idx).groupby(day).transform("any").values
    full = pd.Series(1, index=idx).groupby(day).transform("size").values == 1440
    keep = (~bad_day) & full
    ndays = int(keep.sum() / 1440)
    I = np.column_stack([h[k]["I"].values[keep] for k in h]) / 1000
    X = np.column_stack([h[k]["X"].values[keep] for k in h]) / 1000
    G = np.column_stack([h[k]["G"].values[keep] for k in h]) / 1000
    L = np.clip(G + I - X, 0, None)
    m = metrics(I, X, G, L, 1, RES_MIN, ndays)
    m["days"] = ndays
    return m


def pecan():
    h = load_pecan()
    keys = list(h)
    idx = h[keys[0]].index
    n = (len(idx) // 1440) * 1440
    I = np.column_stack([h[k]["I"].values[:n] for k in keys]) / 1000
    X = np.column_stack([h[k]["X"].values[:n] for k in keys]) / 1000
    G = np.column_stack([h[k]["G"].values[:n] for k in keys]) / 1000
    L = np.clip(G + I - X, 0, None)
    I, X, G, L = [np.nan_to_num(a) for a in (I, X, G, L)]
    days = n // 1440
    m = metrics(I, X, G, L, 1, RES_MIN, days)
    # community-size scaling 2..10
    size = {}
    for N in (2, 4, 6, 8, 10):
        vals = []
        for _ in range(50 if N < 10 else 1):
            j = rng.choice(10, N, replace=False)
            S, D = X[:, j].sum(1), I[:, j].sum(1)
            bias, qc, qf = tf.aggregation_bias(S, D, 60, 1 / 60)
            vals.append([bias / qc if qc > 0 else np.nan, qf / max(S.sum() / 60, 1e-9)])
        v = np.array(vals)
        size[str(N)] = {"TSB60_median": float(np.nanmedian(v[:, 0])), "TSB60_p10": float(np.nanpercentile(v[:, 0], 10)),
                        "TSB60_p90": float(np.nanpercentile(v[:, 0], 90)), "shared_over_export": float(np.nanmedian(v[:, 1]))}
    m["size"] = size
    m["days"] = days
    return m


def ausgrid():
    L, G, idx, cust, cap = load_ausgrid("2012-2013")
    P = L - G                                   # kWh per half hour
    I = np.clip(P, 0, None) * 2; X = np.clip(-P, 0, None) * 2   # kW
    days = len(idx) // 48
    m = metrics(I, X, G * 2, L * 2, 30, [30, 60, 1440], days)
    size = {}
    for N in (4, 10, 30, 100, 300):
        vals = []
        for _ in range(100 if N < 300 else 1):
            j = rng.choice(I.shape[1], N, replace=False)
            S, D = X[:, j].sum(1), I[:, j].sum(1)
            b60, q60, q30 = tf.aggregation_bias(S, D, 2, 0.5)
            bday, qday, _ = tf.aggregation_bias(S, D, 48, 0.5)
            vals.append([b60 / q60, bday / qday, q30 / (S.sum() * 0.5), q30 / (D.sum() * 0.5)])
        v = np.array(vals)
        size[str(N)] = {k: [float(np.nanmedian(v[:, c])), float(np.nanpercentile(v[:, c], 5)), float(np.nanpercentile(v[:, c], 95))]
                        for c, k in enumerate(["TSB60", "TSBday", "shared_over_export", "shared_over_import"])}
    m["size"] = size
    m["days"] = days
    m["homes"] = int(I.shape[1])
    # seasonal TSB60 (all 300 homes) by month
    S, D = X.sum(1), I.sum(1)
    mon = idx.month.values
    seas = {}
    for mm in range(1, 13):
        sel = mon == mm
        b, qc, qf = tf.aggregation_bias(S[sel], D[sel], 2, 0.5)
        seas[str(mm)] = b / qc if qc > 0 else None
    m["monthly_TSB60"] = seas
    return m


def main():
    out = {}
    for name, f in (("adihome", adihome), ("opsd", opsd), ("pecan", pecan), ("ausgrid", ausgrid)):
        out[name] = f()
        print(name, {k: (round(v["TSB"], 4) if isinstance(v, dict) and v.get("TSB") is not None else None)
                     for k, v in out[name].items() if isinstance(v, dict) and "TSB" in v})
        if "size" in out[name]:
            print("   size", out[name]["size"])
    save_json(out, "aggregation.json")


if __name__ == "__main__":
    main()
