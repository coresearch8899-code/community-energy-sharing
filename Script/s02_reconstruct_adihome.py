"""Step 02 - reconstruction (Phase 3) and certified sharing interval (Phase 4) for adiHOME 1-4.

Outputs
  data/adihome_recon.pkl         reconstructed P, G (TRACE-Flex and energy-balance baseline)
  results/recon_adihome.json     monthly energies, interval [Q-, Q+], component statistics
"""
import time
import numpy as np
import pandas as pd
from common import DATA, SITE_LAT, SITE_LON, SITE_TZ, save_json, load_json
from pipeline import Community, clear_sky_shape, solar_elevation
import trace_flex as tf

REGIME = {"H1": pd.Timestamp("2026-09-19 13:29"), "H3": pd.Timestamp("2026-09-21 17:29")}
# device tier, key "hard" (device ratings): 5 kW-class inverters clip at 5.5 kW AC (plateau observed at adiHOME 2, 4)
# + 2 % metering tolerance; hybrid battery inverter of adiHOME 1: 5 kW; deliberately loose service limit
RATED_W = 5500 * 1.02
BATT_W = 5000.0
SERVICE_W = 15000.0


def build():
    clean = pd.read_pickle(DATA / "adihome_clean.pkl")
    audit = load_json("audit_adihome.json")
    frames, unknown = {}, {}
    gains = {"CI": [], "CX": [], "CG": []}
    for h, d in clean.items():
        d = d.copy()
        # generation counter after the logging-regime change disagrees with the power channel
        # (gain 0.73-0.97): it is not used as an anchor there (channel kept as power-only)
        if h in REGIME:
            d.loc[d.index >= REGIME[h], "CG"] = np.nan
        frames[h] = d
        unknown[h] = (d["missing"] | d["P"].isna() | d["G"].isna()).values
        for ch in gains:
            g = audit[h]["counter_gain_raw"][ch]["median"]
            sc = audit[h]["counter_scale_applied"][ch]
            gains[ch].append(g * sc if g else 1.0)
    idx = frames["H1"].index
    shape = clear_sky_shape(idx, SITE_LAT, SITE_LON, SITE_TZ)
    elev = solar_elevation(idx, SITE_LAT, SITE_LON, SITE_TZ)
    reg = [idx.get_loc(REGIME[h]) if h in REGIME else len(idx) for h in frames]
    g1 = frames["H1"]["G"]; night_h1 = 1.1 * float(g1[(elev < -1.0) & (g1.index >= REGIME["H1"])].max())
    com = Community(frames, unknown, shape, env_factor=1.35,
                    quantum=[100, 10, 100, 10],          # Wh, conservative per house
                    gain=gains,
                    stale_wh=[900, 0, 900, 0],         # 10-min register refresh at full power (after regime change)
                    elev=elev, regime_idx=reg,
                    night_gen=[night_h1, 0, 0, 0],     # H1 generator channel carries battery discharge after 19 Sep
                    rated=[RATED_W] * 4, service=[SERVICE_W] * 4,
                    storage_rated=[BATT_W, 0, 0, 0])
    return com, gains


def main():
    com, gains = build()
    # envelope check on observed data
    exceed = np.nanmean(com.G > com.Gmax, axis=0)
    print("share of observed G above envelope:", np.round(exceed, 5))
    com.set_tier("data")
    t = time.time()
    Pt, Gt, st = com.reconstruct("trace")
    Pe, Ge, st2 = com.reconstruct("eb")
    print("recon done", round(time.time() - t, 1), "s; statuses:", pd.Series(st).value_counts().to_dict())
    out = {"P_trace": Pt, "G_trace": Gt, "P_eb": Pe, "G_eb": Ge, "unknown": com.unk, "houses": com.h,
           "index": com.idx, "Gmax": com.Gmax, "shape": com.shape}
    pd.to_pickle(out, DATA / "adihome_recon.pkl")
    # monthly energies per house (kWh)
    en = {}
    for j, h in enumerate(com.h):
        P = Pt[:, j]; G = Gt[:, j]
        L = G + P
        I = np.clip(P, 0, None); X = np.clip(-P, 0, None)
        sc = np.minimum(G, np.clip(L, 0, None))
        en[h] = {"G_kWh": G.sum() / 60e3, "I_kWh": I.sum() / 60e3, "X_kWh": X.sum() / 60e3,
                 "L_kWh": L.sum() / 60e3, "SC_kWh": sc.sum() / 60e3,
                 "SCR": sc.sum() / max(G.sum(), 1), "SSR": sc.sum() / max(L.sum(), 1),
                 "unknown_min": int(com.unk[:, j].sum())}
        # counter-based check where independent counters exist
        print(h, {k: round(v, 3) if isinstance(v, float) else v for k, v in en[h].items()})
    I = np.clip(Pt, 0, None); X = np.clip(-Pt, 0, None)
    S, D = X.sum(1) / 1000, I.sum(1) / 1000
    Q1 = tf.sharing(S, D, 1)
    Ie = np.clip(Pe, 0, None); Xe = np.clip(-Pe, 0, None)
    Q1_eb = tf.sharing(Xe.sum(1) / 1000, Ie.sum(1) / 1000, 1)
    t = time.time()
    iv_data = com.interval(time_limit=600, verbose=True)
    com.set_tier("phys")
    iv = com.interval(time_limit=600, verbose=True)
    print("U_data interval", round(iv_data["Q_minus"], 3), round(iv_data["Q_plus"], 3))
    print("interval", round(iv["Q_minus"], 3), round(iv["Q_plus"], 3), "point", round(Q1, 3), "eb", round(Q1_eb, 3),
          "known part", round(iv["Q_known"], 3), round(time.time() - t, 1), "s")
    comp = pd.DataFrame(iv["components"], columns=["s", "e", "lo", "hi", "st_lo", "st_hi", "gap", "relax"])
    comp["len"] = comp.e - comp.s + 1
    # point estimate inside each component, for width/position diagnostics
    comp["point"] = [tf.sharing(S[s:e + 1], D[s:e + 1], 1) for s, e in zip(comp.s, comp.e)]
    print(comp.sort_values("len", ascending=False).head(8).to_string())
    comp_d = pd.DataFrame(iv_data["components"], columns=["s", "e", "lo", "hi", "st_lo", "st_hi", "gap", "relax"])
    comp["lo_data"] = comp_d["lo"].values; comp["hi_data"] = comp_d["hi"].values; comp["relax_data"] = comp_d["relax"].values
    res = {"interval_data": {k: v for k, v in iv_data.items() if k != "components"}, "energies": en, "Q1_trace_kWh": Q1, "Q1_eb_kWh": Q1_eb, "interval": {k: v for k, v in iv.items() if k != "components"},
           "components": comp.to_dict(orient="list"), "gains": {k: list(v) for k, v in gains.items()},
           "envelope_exceed_share": exceed.tolist(),
           "status_counts": pd.Series(st).value_counts().to_dict()}
    save_json(res, "recon_adihome.json")


if __name__ == "__main__":
    main()
