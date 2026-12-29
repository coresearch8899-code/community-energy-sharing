"""Step 09 - seasonal extension, mechanism and storage (E11-E13).

E11  A one-year, 1-min synthetic community for Chiang Mai: four 5-kWp PV systems driven by the measured 1-min
     irradiance of a Chiang Mai station (Aug 2024 - Aug 2025; plane-of-sensor irradiance GI, with the station PV
     plant output as fallback driver where GI is missing) and each house's own measured September-2026 load days,
     resampled by day (bootstrap).  Monthly TSB for 5/15/30/60 min and daily settlement.
E12  Mechanism: daily TSB60 against the daily variability index (VI) and clearness of the irradiance.
E13  Storage: Corollary 1 (interval settlement = virtual lossless storage cycled within each interval) and the
     sharing that a real 5 kWh battery (as installed in adiHOME 1) could add with community-aware dispatch.
Representativeness: ERA5 hourly ssrd/tcc (2021-2025) and NASA POWER daily ALLSKY (2022) at the site.
Output: results/weather_season.json, data/synthetic_year.pkl
"""
import glob
import os
import numpy as np
import pandas as pd
import pvlib
import xarray as xr
from scipy.stats import spearmanr
from common import DATA, RES, WORK, save_json, SITE_LAT, SITE_LON
import trace_flex as tf

rng = np.random.default_rng(7)
KWP, INV = 5.0, 5.0          # kWp and inverter AC limit per house (kW)
PR = 0.85                    # performance ratio (base); sensitivity 0.75 / 0.95
NREP = 30
BLOCKS = {"5": 5, "15": 15, "30": 30, "60": 60, "day": 1440}
BATT = dict(E=5.0, P=5.0, eta=0.95, soc_min=0.1)   # adiHOME 1 battery: 5 kWh, 5 kW (user-confirmed)
ERA = os.getenv("TRACE_FLEX_ERA5", str(WORK / "ext" / "era5"))            # hourly ERA5 single-level NetCDF files
POWER = os.getenv("TRACE_FLEX_POWER", str(WORK / "ext" / "nasa_power"))   # NASA POWER regional files


# ----------------------------------------------------------------------------- inputs
def load_days():
    """Per house: list of complete 1-min load days (kW) from September 2026."""
    c = pd.read_pickle(DATA / "adihome_clean.pkl")
    out = {}
    for h, d in c.items():
        L = d.L.where(~d.missing).clip(lower=0) / 1000
        days = []
        for day, s in L.groupby(L.index.date):
            if len(s) == 1440 and s.isna().mean() < 0.02:
                days.append(s.interpolate(limit_direction="both").values)
        out[h] = np.array(days)
    return out


def station():
    st = pd.read_pickle(DATA / "station_1min.pkl")
    loc = pvlib.location.Location(SITE_LAT, SITE_LON, tz="Asia/Bangkok")
    idx = st.index.tz_localize("Asia/Bangkok")
    cs = loc.get_clearsky(idx, model="ineichen")["ghi"].values
    el = loc.get_solarposition(idx)["apparent_elevation"].values
    st["cs"], st["elev"] = cs, el
    # Plant output as per-unit driver: normalise by its 99.9th percentile (plant peak)
    pk = np.nanpercentile(st.Pac, 99.9)
    st["pac_pu"] = (st.Pac / pk).clip(0, 1.2)
    # Per-day driver: GI if >=95% of daylight minutes present, else plant output, else skip
    day = st.index.normalize()
    dl = st.elev > 0
    gi_ok = st.GI.notna()[dl].groupby(day[dl]).mean() >= 0.95
    pac_ok = st.Pac.notna()[dl].groupby(day[dl]).mean() >= 0.95
    drv = pd.Series("none", index=gi_ok.index)
    drv[pac_ok] = "Pac"; drv[gi_ok] = "GI"
    st["driver"] = drv.reindex(day).values
    gi = st.GI.clip(lower=0).interpolate(limit=10)
    st["irr_pu"] = np.where(st.driver == "GI", gi / 1000, np.where(st.driver == "Pac", st.pac_pu, np.nan))
    st.loc[st.elev < -1, "irr_pu"] = 0.0
    return st, pk


# ----------------------------------------------------------------------------- core
def sharing_levels(S, D, n_days):
    """S, D: [T] kW at 1 min over whole days.  Returns Q (kWh) per level, per day."""
    T = len(S)
    out = {}
    q1 = np.minimum(S, D).reshape(n_days, 1440).sum(1) / 60
    out["1"] = q1
    for k, b in BLOCKS.items():
        Sb = S.reshape(-1, b).sum(1); Db = D.reshape(-1, b).sum(1)
        out[k] = np.minimum(Sb, Db).reshape(n_days, -1).sum(1) / 60
    return out


def community(irr_pu, load_days_by_house, n_days, pr=PR):
    pv = np.minimum(KWP * pr * irr_pu, INV)
    S = np.zeros(len(irr_pu)); D = np.zeros(len(irr_pu))
    Ltot = 0.0
    for h, days in load_days_by_house.items():
        pick = rng.integers(0, len(days), n_days)
        L = days[pick].ravel()
        net = L - pv
        S += np.clip(-net, 0, None); D += np.clip(net, 0, None)
        Ltot += L.sum() / 60
    return S, D, pv, Ltot


def battery_dispatch(S, D, E, P, eta, soc_min, soc0=0.5):
    """Community-aware battery at 1 min: charge from net surplus, discharge into net deficit (kW in, kWh out)."""
    dt = 1 / 60
    soc = soc0 * E; lo = soc_min * E
    surplus = S - D
    delivered = np.zeros(len(S))
    for t in range(len(S)):
        x = surplus[t]
        if x > 0:
            ch = min(x, P, (E - soc) / (eta * dt))
            soc += ch * eta * dt
        elif x < 0:
            dis = min(-x, P, (soc - lo) * eta / dt)
            soc -= dis / eta * dt
            delivered[t] = dis
    return delivered.sum() * dt, delivered


# ----------------------------------------------------------------------------- reanalysis
def era5_site():
    lat, lon = round(SITE_LAT * 4) / 4, round(SITE_LON * 4) / 4
    rows = []
    for v in ("ssrd", "tcc"):
        for f in sorted(glob.glob(f"{ERA}\\{v}\\era5_{v}_TH_*.nc")):
            with xr.open_dataset(f) as d:
                s = d[v].sel(latitude=lat, longitude=lon, method="nearest").to_series()
            rows.append(s.rename(v))
    ss = pd.concat([r for r in rows if r.name == "ssrd"]).sort_index()
    tc = pd.concat([r for r in rows if r.name == "tcc"]).sort_index()
    ss = ss[~ss.index.duplicated()]; tc = tc[~tc.index.duplicated()]
    # ssrd: hourly accumulation (J m-2) -> W m-2 hourly mean; time UTC -> UTC+7
    ghi = (ss / 3600.0).clip(lower=0)
    ghi.index = ghi.index + pd.Timedelta("7h")
    tc.index = tc.index + pd.Timedelta("7h")
    return ghi, tc, (lat, lon)


def power_site():
    f = glob.glob(f"{POWER}\\ALLSKY_SFC_SW_DWN\\*S13_N21*2022.nc")
    if not f:
        return None
    with xr.open_dataset(f[0]) as d:
        s = d["ALLSKY_SFC_SW_DWN"].interp(lat=SITE_LAT, lon=SITE_LON).to_series()
    return s   # kWh m-2 day-1


def main():
    loads = load_days()
    st, pk = station()
    res = {"inputs": {"load_days": {h: int(len(v)) for h, v in loads.items()}, "plant_peak_kW": float(pk),
                      "KWP": KWP, "INV": INV, "PR": PR, "battery": BATT}}
    days = st.driver.groupby(st.index.normalize()).first()
    days = days[days != "none"]
    sel = st.index.normalize().isin(days.index)
    sub = st[sel]
    n_days = len(days)
    irr = sub.irr_pu.fillna(0).values
    month = sub.index.to_period("M")
    mon_of_day = days.index.to_period("M")
    res["inputs"]["days_GI"] = int((days == "GI").sum()); res["inputs"]["days_Pac"] = int((days == "Pac").sum())

    # ---- E11: bootstrap replicates
    reps = []
    for r in range(NREP):
        S, D, pv, Lt = community(irr, loads, n_days)
        q = sharing_levels(S, D, n_days)
        reps.append(pd.DataFrame(q, index=days.index))
        if r == 0:
            S0, D0, pv0 = S, D, pv
    # monthly TSB (ratio of sums) per replicate
    mon = {}
    for m in sorted(set(mon_of_day)):
        msk = mon_of_day == m
        row = {"days": int(msk.sum()), "driver": days[msk].value_counts().to_dict(),
               "insolation_kWh_m2_day": float(sub.irr_pu[month == m].sum() / 60 / msk.sum())}
        for k in BLOCKS:
            v = [1 - q.loc[msk, "1"].sum() / q.loc[msk, k].sum() for q in reps]
            row[f"TSB{k}"] = [float(np.median(v)), float(np.percentile(v, 5)), float(np.percentile(v, 95))]
        row["Q1_kWh_per_day"] = float(np.median([q.loc[msk, "1"].mean() for q in reps]))
        row["PV_kWh_per_day"] = float(pv0[np.repeat(msk, 1440)].sum() / 60 / msk.sum())
        mon[str(m)] = row
    res["monthly"] = mon
    ann = {}
    for k in BLOCKS:
        v = [1 - q["1"].sum() / q[k].sum() for q in reps]
        ann[f"TSB{k}"] = [float(np.median(v)), float(np.percentile(v, 5)), float(np.percentile(v, 95))]
    res["annual"] = ann
    # GI vs Pac driver bias on days with both
    both = []
    for dday in days.index[days == "GI"]:
        s = st.loc[dday: dday + pd.Timedelta("1439min")]
        if s.Pac.notna().mean() > 0.95:
            both.append(dday)
    if both:
        msk = st.index.normalize().isin(both)
        s = st[msk]
        g_pu = (s.GI.clip(lower=0).interpolate(limit=10) / 1000).fillna(0).values
        p_pu = s.pac_pu.fillna(0).values
        g_pu[s.elev.values < -1] = 0; p_pu[s.elev.values < -1] = 0
        tg, tp = [], []
        for r in range(10):
            state = rng.bit_generator.state
            S, D, _, _ = community(g_pu, loads, len(both)); qg = sharing_levels(S, D, len(both))
            rng.bit_generator.state = state
            S, D, _, _ = community(p_pu, loads, len(both)); qp = sharing_levels(S, D, len(both))
            tg.append(1 - qg["1"].sum() / qg["60"].sum()); tp.append(1 - qp["1"].sum() / qp["60"].sum())
        res["driver_bias"] = {"days": len(both), "TSB60_GI": float(np.median(tg)), "TSB60_Pac": float(np.median(tp)),
                              "corr_1min": float(np.corrcoef(g_pu[s.elev.values > 5], p_pu[s.elev.values > 5])[0, 1])}
    # PR sensitivity (annual TSB60, 10 reps)
    sens = {}
    for pr in (0.75, 0.85, 0.95):
        v = []
        for r in range(10):
            S, D, _, _ = community(irr, loads, n_days, pr=pr); q = sharing_levels(S, D, n_days)
            v.append(1 - q["1"].sum() / q["60"].sum())
        sens[str(pr)] = float(np.median(v))
    res["PR_sensitivity_TSB60"] = sens

    # ---- E12: mechanism (daily)
    qm = sum(reps) / len(reps)
    tsb60_d = 1 - qm["1"] / qm["60"]
    dl = sub.elev > 5
    d_idx = sub.index.normalize()
    gi = sub.irr_pu * 1000
    dg = gi.diff().abs(); dcs = sub.cs.diff().abs()
    vi = (np.sqrt(dg ** 2 + 1)[dl].groupby(d_idx[dl]).sum() / np.sqrt(dcs ** 2 + 1)[dl].groupby(d_idx[dl]).sum())
    kt = gi[dl].groupby(d_idx[dl]).sum() / sub.cs[dl].groupby(d_idx[dl]).sum()
    dd = pd.DataFrame({"TSB60": tsb60_d, "VI": vi, "Kt": kt, "driver": days}).dropna()
    dd = dd[np.isfinite(dd.TSB60)]
    g = dd[dd.driver == "GI"]
    rs_vi = spearmanr(g.VI, g.TSB60); rs_kt = spearmanr(g.Kt, g.TSB60)
    res["mechanism"] = {"n_days": int(len(g)), "spearman_VI": [float(rs_vi.statistic), float(rs_vi.pvalue)],
                        "spearman_Kt": [float(rs_kt.statistic), float(rs_kt.pvalue)],
                        "TSB60_by_VI_tercile": {str(k): float(v) for k, v in
                                                g.groupby(pd.qcut(g.VI, 3, labels=["low", "mid", "high"]), observed=True).TSB60.median().items()}}
    dd.to_pickle(DATA / "synthetic_days.pkl")
    # where in the day does the hourly phantom occur?  (measured adiHOME and synthetic replicate 0)
    def phantom_by_hour(S, D, idx_local):
        Sb, Db = S.reshape(-1, 60), D.reshape(-1, 60)
        Pp = np.clip(Sb - Db, 0, None).sum(1); Nn = np.clip(Db - Sb, 0, None).sum(1)
        ph = np.minimum(Pp, Nn) / 60
        hr = idx_local[::60].hour
        return pd.Series(ph, index=hr).groupby(level=0).sum() / ph.sum()
    rec0 = pd.read_pickle(DATA / "adihome_recon.pkl")
    Pm0 = rec0["P_trace"] / 1000
    ph_m = phantom_by_hour(np.clip(-Pm0, 0, None).sum(1), np.clip(Pm0, 0, None).sum(1), rec0["index"])
    ph_s = phantom_by_hour(S0, D0, sub.index)
    shoulder = lambda s: float(s.reindex([6, 7, 8, 16, 17, 18], fill_value=0).sum())
    res["mechanism"]["phantom_share_by_hour_adihome"] = {int(k): float(v) for k, v in ph_m.items()}
    res["mechanism"]["phantom_share_by_hour_synthetic"] = {int(k): float(v) for k, v in ph_s.items()}
    res["mechanism"]["shoulder_share_adihome"] = shoulder(ph_m)
    res["mechanism"]["shoulder_share_synthetic"] = shoulder(ph_s)
    res["mechanism"]["midday_share_adihome"] = float(ph_m.reindex(range(9, 16), fill_value=0).sum())
    res["mechanism"]["midday_share_synthetic"] = float(ph_s.reindex(range(9, 16), fill_value=0).sum())

    # ---- E13: storage
    rec = pd.read_pickle(DATA / "adihome_recon.pkl")
    P = rec["P_trace"] / 1000
    Sm, Dm = np.clip(-P, 0, None).sum(1), np.clip(P, 0, None).sum(1)
    Q1 = tf.sharing(Sm, Dm, 1, 1 / 60); Q60 = tf.sharing(Sm, Dm, 60, 1 / 60); Qd = tf.sharing(Sm, Dm, 1440, 1 / 60)
    dq, _ = battery_dispatch(Sm, Dm, **BATT)
    batt = {"adihome_month": {"Q1": Q1, "phantom60": Q60 - Q1, "phantom_day": Qd - Q1, "battery_added": dq}}
    # corollary check: ideal within-interval storage reproduces Q_Delta exactly (numerical identity)
    ideal = {}
    for b in (15, 60, 1440):
        Sb, Db = Sm.reshape(-1, b), Dm.reshape(-1, b)
        Pp = np.clip(Sb - Db, 0, None).sum(1); Nn = np.clip(Db - Sb, 0, None).sum(1)
        ideal[str(b)] = float(Q1 + np.minimum(Pp, Nn).sum() / 60)
    batt["corollary_check"] = {"ideal_storage": ideal, "Q15": tf.sharing(Sm, Dm, 15, 1 / 60), "Q60": Q60, "Qday": Qd}
    # battery size sweep on the measured month
    sweep = {}
    for E in (2.5, 5.0, 10.0, 20.0):
        sweep[str(E)] = battery_dispatch(Sm, Dm, E=E, P=E, eta=0.95, soc_min=0.1)[0]   # 1C, as the 5 kWh/5 kW unit
    batt["size_sweep_adihome"] = sweep
    # synthetic year, replicate 0
    dq_y, deliv = battery_dispatch(S0, D0, **BATT)
    q0 = sharing_levels(S0, D0, n_days)
    bm = {}
    for m in sorted(set(mon_of_day)):
        msk = mon_of_day == m
        mm = np.repeat(msk, 1440)
        bm[str(m)] = {"battery_added": float(deliv[mm].sum() / 60), "phantom60": float(q0["60"][msk].sum() - q0["1"][msk].sum()),
                      "phantom_day": float(q0["day"][msk].sum() - q0["1"][msk].sum()), "Q1": float(q0["1"][msk].sum())}
    batt["synthetic_monthly"] = bm
    batt["synthetic_annual"] = {"battery_added": float(dq_y), "phantom60": float(q0["60"].sum() - q0["1"].sum()),
                                "phantom_day": float(q0["day"].sum() - q0["1"].sum()), "Q1": float(q0["1"].sum()),
                                "days": n_days}
    res["storage"] = batt

    # ---- representativeness: ERA5 and NASA POWER
    ghi, tcc, cell = era5_site()
    e_m = ghi.resample("MS").mean() * 24 / 1000          # kWh m-2 day-1
    t_m = tcc.resample("MS").mean()
    bad = e_m.index[e_m < 0.5]                           # months missing in the download (zero-filled)
    e_m = e_m.drop(bad); t_m = t_m.drop([b for b in bad if b in t_m.index])
    clim = pd.DataFrame({"ins": e_m, "tcc": t_m})
    clim["mon"] = clim.index.month
    cstats = clim.groupby("mon").agg(ins_mean=("ins", "mean"), ins_min=("ins", "min"), ins_max=("ins", "max"),
                                     tcc_mean=("tcc", "mean"))
    rep = {}
    st_gi_m = st.GI.clip(lower=0).groupby(st.index.to_period("M")).agg(["mean", lambda s: s.notna().mean()])
    st_gi_m.columns = ["mean", "cover"]
    for m, row in st_gi_m.iterrows():
        ts = m.to_timestamp()
        if ts not in e_m.index or row["cover"] < 0.8:
            continue
        rep[str(m)] = {"station_kWh_m2_day": float(row["mean"] * 24 / 1000), "era5_same_month": float(e_m[ts]),
                       "era5_2021_2025_mean": float(cstats.loc[ts.month, "ins_mean"]),
                       "era5_2021_2025_range": [float(cstats.loc[ts.month, "ins_min"]), float(cstats.loc[ts.month, "ins_max"])],
                       "era5_tcc_same_month": float(t_m[ts])}
    # hourly agreement station vs ERA5 (GI days)
    sh = st.GI.clip(lower=0).resample("h").mean()
    j = pd.concat([sh, ghi], axis=1, keys=["st", "era"]).dropna()
    j = j[(j.st > 0) | (j.era > 0)]
    res["era5"] = {"cell": cell, "monthly_vs_station": rep,
                   "climatology": {int(k): {c: float(v) for c, v in r.items()} for k, r in cstats.iterrows()},
                   "hourly_r": float(np.corrcoef(j.st, j.era)[0, 1]), "hourly_n": int(len(j)),
                   "sep_2021_2025": {str(y): float(e_m[pd.Timestamp(f"{y}-09-01")]) for y in range(2021, 2026)
                                     if pd.Timestamp(f"{y}-09-01") in e_m.index},
                   "tcc_sep_2021_2025": {str(y): float(t_m[pd.Timestamp(f"{y}-09-01")]) for y in range(2021, 2026)
                                         if pd.Timestamp(f"{y}-09-01") in t_m.index}}
    pw = power_site()
    if pw is not None:
        pm = pw.resample("MS").mean()
        e22 = e_m[(e_m.index.year == 2022)]
        res["nasa_power_2022"] = {"monthly": {str(k.month): float(v) for k, v in pm.items()},
                                  "era5_2022": {str(k.month): float(v) for k, v in e22.items()},
                                  "mean_ratio_era5_over_power": float((e22.values / pm.values).mean())}
    save_json(res, "weather_season.json")
    pd.to_pickle({"monthly": mon, "storage": batt}, DATA / "synthetic_year.pkl")
    print(pd.DataFrame({m: {k: (v[0] if isinstance(v, list) else v) for k, v in r.items() if k.startswith("TSB") or k in ("days", "insolation_kWh_m2_day")}
                        for m, r in mon.items()}).T.round(3).to_string())
    print("annual", {k: round(v[0], 3) for k, v in ann.items()})
    print("driver bias", res.get("driver_bias")); print("PR", sens); print("mech", res["mechanism"])
    print("storage", {k: v for k, v in batt.items() if k != "synthetic_monthly"})
    print("era5", {k: v for k, v in res["era5"].items() if k not in ("climatology",)})
    print("power", res.get("nasa_power_2022"))


if __name__ == "__main__":
    main()
