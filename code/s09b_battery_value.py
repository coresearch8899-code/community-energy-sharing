"""Step 09b - energy accounting of the adiHOME 1 battery (E13) for the hypothetical settlement.

Reproduces replicate 0 of the synthetic year of s09 (same random stream; checked against the stored
discharge) and the measured month, and reports the energy drawn from the community surplus for
charging, the energy delivered, the round-trip losses and the initial/final state of charge, so that
the value is computed net of the export revenue forgone by charging:
    V_net = c_I E_dis - c_X E_ch - c_I (SOC_0 - SOC_end)   (the last term: change in stored energy,
                                                              valued at the import tariff)
Outputs results/battery_value.json
"""
import numpy as np
import pandas as pd
import s09_weather_season as s9
import trace_flex as tf
from common import DATA, RES, save_json, load_json

C_I, C_X = 3.88, 2.20


def dispatch(S, D, E, P, eta, soc_min, soc0=0.5, trace=False):
    dt = 1 / 60
    soc = soc0 * E; lo = soc_min * E
    sur = S - D
    ch_in = np.zeros(len(S)); dis = np.zeros(len(S)); socs = np.zeros(len(S) + 1); socs[0] = soc
    for t in range(len(S)):
        x = sur[t]
        if x > 0:
            c = min(x, P, (E - soc) / (eta * dt))
            soc += c * eta * dt; ch_in[t] = c
        elif x < 0:
            d = min(-x, P, (soc - lo) * eta / dt)
            soc -= d / eta * dt; dis[t] = d
        socs[t + 1] = soc
    out = {"E_dis_kWh": float(dis.sum() * dt), "E_ch_kWh": float(ch_in.sum() * dt),
           "SOC0_kWh": float(soc0 * E), "SOCend_kWh": float(soc),
           "round_trip_loss_kWh": float(ch_in.sum() * dt - dis.sum() * dt - (soc - soc0 * E))}
    if trace:
        return out, ch_in, dis, socs
    return out


def check_trace(S, D, ch, dis, socs, E, P, eta, soc_min, soc0=0.5):
    """Minute-level checks of one dispatch trajectory (kW, kWh): SOC recursion, bounds, power limits,
    charging only from surplus and discharging only into deficit, and the summed energy balance."""
    dt = 1 / 60
    sur = S - D
    rec = socs[0] + np.r_[0.0, np.cumsum(ch * eta * dt - dis / eta * dt)]
    tot_in, tot_out = ch.sum() * dt, dis.sum() * dt
    return {
        "minutes": int(len(S)), "days": len(S) / 1440,
        "max_SOC_recursion_error_kWh": float(np.max(np.abs(rec - socs))),
        "SOC_min_kWh": float(socs.min()), "SOC_max_kWh": float(socs.max()),
        "SOC_within_limits": bool(socs.min() >= soc_min * E - 1e-9 and socs.max() <= E + 1e-9),
        "max_power_kW": float(max(ch.max(initial=0), dis.max(initial=0))), "power_within_limit": bool(max(ch.max(initial=0), dis.max(initial=0)) <= P + 1e-9),
        "charge_only_from_surplus": bool(np.all(ch <= np.clip(sur, 0, None) + 1e-9)),
        "discharge_only_into_deficit": bool(np.all(dis <= np.clip(-sur, 0, None) + 1e-9)),
        "no_simultaneous_charge_discharge": bool(not np.any((ch > 0) & (dis > 0))),
        "balance_residual_kWh": float(socs[0] + eta * tot_in - tot_out / eta - socs[-1]),
        "loss_kWh": float(tot_in - tot_out - (socs[-1] - socs[0])),
        "loss_share_of_charge": float((tot_in - tot_out - (socs[-1] - socs[0])) / tot_in) if tot_in > 0 else 0.0,
        "expected_loss_share_if_cycled": float(1 - eta ** 2),
        "equivalent_full_cycles": float(tot_out / (E * (1 - soc_min))),
    }


def value(d):
    v_gross = (C_I - C_X) * d["E_dis_kWh"]
    v_net = C_I * d["E_dis_kWh"] - C_X * d["E_ch_kWh"] + C_I * (d["SOCend_kWh"] - d["SOC0_kWh"])
    return {**d, "value_gross_THB": v_gross, "value_net_THB": v_net}


def main():
    loads = s9.load_days()
    st, _ = s9.station()
    days = st.driver.groupby(st.index.normalize()).first()
    days = days[days != "none"]
    sub = st[st.index.normalize().isin(days.index)]
    irr = sub.irr_pu.fillna(0).values
    S0, D0, _, _ = s9.community(irr, loads, len(days))
    stored = load_json("weather_season.json") if (RES / "weather_season.json").exists() else {}
    res = {"tariff_THB_per_kWh": {"import": C_I, "export": C_X}, "battery": s9.BATT}
    d_, ch_, dis_, socs_ = dispatch(S0, D0, trace=True, **s9.BATT)
    res["synthetic_year"] = value(d_)
    res["synthetic_year_minute_checks"] = check_trace(S0, D0, ch_, dis_, socs_, **s9.BATT)
    try:
        res["synthetic_year"]["check_stored_discharge_kWh"] = stored["storage"]["synthetic_annual"]["battery_added"]
    except (KeyError, TypeError):
        pass
    rec = pd.read_pickle(DATA / "adihome_recon.pkl")
    P = rec["P_trace"] / 1000
    Sm, Dm = np.clip(-P, 0, None).sum(1), np.clip(P, 0, None).sum(1)
    d_, ch_, dis_, socs_ = dispatch(Sm, Dm, trace=True, **s9.BATT)
    res["adihome_month"] = value(d_)
    res["adihome_month_minute_checks"] = check_trace(Sm, Dm, ch_, dis_, socs_, **s9.BATT)
    print(res, flush=True)
    save_json(res, "battery_value.json")


if __name__ == "__main__":
    main()
