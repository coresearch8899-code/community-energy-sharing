"""Step 05b - worst-case network tests for the adiHOME community on the N1 benchmark feeder.

Extends the export test of s05 (every house at its rated AC output, zero house load) with
  (i)  the opposite extreme of the device tier (key "hard"): every house importing at its 15 kW service limit
       (power factor 0.97), no PV, background loads as profiled, testing under-voltage and
       forward-flow thermal loading;
  (ii) slack-voltage sensitivity (+-0.02 pu at the MV source) for both extremes.
Voltages and loadings come from the nonlinear backward/forward sweep (validated against
pandapower in s05), not from the linearised model used for the monotonicity argument.
Outputs results/network_worstcase.json
"""
import numpy as np
import pandas as pd
import simbench as sb
from common import DATA, save_json, SITE_LAT, SITE_LON, SITE_TZ
from network import Feeder
from pipeline import solar_elevation

PF_TAN = np.tan(np.arccos(0.97))
RATED = 5500 * 1.02
SERVICE = 15000.0


def main():
    fd = Feeder("1-LV-rural1--0-sw")
    net = fd.net
    prof = sb.get_absolute_values(net, profiles_instead_of_study_cases=True)
    pl = prof[("load", "p_mw")]; ql = prof[("load", "q_mvar")]
    t15 = pd.date_range("2016-01-01", periods=len(pl), freq="15min")
    sel = (t15 >= "2016-09-01") & (t15 < "2016-09-30")
    pl = pl.loc[sel].values * 1e6; ql = ql.loc[sel].values * 1e6
    r = pd.read_pickle(DATA / "adihome_recon.pkl")
    elev = solar_elevation(r["index"], SITE_LAT, SITE_LON, SITE_TZ)
    n15 = len(elev) // 15
    sun15 = np.asarray(elev)[:n15 * 15].reshape(n15, 15).max(1)[:len(pl)] > -1.0
    pl, ql = pl[:len(sun15)], ql[:len(sun15)]          # 15-min steps suffice: inputs are 15-min held
    T = len(sun15)
    host = np.argsort(-fd.dist)[:4]
    nb = len(fd.buses)
    v_nom = fd.v0
    res = {"v0_nominal_pu": v_nom}
    for case in ("export", "import"):
        for dv in (-0.02, 0.0, 0.02):
            fd.v0 = v_nom + dv
            Pl = np.zeros((T, nb)); Ql = np.zeros((T, nb)); PV = np.zeros((T, nb))
            for li, b in enumerate(fd.load_bus):
                bi = fd.pos[b]
                if li in host:
                    j = list(host).index(li)
                    if case == "export":
                        PV[:, bi] += np.where(sun15, RATED, 5000.0 if j == 0 else 0.0)
                    else:
                        Pl[:, bi] += SERVICE; Ql[:, bi] += PF_TAN * SERVICE
                else:                                       # background loads as profiled
                    Pl[:, bi] += pl[:, li]; Ql[:, bi] += ql[:, li]
            o = fd.run(Pl, Ql, PV, vmax=1.10, curtail=False)
            fwd = ~o["rev0"]
            res[f"{case}_dv{dv:+.2f}"] = {
                "Vmax_pu": float(o["Vm0"].max()), "Vmin_pu": float(o["Vm0"][:, 1:].min()),
                "max_loading": float(o["load0"].max()),
                "max_forward_loading": float(np.where(fwd, o["load0"], 0).max()),
                "steps_V_above_105": int((o["Vm0"].max(1) > 1.05).sum()),
                "steps_V_below_095": int((o["Vm0"][:, 1:].min(1) < 0.95).sum()),
                "steps_V_below_090": int((o["Vm0"][:, 1:].min(1) < 0.90).sum()),
                "steps_overload": int((o["load0"] > 1).any(1).sum()), "steps": int(T)}
            print(case, dv, res[f"{case}_dv{dv:+.2f}"], flush=True)
    fd.v0 = v_nom
    save_json(res, "network_worstcase.json")


if __name__ == "__main__":
    main()
