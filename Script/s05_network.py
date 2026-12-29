"""Step 05 - network-constrained (Level-3) sharing on SimBench LV benchmark feeders (E8).

N1: adiHOME community (reconstructed 1-min profiles) at the four most remote load buses of
    1-LV-rural1 (160 kVA), background SimBench load profiles (1-29 Sep 2016, 15-min held),
    PV multipliers k = 1..4, voltage limits 1.10 and 1.05 pu.
N2: 99 Ausgrid homes (2012-13, 30-min) on 1-LV-rural2 (250 kVA), k = 1..3.
Outputs results/network.json
"""
import numpy as np
import pandas as pd
import simbench as sb
from common import DATA, save_json, load_ausgrid, SITE_LAT, SITE_LON, SITE_TZ
from network import Feeder
from pipeline import solar_elevation
import trace_flex as tf

PF_TAN = np.tan(np.arccos(0.97))


def levels(net_W, dt_h, settle_blocks):
    """Community sharing levels from house net power [T, N] (W, +import)."""
    I = np.clip(net_W, 0, None) / 1000; X = np.clip(-net_W, 0, None) / 1000
    S, D = X.sum(1), I.sum(1)
    out = {"L2_sync_kWh": tf.sharing(S, D, 1, dt_h)}
    for name, b in settle_blocks.items():
        out[f"L1_{name}_kWh"] = tf.sharing(S, D, b, dt_h)
    out["export_kWh"] = float(S.sum() * dt_h); out["import_kWh"] = float(D.sum() * dt_h)
    return out


def margin(PV, PVc, net_W, dt_h=1 / 60):
    """Proposition 3 check: curtailment c_t vs community net surplus (S_t - D_t)^+ (kW), and the
    exact curtailment-loss identity  Q_before - Q_after = sum_t [c_t - (S_t - D_t)^+]^+ dt."""
    c = (PV - PVc).sum(1) / 1000
    S = np.clip(-net_W, 0, None).sum(1) / 1000; D = np.clip(net_W, 0, None).sum(1) / 1000
    act = c > 1e-6
    net_c = net_W + (PV - PVc)
    Sa = np.clip(-net_c, 0, None).sum(1) / 1000; Da = np.clip(net_c, 0, None).sum(1) / 1000
    loss = float((np.minimum(S, D) - np.minimum(Sa, Da)).sum() * dt_h)
    pred = float(np.clip(c - np.clip(S - D, 0, None), 0, None).sum() * dt_h)
    return {"curtail_steps": int(act.sum()), "min_margin_kW": float(((S - D) - c)[act].min()) if act.any() else None,
            "sharing_loss_kWh": loss, "loss_identity_kWh": pred}


def grid_stats(out, dt_h):
    ld0, ld, rev0 = out["load0"], out["load"], out["rev0"]
    return {"trafo_loading_before": float(ld0[:, 0].max()), "trafo_loading_after": float(ld[:, 0].max()),
            "line_loading_before": float(ld0[:, 1:].max()), "line_loading_after": float(ld[:, 1:].max()),
            "overload_steps_export": int(((ld0 > 1 + 1e-4) & rev0).any(1).sum()),
            "overload_steps_import": int(((ld0 > 1 + 1e-4) & ~rev0).any(1).sum()),
            "overload_after_export": int(((ld > 1 + 1e-3) & rev0).any(1).sum()),
            "curtailed_voltage_kWh": float(out["c_volt"].sum() * dt_h / 1e3),
            "curtailed_thermal_kWh": float(out["c_therm"].sum() * dt_h / 1e3)}


def n1():
    fd = Feeder("1-LV-rural1--0-sw")
    net = fd.net
    prof = sb.get_absolute_values(net, profiles_instead_of_study_cases=True)
    pl = prof[("load", "p_mw")]; ql = prof[("load", "q_mvar")]
    t15 = pd.date_range("2016-01-01", periods=len(pl), freq="15min")
    sel = (t15 >= "2016-09-01") & (t15 < "2016-09-30")
    pl = pl.loc[sel].values * 1e6; ql = ql.loc[sel].values * 1e6
    pl = np.repeat(pl, 15, axis=0); ql = np.repeat(ql, 15, axis=0)       # 1-min hold
    r = pd.read_pickle(DATA / "adihome_recon.pkl")
    P, G = r["P_trace"], r["G_trace"]
    T = P.shape[0]
    pl, ql = pl[:T], ql[:T]
    L = np.clip(G + P, 0, None)
    elev = solar_elevation(r["index"], SITE_LAT, SITE_LON, SITE_TZ)
    day = (elev > 0)[:, None]
    # four most remote load buses host adiHOME 1-4
    order = np.argsort(-fd.dist)
    host = order[:4]
    nb = len(fd.buses)
    res = {"feeder": fd.code, "host_load_idx": host.tolist(), "path_R_ohm": fd.dist[host].tolist()}
    # pandapower validation (k = 3, five steps)
    def assemble(k):
        Pl = np.zeros((T, nb)); Ql = np.zeros((T, nb)); PV = np.zeros((T, nb))
        for li, b in enumerate(fd.load_bus):
            bi = fd.pos[b]
            if li in host:
                j = list(host).index(li)
                Pl[:, bi] += L[:, j]; Ql[:, bi] += PF_TAN * L[:, j]
                PV[:, bi] += G[:, j] + (k - 1) * G[:, j] * day[:, 0]
            else:
                Pl[:, bi] += pl[:, li]; Ql[:, bi] += ql[:, li]
        return Pl, Ql, PV
    Pl, Ql, PV = assemble(3)
    steps = list(np.argsort(-(PV.sum(1) - Pl.sum(1)))[:3]) + [100, 20000]
    res["bfs_vs_pandapower_max_dV_pu"] = fd.check_against_pandapower(Pl, Ql, PV, steps)
    print("N1 BFS vs pandapower max dV (pu):", res["bfs_vs_pandapower_max_dV_pu"])
    hb = [fd.pos[fd.load_bus[li]] for li in host]
    for vmax in (1.10, 1.05):
        for k in (1, 2, 3, 4):
            Pl, Ql, PV = assemble(k)
            out = fd.run(Pl, Ql, PV, vmax=vmax)
            net_house = Pl[:, hb] - PV[:, hb]
            net_house_c = Pl[:, hb] - out["PVc"][:, hb]
            lv0 = levels(net_house, 1 / 60, {"15min": 15, "60min": 60, "day": 1440})
            lv3 = levels(net_house_c, 1 / 60, {})
            key = f"vmax{vmax:.2f}_k{k}"
            res[key] = {**lv0, "L3_network_kWh": lv3["L2_sync_kWh"],
                        "Vmax_pu": float(out["Vm0"].max()), "viol_min": int((out["Vm0"].max(1) > vmax + 1e-6).sum()),
                        "Vmax_after_pu": float(out["Vm"].max()),
                        "curtailed_kWh": float((PV - out["PVc"]).sum() / 60e3),
                        "curtailed_community_kWh": float((PV[:, hb] - out["PVc"][:, hb]).sum() / 60e3),
                        "trafo_max_loading": float(out["Str"].max() / fd.s_tr),
                        "reverse_flow_min": int(((Pl - PV).sum(1) < 0).sum()),
                        **grid_stats(out, 1 / 60),
                        **margin(PV[:, hb], out["PVc"][:, hb], net_house)}
            print(key, {a: (round(b, 3) if b is not None else None) for a, b in res[key].items()})
    # worst-case export certificate over the device tier (key "hard"): every adiHOME house at its rated AC output
    # (5.5 kW + 2 %; adiHOME 1 also at night through its battery inverter), zero house load,
    # background loads (i) as profiled and (ii) zero.  Under LinDistFlow, voltage magnitudes and
    # reverse branch flows are non-decreasing in nodal export, so no violation in this case means
    # no curtailment for ANY trajectory in U_hard, i.e. L3 = L2 and Q-_net = Q- (L4 <= L3).
    rated = 5500 * 1.02
    sun = (elev > -1.0)
    cert = {}
    for bg in ("profile", "zero"):
        for k in (1, 2, 3, 4):
            Pl = np.zeros((T, nb)); Ql = np.zeros((T, nb)); PV = np.zeros((T, nb))
            for li, b in enumerate(fd.load_bus):
                bi = fd.pos[b]
                if li in host:
                    j = list(host).index(li)
                    PV[:, bi] += np.where(sun, k * rated, 5000.0 if j == 0 else 0.0)
                elif bg == "profile":
                    Pl[:, bi] += pl[:, li]; Ql[:, bi] += ql[:, li]
            o = fd.run(Pl, Ql, PV, vmax=1.10, curtail=False)
            cert[f"{bg}_k{k}"] = {"Vmax_pu": float(o["Vm0"].max()),
                                  "max_loading": float(o["load0"].max()),
                                  "viol_105": int((o["Vm0"].max(1) > 1.05).sum()),
                                  "viol_110": int((o["Vm0"].max(1) > 1.10).sum()),
                                  "thermal_viol": int((o["load0"] > 1).any(1).sum())}
            print("cert", bg, k, cert[f"{bg}_k{k}"])
    res["worst_case_certificate"] = cert
    return res


def n2():
    fd = Feeder("1-LV-rural2--0-sw")
    L, G, idx, cust, cap = load_ausgrid("2012-2013")
    rng = np.random.default_rng(7)
    pick = rng.choice(L.shape[1], len(fd.load_bus), replace=False)
    Lw = L[:, pick] * 2000; Gw = G[:, pick] * 2000                # W (kWh per 30 min -> W)
    T = Lw.shape[0]; nb = len(fd.buses)
    res = {"feeder": fd.code, "homes": int(len(pick)), "steps": int(T)}
    def assemble(k):
        Pl = np.zeros((T, nb)); Ql = np.zeros((T, nb)); PV = np.zeros((T, nb))
        for li, b in enumerate(fd.load_bus):
            bi = fd.pos[b]
            Pl[:, bi] += Lw[:, li]; Ql[:, bi] += PF_TAN * Lw[:, li]; PV[:, bi] += k * Gw[:, li]
        return Pl, Ql, PV
    Pl, Ql, PV = assemble(3)
    steps = list(np.argsort(-(PV.sum(1) - Pl.sum(1)))[:3]) + [10, 5000]
    res["bfs_vs_pandapower_max_dV_pu"] = fd.check_against_pandapower(Pl, Ql, PV, steps)
    print("N2 BFS vs pandapower max dV (pu):", res["bfs_vs_pandapower_max_dV_pu"])
    hb = [fd.pos[b] for b in fd.load_bus]
    for vmax in (1.10, 1.05):
        for k in (1, 2, 3):
            Pl, Ql, PV = assemble(k)
            out = fd.run(Pl, Ql, PV, vmax=vmax)
            nh = Pl[:, hb] - PV[:, hb]; nhc = Pl[:, hb] - out["PVc"][:, hb]
            lv0 = levels(nh, 0.5, {"60min": 2, "day": 48})
            lv3 = levels(nhc, 0.5, {})
            key = f"vmax{vmax:.2f}_k{k}"
            res[key] = {**lv0, "L3_network_kWh": lv3["L2_sync_kWh"],
                        "Vmax_pu": float(out["Vm0"].max()), "viol_steps": int((out["Vm0"].max(1) > vmax + 1e-6).sum()),
                        "Vmax_after_pu": float(out["Vm"].max()),
                        "curtailed_kWh": float((PV - out["PVc"]).sum() * 0.5 / 1e3),
                        "pv_kWh": float(PV.sum() * 0.5 / 1e3),
                        "trafo_max_loading": float(out["Str"].max() / fd.s_tr),
                        **grid_stats(out, 0.5),
                        **margin(PV[:, hb], out["PVc"][:, hb], nh, 0.5)}
            print(key, {a: (round(b, 3) if b is not None else None) for a, b in res[key].items()})
    return res


def main():
    save_json({"N1": n1(), "N2": n2()}, "network.json")


if __name__ == "__main__":
    main()
