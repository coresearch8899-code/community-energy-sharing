"""Vectorised AC backward/forward-sweep power flow for radial SimBench LV feeders, with
sensitivity-based volt-watt export limiting (Level-3 network-deliverable sharing).
Validated against pandapower.runpp in s05_network.py.
"""
import warnings
import numpy as np
import pandapower as pp
import simbench as sb

warnings.filterwarnings("ignore")


class Feeder:
    def __init__(self, code):
        net = sb.get_simbench_net(code)
        self.net = net
        self.code = code
        tr = net.trafo.iloc[0]
        self.lv = int(tr.lv_bus)
        self.vn = tr.vn_lv_kv * 1e3                       # V (line-to-line)
        self.v0 = float(net.ext_grid.vm_pu.iloc[0])       # pu at MV
        zbase = self.vn ** 2 / (tr.sn_mva * 1e6)
        zt = tr.vk_percent / 100 * zbase; rt = tr.vkr_percent / 100 * zbase
        self.zt = complex(rt, np.sqrt(max(zt ** 2 - rt ** 2, 0)))     # ohm referred to LV
        self.s_tr = tr.sn_mva * 1e6
        # radial tree from the LV busbar
        lines = net.line[net.line.in_service]
        adj = {}
        for _, l in lines.iterrows():
            z = complex(l.r_ohm_per_km, l.x_ohm_per_km) * l.length_km / max(l.parallel, 1)
            a, b = int(l.from_bus), int(l.to_bus)
            adj.setdefault(a, []).append((b, z)); adj.setdefault(b, []).append((a, z))
        # bus-bus closed switches as zero impedance
        for _, s in net.switch[(net.switch.et == "b") & net.switch.closed].iterrows():
            a, b = int(s.bus), int(s.element)
            adj.setdefault(a, []).append((b, 1e-6)); adj.setdefault(b, []).append((a, 1e-6))
        order, parent, zbr = [self.lv], {self.lv: None}, {self.lv: self.zt}
        k = 0
        while k < len(order):
            u = order[k]; k += 1
            for v, z in adj.get(u, []):
                if v not in parent:
                    parent[v] = u; zbr[v] = z; order.append(v)
        self.buses = order
        self.pos = {b: i for i, b in enumerate(order)}
        self.par = np.array([self.pos[parent[b]] if parent[b] is not None else -1 for b in order])
        self.z = np.array([zbr[b] for b in order])
        n = len(order)
        # path resistance to source (for voltage sensitivity), ohm
        self.rpath = np.zeros(n)
        for i in range(n):
            r, j = 0.0, i
            while j >= 0:
                r += self.z[j].real; j = self.par[j]
            self.rpath[i] = r
        self.load_bus = net.load.bus.values.astype(int)
        self.dist = self.rpath[[self.pos[b] for b in self.load_bus]]
        # thermal ratings of the branch feeding each bus (per-phase A); bus 0 is the transformer
        self.imax = np.full(n, np.inf)
        for _, l in lines.iterrows():
            a, b = int(l.from_bus), int(l.to_bus)
            child = b if parent.get(b) == a else (a if parent.get(a) == b else None)
            if child is not None and np.isfinite(l.max_i_ka) and l.max_i_ka > 0:
                self.imax[self.pos[child]] = l.max_i_ka * 1e3 * max(l.parallel, 1)
        # subtree membership: desc[i] = buses downstream of (and including) bus i
        self.desc = np.zeros((n, n), bool)
        for i in range(n):
            j = i
            while j >= 0:
                self.desc[j, i] = True
                j = self.par[j]

    def solve(self, S, iters=12):
        """S: complex bus injections as load (W + jvar, positive = consumption), shape [T, nbus]
        in the order of self.buses.  Returns complex phase voltages (pu) [T, nbus] and trafo S."""
        T, n = S.shape
        vph = self.vn / np.sqrt(3)
        V = np.full((T, n), self.v0 * vph, complex)
        for _ in range(iters):
            I = np.conj(S / 3.0 / V)                         # per-phase current drawn at each bus
            Ib = I.copy()
            for i in range(n - 1, 0, -1):                    # backward sweep
                Ib[:, self.par[i]] += Ib[:, i]
            Vn = np.empty_like(V)
            Vn[:, 0] = self.v0 * vph - self.zt * Ib[:, 0]
            for i in range(1, n):                            # forward sweep (order is BFS)
                Vn[:, i] = Vn[:, self.par[i]] - self.z[i] * Ib[:, i]
            if np.max(np.abs(Vn - V)) < 1e-6 * vph:
                V = Vn
                break
            V = Vn
        Str = 3 * self.v0 * vph * np.conj(Ib[:, 0])
        self.last_Ib = Ib
        return V / vph, Str

    def loading(self, S):
        """Per-branch loading (current / rating; bus 0 = transformer, apparent power / rating) and
        whether the branch carries reverse (exporting) active power.  S as in solve()."""
        V, Str = self.solve(S)
        Ib = np.abs(self.last_Ib)
        ld = Ib / self.imax[None, :]
        ld[:, 0] = np.abs(Str) / self.s_tr
        rev = (S.real @ self.desc.T.astype(float)) < 0          # subtree net injection (export)
        return V, Str, ld, rev

    def run(self, P_load, Q_load, PV, vmax=1.10, curtail=True, iters=25, thermal=True):
        """P_load, Q_load, PV: [T, nbus] W/var at buses (order self.buses).  Export is curtailed at
        the meters until the voltage limit and (thermal=True) the transformer and line ratings are
        met, never below the local load.  Returns voltages, loadings before/after, curtailed PV."""
        S = (P_load - PV) + 1j * Q_load
        V, Str, ld0, rev0 = self.loading(S)
        Vm0 = np.abs(V)
        PVc = PV.copy()
        floor = np.minimum(PV, np.clip(P_load, 0, None))
        cV = np.zeros_like(PV); cT = np.zeros_like(PV)
        ld = ld0
        if curtail:
            vb = (self.vn) ** 2   # ohm -> pu sensitivity: dV_pu ~ R dP / V^2 (three-phase P)
            sens = self.rpath / vb
            for _ in range(iters):
                viol = np.abs(V) - vmax
                over = (ld > 1.0 + 1e-4) & rev0 if thermal else np.zeros_like(ld, bool)
                if (viol <= 1e-5).all() and not over.any():
                    break
                dP = np.clip(viol, 0, None) / np.maximum(sens[None, :], 1e-12) * 0.6
                new = np.maximum(PVc - dP, floor)
                cV += PVc - new; PVc = new
                if over.any():
                    # reduce the export of the subtree of each overloaded reverse-flow branch in
                    # proportion to each member's export, by the overload share of the branch flow
                    exp = np.clip(PVc - P_load, 0, None)
                    for b in np.where(over.any(0))[0]:
                        tt = over[:, b]
                        sub = self.desc[b]
                        flow = -(P_load[tt][:, sub] - PVc[tt][:, sub]).sum(1)          # W exported
                        need = flow * (1 - 1 / ld[tt, b]) * 1.02
                        e = exp[tt][:, sub]
                        share = e / np.maximum(e.sum(1, keepdims=True), 1e-9)
                        red = np.minimum(share * need[:, None], e)
                        blk = PVc[tt]
                        cols = np.where(sub)[0]
                        new = np.maximum(blk[:, cols] - red, floor[tt][:, cols])
                        cT[np.ix_(np.where(tt)[0], cols)] += blk[:, cols] - new
                        blk[:, cols] = new
                        PVc[tt] = blk
                V, Str, ld, _ = self.loading((P_load - PVc) + 1j * Q_load)
        return {"Vm0": Vm0, "Vm": np.abs(V), "PVc": PVc, "Str": np.abs(Str), "load0": ld0, "load": ld,
                "rev0": rev0, "c_volt": cV, "c_therm": cT}

    def check_against_pandapower(self, P_load, Q_load, PV, steps):
        """Max |V_bfs - V_pandapower| (pu) over the given time steps (bus order self.buses)."""
        net = self.net
        errs = []
        for t in steps:
            import copy
            n2 = copy.deepcopy(net)
            n2.load.p_mw = 0.0; n2.load.q_mvar = 0.0; n2.sgen.in_service = False
            for i, b in enumerate(self.buses):
                p = (P_load[t, i] - PV[t, i]) / 1e6; q = Q_load[t, i] / 1e6
                if p != 0 or q != 0:
                    pp.create_load(n2, b, p_mw=p, q_mvar=q)
            for c in ("storage", "gen"):
                if len(getattr(n2, c)):
                    getattr(n2, c)["in_service"] = False
            pp.runpp(n2)
            vpp = n2.res_bus.vm_pu.loc[self.buses].values
            vb, _ = self.solve(((P_load[t] - PV[t]) + 1j * Q_load[t])[None, :])
            errs.append(float(np.max(np.abs(np.abs(vb[0]) - vpp))))
        return max(errs)
