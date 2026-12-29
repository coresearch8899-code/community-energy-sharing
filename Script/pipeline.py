"""Dataset-independent TRACE-Flex pipeline: envelopes, priors, anchors, reconstruction,
certified intervals.  A community is a dict house -> DataFrame on a common 1-min index
with columns P (W, +import), G (W) and optionally counters CI, CX, CG (Wh).
"""
import numpy as np
import pandas as pd
import pvlib
import trace_flex as tf


def _log(r, p):
    """Solver statistics of one MILP result, prefixed."""
    return {f"{p}_{k}": r.get(k, np.nan) for k in ("status", "value", "primal", "gap", "abs_gap", "residual", "runtime",
                                                 "incumbent_ok", "int_violation", "dual_side_ok", "bound_valid",
                                                 "value_valid")}


# numerical certification margin of the joint TSB test (kWh): Phi_dual + DELTA_NUM <= 0 is required.
# HiGHS feasibility tolerances are 1e-7 (relative) on rows in W; over the largest component
# (~1e5 unknown W variables, weight 1/60 h / 1000) this is below 2e-6 kWh, so 1e-4 kWh is conservative.
DELTA_NUM = 1e-4


class SolverFailure(RuntimeError):
    """A component returned no valid bound although the set was not proven infeasible."""


def _ladder_step(results, relax, retry, time_limit):
    """Decide what to do after solving one component at relaxation level `relax`.
    Returns 'ok' (all bounds valid), 'relax' (proven infeasible: raise the level) or 'retry'
    (time limit / numerical failure without a bound: solve again with a longer time limit).
    The level is never raised for a solver failure; a second failure raises SolverFailure."""
    if all(np.isfinite(r["value"]) for r in results):
        return "ok"
    if any(r.get("status") == "Infeasible" for r in results):
        if relax >= 3:
            raise SolverFailure("component infeasible even at the widest relaxation level")
        return "relax"
    if retry == 0:
        return "retry"
    raise SolverFailure(f"no valid bound (statuses {[r.get('status') for r in results]}, "
                        f"time limit {time_limit} s)")


def clear_sky_shape(index, lat, lon, tz):
    loc = pvlib.location.Location(lat, lon, tz=tz)
    idx = index.tz_localize(tz) if index.tz is None else index
    cs = loc.get_clearsky(idx, model="ineichen")["ghi"].values
    day = pd.Series(cs, index=index).groupby(index.date).transform("max").values
    return np.where(day > 0, cs / np.maximum(day, 1e-9), 0.0)


def solar_elevation(index, lat, lon, tz):
    loc = pvlib.location.Location(lat, lon, tz=tz)
    idx = index.tz_localize(tz) if index.tz is None else index
    return loc.get_solarposition(idx)["apparent_elevation"].values


def lodo_envelope(x, index, half_window=15, stat="max"):
    """Leave-one-day-out envelope: for each day and minute-of-day, the max (or min) of x over
    all OTHER days within +-half_window minutes of the same time of day.  x: 1-D (NaN allowed)."""
    days = index.normalize()
    ud = days.unique()
    mod = (index.hour * 60 + index.minute).values
    M = np.full((len(ud), 1440), np.nan)
    di = pd.Index(ud).get_indexer(days)
    M[di, mod] = x
    sgn = 1.0 if stat == "max" else -1.0
    W = pd.DataFrame(sgn * M.T).rolling(2 * half_window + 1, center=True, min_periods=1).max().T.values
    W = np.where(np.isfinite(W), W, -np.inf)
    first = W.max(0)
    arg = W.argmax(0)
    W2 = W.copy()
    W2[arg, np.arange(1440)] = -np.inf
    second = W2.max(0)
    env = np.where(np.arange(len(ud))[:, None] == arg[None, :], second[None, :], first[None, :])
    out = sgn * env[di, mod]
    return np.where(np.isfinite(out), out, np.nan)


class Community:
    def __init__(self, frames, unknown, shape, cap=None, env_factor=1.35, quantum=None, gain=None,
                 stale_wh=None, night_gen=None, elev=None, regime_idx=None, rated=None, service=None,
                 storage_rated=None):
        """frames: dict house -> DataFrame(P, G, [CI, CX, CG]); unknown: dict house -> bool array
        (minutes whose P/G must be reconstructed); shape: clear-sky shape (0..1) on the index.
        elev: solar elevation (deg) -> empirical leave-one-day-out PV envelope is used.
        regime_idx: per house index from which counter-staleness tolerance applies."""
        self.h = list(frames)
        self.idx = frames[self.h[0]].index
        self.T, self.N = len(self.idx), len(self.h)
        self.unk = np.column_stack([np.asarray(unknown[h], bool) for h in self.h])
        P = np.column_stack([frames[h]["P"].values for h in self.h]).astype(float)
        G = np.column_stack([frames[h]["G"].values for h in self.h]).astype(float)
        P[self.unk] = np.nan; G[self.unk] = np.nan
        self.P, self.G = P, np.clip(G, 0, None)
        self.L = self.G + self.P
        self.cnt = {}
        for ch in ("CI", "CX", "CG"):
            self.cnt[ch] = np.column_stack([frames[h][ch].values if ch in frames[h] else np.full(self.T, np.nan)
                                            for h in self.h]).astype(float)
        self.shape = shape
        if cap is None:
            cap = np.nanpercentile(self.G, 99.9, axis=0)
        self.cap = np.maximum(np.asarray(cap, float), 1.0)
        if elev is None:
            self.Gmax = np.minimum(1.0, env_factor * shape)[:, None] * self.cap[None, :] * 1.05
        else:
            # empirical clear-sky envelope: 1.1 x leave-one-day-out max of observed G (+-15 min),
            # zero when the sun is below -1 deg; capped at 1.1 x the inverter-limited maximum
            self.Gmax = np.zeros((self.T, self.N))
            for j in range(self.N):
                env = lodo_envelope(self.G[:, j], self.idx, 15, "max")
                env = np.nan_to_num(env, nan=self.cap[j])
                self.Gmax[:, j] = np.where(elev > -1.0, np.minimum(1.1 * env + 50.0, 1.1 * self.cap[j]), 0.0)
        if night_gen is not None:            # houses with non-PV generator output at night
            for j, v in enumerate(night_gen):
                if v:
                    self.Gmax[:, j] = np.maximum(self.Gmax[:, j], v)
        # device tier (key "hard"; nameplate + physics only), if device ratings are known
        self.has_hard = rated is not None
        if self.has_hard:
            rated = np.asarray(rated, float)
            sun = (elev > -1.0) if elev is not None else (shape > 0)
            self.Gmax_hard = np.where(sun[:, None], rated[None, :], 0.0)
            if storage_rated is not None:      # hybrid inverter with battery: output possible at night
                for j, v in enumerate(storage_rated):
                    if v:
                        self.Gmax_hard[:, j] = np.maximum(rated[j], v)
            self.Lmax_hard = np.tile(np.asarray(service, float), (self.T, 1))
            self.Gmax = np.minimum(self.Gmax, self.Gmax_hard)      # nesting U_emp in U_hard
        self.Gmax_phys = self.Gmax.copy()
        L = self.L
        self.Lmin = np.zeros((self.T, self.N))
        self.Lmax_emp = 1.2 * np.nanmax(np.where(np.isfinite(L), L, np.nan), axis=0)
        if self.has_hard:
            self.Lmax_emp = np.minimum(self.Lmax_emp, np.asarray(service, float))
        self.Lmax = np.tile(self.Lmax_emp, (self.T, 1))
        self.Gmin = np.zeros((self.T, self.N))
        self.q = np.ones(self.N) * 10.0 if quantum is None else np.asarray(quantum, float)
        self.gain = {ch: np.ones(self.N) for ch in ("CI", "CX", "CG")} if gain is None else {ch: np.asarray(v, float) for ch, v in gain.items()}
        self.stale = np.zeros(self.N) if stale_wh is None else np.asarray(stale_wh, float)
        self.regime_idx = np.zeros(self.N, int) if regime_idx is None else np.asarray(regime_idx, int)
        self.tier = "phys"
        self.relax_floor = {}      # component key -> relaxation level imposed on every tier
        self.relax_used = {}       # component key -> level used in the last run
        # ("g", house, start, end) -> level of each gap, set by interval() and reused by the bias and
        # joint-TSB programmes, so that Q, B and Phi are computed on exactly the same feasible set
        self.stale_ch = None       # optional per-channel staleness allowance (Wh) for certification
        self.solver_log = []       # per-component solver statistics
        self.x_slack = None        # optional [T, N] export-over-PV allowance (W), measurement-error-aware set

    # ------------------------------------------------------------------ data-calibrated tier
    def set_tier(self, tier, q_lo=0.5, q_hi=99.5, load_factor=1.2):
        """'phys': counters + physics only.  'data': adds (i) spatial PV coherence band from the
        neighbours' normalised generation and (ii) a leave-one-day-out behavioural load envelope."""
        self.tier = tier
        T, N = self.T, self.N
        self.Gmax = self.Gmax_phys.copy()
        if tier == "hard":
            self.Gmax = self.Gmax_hard.copy()
            self.Gmin = np.zeros((T, N))
            self.Lmin = np.zeros((T, N))
            self.Lmax = self.Lmax_hard.copy()
            return
        if tier == "phys":
            self.Gmin = np.zeros((T, N))
            self.Lmin = np.zeros((T, N))
            self.Lmax = np.tile(self.Lmax_emp, (T, 1))
            return
        Gn = self.G / self.cap[None, :]
        hour = self.idx.hour.values
        self.Gmin = np.zeros((T, N))
        Gmax_d = self.Gmax.copy()
        for j in range(N):
            others = [k for k in range(N) if k != j]
            with np.errstate(all="ignore"):
                ref = np.nanmedian(Gn[:, others], axis=1)
            e = Gn[:, j] - ref
            lo = np.full(T, np.nan); hi = np.full(T, np.nan)
            for hh in range(24):
                sel = hour == hh
                ev = e[sel & np.isfinite(e)]
                if len(ev) > 50:
                    lo[sel] = np.percentile(ev, q_lo); hi[sel] = np.percentile(ev, q_hi)
            ok = np.isfinite(ref) & np.isfinite(lo)
            gl = np.where(ok, (ref + lo) * self.cap[j], 0.0)
            gh = np.where(ok, (ref + hi) * self.cap[j], np.inf)
            self.Gmin[:, j] = np.clip(np.minimum(gl, self.Gmax[:, j]), 0, None)
            Gmax_d[:, j] = np.clip(np.minimum(self.Gmax[:, j], gh), self.Gmin[:, j], None)
            Lhi = lodo_envelope(self.L[:, j], self.idx, 30, "max")
            Llo = lodo_envelope(self.L[:, j], self.idx, 30, "min")
            gmax_all = self.Lmax_emp[j]
            self.Lmax[:, j] = np.nan_to_num(np.minimum(load_factor * np.clip(Lhi, 0, None) + 100, gmax_all), nan=gmax_all)
            self.Lmin[:, j] = np.nan_to_num(np.clip(Llo, 0, None) / load_factor, nan=0.0)
        self.Gmax = Gmax_d

    # ------------------------------------------------------------------ priors
    def priors(self):
        """Neighbour-informed PV prior and diurnal load prior, with adaptive reliability weights."""
        T, N = self.T, self.N
        Gn = self.G / self.cap[None, :]
        G_hat = np.zeros((T, N)); L_hat = np.zeros((T, N))
        mod = self.idx.hour.values * 60 + self.idx.minute.values
        day = (self.idx.normalize() - self.idx[0].normalize()).days.values
        wG = np.zeros(N); wL = np.zeros(N)
        for j in range(N):
            others = [k for k in range(N) if k != j]
            med = np.nanmedian(Gn[:, others], axis=1) if others else np.full(T, np.nan)
            fallback = self.shape * np.nanmean(Gn[:, j]) / max(self.shape.mean(), 1e-9)
            G_hat[:, j] = np.where(np.isfinite(med), med, fallback) * self.cap[j]
            # diurnal load prior: median of the same minute-of-day (+-10 min) over +-3 days
            Ls = pd.Series(self.L[:, j], index=self.idx)
            Lr = Ls.rolling(21, center=True, min_periods=1).median().values
            tab = pd.DataFrame({"d": day, "m": mod, "v": Lr})
            piv = tab.pivot_table(index="d", columns="m", values="v")
            loc = piv.rolling(7, center=True, min_periods=1).median()
            allm = piv.median()
            lh = loc.stack().reindex(pd.MultiIndex.from_arrays([day, mod])).values
            lh = np.where(np.isfinite(lh), lh, allm.reindex(mod).values)
            L_hat[:, j] = np.nan_to_num(lh, nan=np.nanmedian(self.L[:, j]))
            ok = np.isfinite(self.G[:, j]) & (self.shape > 0)
            wG[j] = 1.0 / max(np.nanmean((self.G[ok, j] - G_hat[ok, j]) ** 2), 1e2)
            okl = np.isfinite(self.L[:, j])
            wL[j] = 1.0 / max(np.nanmean((self.L[okl, j] - L_hat[okl, j]) ** 2), 1e2)
        return G_hat, L_hat, wG, wL

    # ------------------------------------------------------------------ anchors
    def anchors(self, j, s, e):
        P, G = self.P[:, j], self.G[:, j]
        e_obs = {"I": np.clip(P, 0, None) / 60, "X": np.clip(-P, 0, None) / 60, "G": G / 60}
        out = {}
        for ch, cc in (("I", "CI"), ("X", "CX"), ("G", "CG")):
            C = self.cnt[cc][:, j]
            if not np.isfinite(C).any():
                out[ch] = None
                continue
            valid = np.isfinite(C) & ~self.unk[:, j]
            st = self.stale_ch[ch][j] if self.stale_ch is not None else self.stale[j]
            a = tf.anchors_for_gap(s, e, C, valid, e_obs[ch], gain=self.gain[cc][j], q=self.q[j],
                                   stale_wh=st if e >= self.regime_idx[j] else 0.0)
            out[ch] = None if a is None else (a[0], a[1])
        return out

    # ------------------------------------------------------------------ reconstruction
    def reconstruct(self, method="trace", max_len=None, diagnose=False):
        """Point reconstruction of P, G for all unknown minutes.  method:
        'trace'  counter-anchored QP with neighbour/diurnal priors and reliability weights
        'eb'     counter-anchored energy balance with flat priors (physics baseline)
        """
        G_hat, L_hat, wG, wL = self.priors()
        Pr, Gr = self.P.copy(), self.G.copy()
        self.diag = []
        status = []
        for j in range(self.N):
            for s, e in tf.gap_segments(self.unk[:, j]):
                n = e - s + 1
                anc = self.anchors(j, s, e)
                if method in ("trace", "joint"):
                    gh, lh, a, b = G_hat[s:e + 1, j], L_hat[s:e + 1, j], wG[j], wL[j]
                else:   # flat priors: energy spread uniformly within the PV envelope / day
                    gh = self.Gmax[s:e + 1, j] * 0.5
                    lh = np.full(n, np.nanmean(self.L[:, j]))
                    a = b = 1.0
                gmax = self.Gmax[s:e + 1, j]
                env = (gmax, self.Lmin[s:e + 1, j], self.Lmax[s:e + 1, j])
                mu = 1e-3 * b * 1000.0
                g, i, x, st = tf.reconstruct_gap(gh, lh, *env, anc, Gmin=self.Gmin[s:e + 1, j], wG=a, wL=b, mu=mu)
                if method == "joint" or diagnose:
                    J_seq = tf.joint_objective(g, i, x, gh, lh, a, b, mu)
                    gr, ir, xr, J_lb, st_r = tf.reconstruct_gap_joint(gh, lh, *env, anc, wG=a, wL=b, mu=mu,
                                                                      Gmin=self.Gmin[s:e + 1, j])
                    if gr is None:       # anchors mutually infeasible: fall back to the two-stage result
                        J_lb = J_ub = np.nan; gj, ij, xj = g, i, x; st_j = "relax_infeasible"
                    else:
                        pat = xr > ir
                        gj, ij, xj, J_ub, st_j = tf.reconstruct_gap_joint(gh, lh, *env, anc, wG=a, wL=b, mu=mu,
                                                                          Gmin=self.Gmin[s:e + 1, j], pattern=pat)
                        if gj is None:
                            gj, ij, xj, J_ub = g, i, x, np.nan
                    Ls = g + i - x
                    feas_seq = bool(np.all(np.minimum(i, x) < 1e-6) and np.all(Ls >= env[1] - 1e-6) and np.all(Ls <= env[2] + 1e-6))
                    self.diag.append(dict(house=self.h[j], s=int(s), e=int(e), n=int(n), status_seq=st, status_joint=st_j,
                                          J_seq=J_seq, J_lb=J_lb, J_ub=J_ub, seq_feasible=feas_seq,
                                          dQ_kWh_proxy=float((np.abs((i - x) - (ij - xj))).sum() / 60e3),
                                          relax_complementary=bool(gr is not None and np.all(np.minimum(ir, xr) < 1e-3))))
                    if method == "joint":
                        g, i, x, st = gj, ij, xj, st_j
                Pr[s:e + 1, j] = i - x
                Gr[s:e + 1, j] = g
                status.append(st)
        return Pr, Gr, status

    # ------------------------------------------------------------------ certified interval
    def components(self, pad=0):
        """Independent time components: unions of overlapping gap intervals (across houses)."""
        iv = []
        for j in range(self.N):
            for s, e in tf.gap_segments(self.unk[:, j]):
                iv.append((max(s - pad, 0), min(e + pad, self.T - 1)))
        iv.sort()
        comp = []
        for s, e in iv:
            if comp and s <= comp[-1][1] + 1:
                comp[-1][1] = max(comp[-1][1], e)
            else:
                comp.append([s, e])
        return comp

    def interval(self, time_limit=120.0, window=None, verbose=False):
        """[Q-, Q+] (kWh) of 1-min community shared energy, plus the observed-only part.
        window: (t0, t1) restricts the evaluation."""
        t0, t1 = (0, self.T - 1) if window is None else window
        I = np.clip(np.nan_to_num(self.P), 0, None); X = np.clip(-np.nan_to_num(self.P), 0, None)
        known = np.ones(self.T, bool)
        lo_tot = hi_tot = 0.0
        stats = []
        for s, e in self.components():
            if e < t0 or s > t1:
                continue
            s, e = max(s, t0), min(e, t1)
            known[s:e + 1] = False
            sl = slice(s, e + 1)
            anchors = []
            for j in range(self.N):
                for gs, ge in tf.gap_segments(self.unk[sl, j]):
                    an = self.anchors(j, s + gs, s + ge)
                    anchors.append({"house": j, "s": gs, "e": ge, **an})
            # relaxation ladder for components whose evidence is mutually inconsistent:
            # 0 = as specified, 1 = anchor tolerances x10, 2 = no anchors, 3 = widest-tier envelopes.
            # The level is shared by all tiers (self.relax_floor), so the relaxed sets stay nested.
            key = (1, int(s), int(e))
            relax = self.relax_floor.get(key, 0)
            retry, tl = 0, time_limit
            while True:
                anc_use = self._anchors_at(anchors, relax)
                env = self._env(sl, relax, e - s + 1)
                args = (I[sl], X[sl], self.unk[sl], env[0], env[1], env[2], anc_use)
                xs = None if self.x_slack is None else self.x_slack[sl]
                lo = tf.sharing_interval(*args, sense=1, time_limit=tl, Gmin=env[3], x_slack=xs)
                hi = tf.sharing_interval(*args, sense=-1, time_limit=tl, Gmin=env[3], x_slack=xs)
                step = _ladder_step((lo, hi), relax, retry, tl)
                if step == "ok":
                    break
                if step == "relax":
                    relax += 1
                else:
                    retry, tl = 1, 4 * tl
            self.relax_used[key] = relax
            for a_ in anchors:
                self.relax_used[("g", a_["house"], int(s) + a_["s"], int(s) + a_["e"])] = relax
            lo_tot += lo["value"]; hi_tot += hi["value"]
            stats.append((int(s), int(e), lo["value"], hi["value"], lo["status"], hi["status"], lo.get("gap", 0), relax))
            self.solver_log.append(dict(kind="Q", s=int(s), e=int(e), relax=relax, **_log(lo, "lo"), **_log(hi, "hi")))
            if verbose and e - s > 60:
                print("   component", s, e, round(lo["value"], 3), round(hi["value"], 3), lo["status"], hi["status"])
        known[:t0] = False; known[t1 + 1:] = False
        q_known = float(np.minimum(X[known].sum(1), I[known].sum(1)).sum() / 60 / 1000)
        return {"Q_minus": q_known + lo_tot, "Q_plus": q_known + hi_tot, "Q_known": q_known, "components": stats}

    def _env(self, sl, relax, n):
        """Envelopes (Gmax, Lmin, Lmax, Gmin) of the current tier; relax = 3 falls back to the
        widest tier available (hard if ratings are known, else the empirical tier)."""
        if relax < 3:
            return (self.Gmax[sl], self.Lmin[sl], self.Lmax[sl], self.Gmin[sl])
        if self.has_hard:
            return (self.Gmax_hard[sl], np.zeros((n, self.N)), self.Lmax_hard[sl], np.zeros((n, self.N)))
        return (self.Gmax_phys[sl], np.zeros((n, self.N)), np.tile(self.Lmax_emp, (n, 1)), np.zeros((n, self.N)))

    # ------------------------------------------------------------------ certified aggregation bias
    def bias_interval(self, block, time_limit=300.0, on_fail="raise"):
        """[B-, B+] (kWh) of the temporal aggregation bias Q_block - Q_1 over the whole record,
        on the same feasible set as interval().  Blocks are aligned to the start of the record.
        on_fail="mark": a component without a valid bound does not abort the record; it is reported with
        lo = nan, hi = qd = inf and its status ('infeasible_frozen' or 'no_bound') as the 11th field, so that
        settlement periods without such a component keep finite bounds."""
        I = np.clip(np.nan_to_num(self.P), 0, None); X = np.clip(-np.nan_to_num(self.P), 0, None)
        assert self.T % block == 0, "record length must be a whole number of settlement intervals"
        nB = self.T // block
        Tn = nB * block
        anyunk = self.unk[:Tn].any(1)
        bunk = anyunk.reshape(nB, block).any(1)
        # fixed part: blocks without unknown minutes
        S = X[:Tn].sum(1).reshape(nB, block); D = I[:Tn].sum(1).reshape(nB, block)
        fixed = float((np.minimum(S.sum(1), D.sum(1)) - np.minimum(S, D).sum(1))[~bunk].sum() / 60e3)
        lo_tot = hi_tot = qd_tot = 0.0
        stats = []
        for b0, b1 in tf.gap_segments(bunk):
            s, e = b0 * block, (b1 + 1) * block - 1
            sl = slice(s, e + 1)
            anchors = []
            for j in range(self.N):
                for gs, ge in tf.gap_segments(self.unk[sl, j]):
                    an = self.anchors(j, s + gs, s + ge)
                    anchors.append({"house": j, "s": gs, "e": ge, **an})
            key = (block, int(s), int(e))
            relax = self.relax_floor.get(key, 0)
            retry, tl = 0, time_limit
            fail = None
            while True:
                anc_use, lev = self._anchors_gap(anchors, int(s), relax)
                env = self._env(sl, max(relax, lev), e - s + 1)
                args = (I[sl], X[sl], self.unk[sl], env[0], env[1], env[2], anc_use, block)
                xs = None if self.x_slack is None else self.x_slack[sl]
                lo = tf.bias_interval(*args, sense=1, time_limit=tl, Gmin=env[3], x_slack=xs)
                hi = tf.bias_interval(*args, sense=-1, time_limit=tl, Gmin=env[3], x_slack=xs)
                qd = tf.bias_interval(*args, sense=-1, time_limit=tl, Gmin=env[3], settled_upper=True, x_slack=xs)
                try:
                    step = _ladder_step((lo, hi, qd), max(relax, lev), retry, tl)
                except SolverFailure:
                    if on_fail == "raise":
                        raise
                    fail = "no_bound"
                    break
                if step == "ok":
                    break
                if step == "relax":
                    # the relaxation manifest is frozen by interval(): Q, B and Phi use one common set,
                    # which is non-empty because the Q problems on it were feasible
                    if on_fail == "raise":
                        raise SolverFailure(f"bias component {key} infeasible on the frozen common set")
                    fail = "infeasible_frozen"
                    break
                else:
                    retry, tl = 1, 4 * tl
            if fail is not None:
                stats.append((int(s), int(e), np.nan, np.inf, lo.get("status"), hi.get("status"), np.nan, np.nan,
                              max(relax, lev), np.inf, fail))
                self.solver_log.append(dict(kind=f"B{block}", s=int(s), e=int(e), relax=max(relax, lev),
                                            failure=fail, **_log(lo, "lo"), **_log(hi, "hi"), **_log(qd, "qd")))
                lo_tot = np.nan; hi_tot = qd_tot = np.inf
                continue
            self.relax_used[key] = relax
            relax = max(relax, lev)       # reported level: the most relaxed gap of the component
            lo_tot += lo["value"]; hi_tot += hi["value"]; qd_tot += qd["value"]
            stats.append((int(s), int(e), lo["value"], hi["value"], lo["status"], hi["status"],
                          lo.get("gap", 0), hi.get("gap", 0), relax, qd["value"], "ok"))
            self.solver_log.append(dict(kind=f"B{block}", s=int(s), e=int(e), relax=relax, **_log(lo, "lo"),
                                        **_log(hi, "hi"), **_log(qd, "qd")))
        # settled value of fully observed blocks
        qd_known = float(np.minimum(S.sum(1), D.sum(1))[~bunk].sum() / 60e3)
        return {"B_minus": fixed + lo_tot, "B_plus_milp": fixed + hi_tot, "B_known": fixed,
                "QD_plus": qd_known + qd_tot, "components": stats}

    def tsb_test(self, block, eps, time_limit=300.0):
        """Joint worst-case TSB test: Phi(eps) = max_U [(1 - eps) B_Delta - eps Q_1] (kWh), as the sum of
        the fully observed blocks and one MILP per component (same components and relaxation levels as
        bias_interval).  Phi_dual <= 0 certifies TSB_Delta <= eps on every trajectory; Phi_primal > 0
        exhibits a trajectory with TSB_Delta > eps, whose TSB is returned as a lower bound of R*."""
        I = np.clip(np.nan_to_num(self.P), 0, None); X = np.clip(-np.nan_to_num(self.P), 0, None)
        assert self.T % block == 0, "record length must be a whole number of settlement intervals"
        nB = self.T // block
        Tn = nB * block
        bunk = self.unk[:Tn].any(1).reshape(nB, block).any(1)
        S = X[:Tn].sum(1).reshape(nB, block); D = I[:Tn].sum(1).reshape(nB, block)
        b_fix = float((np.minimum(S.sum(1), D.sum(1)) - np.minimum(S, D).sum(1))[~bunk].sum() / 60e3)
        q_fix = float(np.minimum(S, D).sum(1)[~bunk].sum() / 60e3)
        dual = primal = (1 - eps) * b_fix - eps * q_fix
        Binc, Qinc, ok_inc, side_ok, bound_ok = b_fix, q_fix, True, True, True
        for b0, b1 in tf.gap_segments(bunk):
            s, e = b0 * block, (b1 + 1) * block - 1
            sl = slice(s, e + 1)
            anchors = []
            for j in range(self.N):
                for gs, ge in tf.gap_segments(self.unk[sl, j]):
                    an = self.anchors(j, s + gs, s + ge)
                    anchors.append({"house": j, "s": gs, "e": ge, **an})
            relax = self.relax_used.get((block, int(s), int(e)), self.relax_floor.get((block, int(s), int(e)), 0))
            anc_use, lev = self._anchors_gap(anchors, int(s), relax)
            env = self._env(sl, max(relax, lev), e - s + 1)
            r = tf.bias_interval(I[sl], X[sl], self.unk[sl], env[0], env[1], env[2], anc_use,
                                 block, sense=-1, time_limit=time_limit, Gmin=env[3], eps=eps,
                                 x_slack=None if self.x_slack is None else self.x_slack[sl])
            relax = max(relax, lev)
            dual += r["value"]; primal += r["primal"]; side_ok &= bool(r.get("dual_side_ok", True))
            bound_ok &= bool(r.get("bound_valid", False))
            if r.get("incumbent_ok") and "B" in r and np.isfinite(r["primal"]):
                Binc += r["B"]; Qinc += r["Q1"]
            else:
                ok_inc = False
            self.solver_log.append(dict(kind=f"PHI{block}_{eps}", s=int(s), e=int(e), relax=relax, **_log(r, "phi")))
        tsb_inc = Binc / (Qinc + Binc) if ok_inc and Qinc + Binc > 0 else np.nan
        # certified: every component returned a valid dual bound (normal termination, finite, on the
        # correct side of its incumbent) and the summed bound plus the numerical margin is <= 0;
        # refuted: a verified feasible trajectory whose recomputed TSB exceeds eps; otherwise undecided
        cert = bool(bound_ok and side_ok and np.isfinite(dual) and dual + DELTA_NUM <= 0)
        return {"phi_dual": dual, "phi_primal": primal, "certified": cert, "delta_num": DELTA_NUM,
                "refuted": bool(primal > 1e-9 and ok_inc and np.isfinite(tsb_inc) and tsb_inc > eps),
                "tsb_incumbent": tsb_inc}

    def _anchors_gap(self, anchors, s0, extra=0):
        """Anchors of a bias/Phi component with the relaxation level of each gap taken from interval()
        (key ("g", house, start, end)), raised to `extra` if the component itself needed more.
        Returns the anchors and the largest gap level."""
        out, lev = [], 0
        for a in anchors:
            k = ("g", a["house"], s0 + a["s"], s0 + a["e"])
            l = max(self.relax_used.get(k, self.relax_floor.get(k, 0)), extra)
            lev = max(lev, l)
            out += self._anchors_at([a], l)
        return out, lev

    @staticmethod
    def _anchors_at(anchors, relax):
        if relax == 0:
            return anchors
        if relax == 1:
            return [{**a, **{c: (a[c][0], 10 * a[c][1]) for c in ("I", "X", "G") if a.get(c)}} for a in anchors]
        return []



