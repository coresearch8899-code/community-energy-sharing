"""TRACE-Flex core library.

Trustworthy Resolution-Aware Community Energy Flexibility:
  * exact temporal-aggregation bias of community energy sharing  (Theorem 1)
  * counter-anchored, physics-constrained reconstruction          (QP, Section 2.4)
  * certified sharing interval [Q-, Q+] over the meter-consistent set U (MILP, Section 2.5)
All optimisation problems are solved with HiGHS (highspy).
"""
import time
import numpy as np
import scipy.sparse as sp
import highspy

INF = highspy.kHighsInf


# ----------------------------------------------------------------------------- aggregation
def block_sums(x, block):
    """Sums over consecutive settlement blocks of `block` samples. A final partial block (when the
    length is not a multiple of `block`) is settled as its own shorter interval, so no sample is
    dropped and fine and coarse sharing always cover the same period (Theorem 1 holds for any
    partition into intervals)."""
    x = np.asarray(x, float)
    if len(x) == 0:
        return x
    return np.add.reduceat(x, np.arange(0, len(x), int(block)))


def sharing(S, D, block=1, dt_h=1 / 60):
    """Shared energy (kWh if S, D in kW) when community surplus S and deficit D are
    settled in blocks of `block` samples:  Q = sum_B min(sum_B S, sum_B D) * dt."""
    S = np.asarray(S, float); D = np.asarray(D, float)
    assert len(S) == len(D)
    return float(np.minimum(block_sums(S, block), block_sums(D, block)).sum() * dt_h)


def aggregation_bias(S, D, block, dt_h=1 / 60):
    """Exact bias of Theorem 1: sum_B min(P_B, N_B) * dt with P_B, N_B the positive and
    negative parts of (S - D) inside each block.  Returns (bias, coarse, fine), all over the
    same samples (a final partial block is its own interval, see block_sums)."""
    S = np.asarray(S, float); D = np.asarray(D, float)
    x = S - D
    Pb = block_sums(np.clip(x, 0, None), block); Nb = block_sums(np.clip(-x, 0, None), block)
    bias = float(np.minimum(Pb, Nb).sum() * dt_h)
    return bias, sharing(S, D, block, dt_h), sharing(S, D, 1, dt_h)


def community_SD(I, X):
    """I, X: arrays [T, N] of import and export power.  Community deficit and surplus."""
    return np.nansum(X, axis=1), np.nansum(I, axis=1)


# ----------------------------------------------------------------------------- HiGHS wrapper
def solve(c, A, rlo, rhi, lo, hi, integ=None, Q=None, sense=1, time_limit=120.0, mip_gap=1e-4,
          threads=0, verbose=False):
    """min (sense=1) or max (sense=-1)  c'x + 0.5 x'Qx  s.t. rlo <= Ax <= rhi, lo <= x <= hi."""
    A = sp.csc_matrix(A)
    n = A.shape[1]
    h = highspy.Highs()
    h.setOptionValue("output_flag", bool(verbose))
    h.setOptionValue("time_limit", float(time_limit))
    h.setOptionValue("mip_rel_gap", float(mip_gap))
    if threads:
        h.setOptionValue("threads", int(threads))
    lp = highspy.HighsLp()
    lp.num_col_ = n
    lp.num_row_ = A.shape[0]
    lp.col_cost_ = np.asarray(c, float)
    lp.col_lower_ = np.asarray(lo, float)
    lp.col_upper_ = np.asarray(hi, float)
    lp.row_lower_ = np.asarray(rlo, float)
    lp.row_upper_ = np.asarray(rhi, float)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = A.indptr.astype(np.int32)
    lp.a_matrix_.index_ = A.indices.astype(np.int32)
    lp.a_matrix_.value_ = A.data.astype(float)
    lp.sense_ = highspy.ObjSense.kMinimize if sense == 1 else highspy.ObjSense.kMaximize
    if integ is not None:
        lp.integrality_ = [highspy.HighsVarType.kInteger if v else highspy.HighsVarType.kContinuous for v in integ]
    h.passModel(lp)
    if Q is not None:
        Qt = sp.tril(sp.csc_matrix(Q)).tocsc()
        hes = highspy.HighsHessian()
        hes.dim_ = n
        hes.format_ = highspy.HessianFormat.kTriangular
        hes.start_ = Qt.indptr.astype(np.int32)
        hes.index_ = Qt.indices.astype(np.int32)
        hes.value_ = Qt.data.astype(float)
        h.passHessian(hes)
    h.run()
    status = h.modelStatusToString(h.getModelStatus())
    sol = np.array(h.getSolution().col_value)
    info = h.getInfo()
    out = {"status": status, "x": sol, "obj": info.objective_function_value}
    if len(sol) == n:      # largest violation of row and column bounds by the incumbent
        ax = A @ sol
        out["residual"] = float(max(np.max(np.r_[np.asarray(rlo) - ax, ax - np.asarray(rhi), 0.0]),
                                    np.max(np.r_[np.asarray(lo) - sol, sol - np.asarray(hi), 0.0])))
    is_mip = integ is not None and bool(np.any(integ))
    if status == "Infeasible":
        # proven infeasible: no bound and no incumbent exist (the caller may relax the set)
        out["dual_bound"] = np.nan; out["obj"] = np.nan; out["mip_gap"] = np.nan
    elif is_mip:
        out["dual_bound"] = info.mip_dual_bound
        out["mip_gap"] = info.mip_gap
    elif integ is not None:
        # no integer variable: HiGHS solves an LP and mip_dual_bound is not set; the optimal LP
        # objective is the exact bound, and without proven optimality there is no valid bound
        out["dual_bound"] = out["obj"] if status == "Optimal" else np.nan
        out["mip_gap"] = 0.0 if status == "Optimal" else np.nan
    # a dual bound is valid only after a normal termination (optimal or a limit reached)
    out["bound_valid"] = bool(status in ("Optimal", "Time limit reached", "Iteration limit reached",
                                         "Solution limit reached", "Interrupted by user")
                              and np.isfinite(out.get("dual_bound", out["obj"])))
    # fail-closed: an incumbent is accepted only if HiGHS states that its values are valid and that the
    # primal solution is feasible (2 = kSolutionStatusFeasible); a missing attribute counts as not verified
    pss = getattr(info, "primal_solution_status", None)
    vvalid = bool(getattr(h.getSolution(), "value_valid", False))
    out["value_valid"] = vvalid
    # validity of the returned incumbent: a solution vector of full length, finite objective,
    # bounds and rows met (residual) and integer variables integral, all within 1e-6
    iv = 0.0
    if integ is not None and len(sol) == n and np.any(integ):
        xi = sol[np.asarray(integ, bool)]
        iv = float(np.max(np.abs(xi - np.round(xi)))) if len(xi) else 0.0
    out["int_violation"] = iv
    out["incumbent_ok"] = bool(len(sol) == n and np.isfinite(out["obj"]) and abs(out["obj"]) < 1e30
                               and vvalid and pss is not None and int(pss) == 2
                               and out.get("residual", np.inf) <= 1e-6 and iv <= 1e-6
                               and status not in ("Infeasible", "Unbounded", "Model error", "Solve error"))
    # the dual bound must lie on the correct side of the incumbent (max: dual >= primal; min: dual <= primal)
    if "dual_bound" in out and out["incumbent_ok"] and np.isfinite(out["dual_bound"]):
        tol = 1e-6 * max(1.0, abs(out["obj"]))
        out["dual_side_ok"] = bool(out["dual_bound"] >= out["obj"] - tol if sense == -1
                                   else out["dual_bound"] <= out["obj"] + tol)
    return out


# ----------------------------------------------------------------------------- gap structure
def gap_segments(mask):
    """List of (start, end) index pairs (inclusive) of True runs in a boolean array."""
    m = np.asarray(mask, bool)
    if not m.any():
        return []
    d = np.diff(np.r_[0, m.astype(int), 0])
    s = np.where(d == 1)[0]; e = np.where(d == -1)[0] - 1
    return list(zip(s, e))


def period_bias_bounds(fixed, qd_known, Q_minus, components):
    """[B-, B+] (kWh) and status of the aggregation bias of one settlement period.

    fixed, qd_known: bias and settled value of the fully observed blocks of the period; Q_minus: certified lower
    bound of Q_1 of the period; components: bias components inside the period as returned by
    pipeline.bias_interval (s, e, lo, hi, ..., qd at index 9, status at index 10 when on_fail='mark').
    A period without components is fully observed and its bias is exact (B- = B+ = fixed).  A period that
    contains a component without a valid bound has no certified upper bound: ([nan, inf], status of the
    first failed component).  Failures elsewhere in the record do not affect the period."""
    bad = [c[10] for c in components if len(c) > 10 and c[10] != "ok"]
    if bad:
        return [float("nan"), float("inf")], bad[0]
    Bp = min(fixed + sum(c[3] for c in components), qd_known + sum(c[9] for c in components) - Q_minus)
    Bm = fixed + sum(max(c[2], 0.0) for c in components)
    return [Bm, Bp], "ok"


def anchors_for_gap(s, e, counters, valid, e_obs, gain=1.0, q=10.0, stale_wh=0.0, rel_tol=0.01):
    """Energy that the gap minutes s..e must contain, from the counter readings just before
    and just after the gap.  Counter at minute t includes the energy of minute t (lag-0
    alignment verified in the audit).  Returns (E, tol) in Wh or None if no anchor.

    counters : 1-D counter array (Wh), NaN where invalid
    e_obs    : per-minute observed energy (Wh) of that channel (NaN in gaps)
    """
    n = len(counters)
    a = s - 1
    while a >= 0 and not (valid[a] and np.isfinite(counters[a])):
        a -= 1
    b = e + 1
    while b < n and not (valid[b] and np.isfinite(counters[b])):
        b += 1
    if a < 0 or b >= n:
        return None
    # minutes strictly between a and b that are outside the gap are observed; subtract them
    inner = np.arange(a + 1, b + 1)
    known = inner[(inner < s) | (inner > e)]
    E = (counters[b] - counters[a]) / gain - np.nansum(e_obs[known])
    tol = 2 * q + rel_tol * abs(E) + stale_wh
    return max(E, 0.0), tol, a, b


# ----------------------------------------------------------------------------- reconstruction
def _band_bisect(fun, lo_target, hi_target, lam_lo=-2e5, lam_hi=2e5, it=80):
    """Find lambda such that the nonincreasing function fun(lambda) lies in [lo_target, hi_target]
    (lambda = 0 if already inside).  Returns lambda and whether the band was reachable."""
    v0 = fun(0.0)
    if lo_target <= v0 <= hi_target:
        return 0.0, True
    target = lo_target if v0 < lo_target else hi_target
    a, b = lam_lo, lam_hi
    if not (fun(a) >= target >= fun(b)):
        return (a if fun(a) < target else b), False
    for _ in range(it):
        m = 0.5 * (a + b)
        if fun(m) > target:
            a = m
        else:
            b = m
    return 0.5 * (a + b), True


def reconstruct_gap(G_hat, L_hat, Gmax, Lmin, Lmax, anchors, wG=1.0, wL=1.0, mu=1.0, Gmin=0.0):
    """Counter-anchored, physics-constrained reconstruction of one gap (sequential heuristic).

    Stage 1 (PV):  min sum wG (G - G_hat)^2  s.t. 0 <= G <= Gmax,  |sum G/60 - E_G| <= tol_G
                   -> G = clip(G_hat - lam, 0, Gmax), lam from a 1-D bisection (KKT; exact because wG is
                   constant within the gap, so 1/(2 wG) is absorbed into lam).
    Stage 2 (net): given G, with L = G + I - X,
                   min sum wL (L - L_hat)^2 + mu sum (I + X)
                   s.t. I >= 0, 0 <= X <= G - Lmin, L <= Lmax, |sum I/60 - E_I| <= tol_I, same for X
                   -> I = clip(L_hat - G - (mu + a)/(2 wL), 0, Lmax - G)
                      X = clip(G - L_hat - (mu + b)/(2 wL), 0, G - Lmin), a, b by bisection.
    I and X are each computed against L_hat as if the other were zero (separable surrogate). This is
    exact when I and X do not overlap in time; otherwise the cross term of the load penalty makes it a
    heuristic, and stage 1 ignores the load term. Its gap to the joint problem is measured in E14.
    Returns G, I, X (W) and a status string.
    """
    G_hat = np.asarray(G_hat, float); L_hat = np.asarray(L_hat, float); Gmax = np.asarray(Gmax, float)
    status = []
    Gmin = np.minimum(np.broadcast_to(np.asarray(Gmin, float), G_hat.shape), Gmax)
    gfun = lambda lam: np.clip(G_hat - lam, Gmin, Gmax).sum() / 60
    an = anchors.get("G")
    lam = 0.0
    if an is not None:
        lam, ok = _band_bisect(gfun, an[0] - an[1], an[0] + an[1])
        status.append("G" if ok else "G!")
    G = np.clip(G_hat - lam, Gmin, Gmax)
    k = 1.0 / (2 * max(wL, 1e-12))
    Imax = np.clip(Lmax - G, 0, None)
    Xmax = np.clip(G - Lmin, 0, None)
    ifun = lambda a: np.clip(L_hat - G - (mu + a) * k, 0, Imax).sum() / 60
    xfun = lambda b: np.clip(G - L_hat - (mu + b) * k, 0, Xmax).sum() / 60
    a = b = 0.0
    scale = 1.0 / k   # multipliers measured in W of shift
    for ch, fun in (("I", ifun), ("X", xfun)):
        an = anchors.get(ch)
        if an is None:
            continue
        lam, ok = _band_bisect(lambda z: fun(z * scale), an[0] - an[1], an[0] + an[1], -2e5, 2e5)
        if ch == "I":
            a = lam * scale
        else:
            b = lam * scale
        status.append(ch if ok else ch + "!")
    I = np.clip(L_hat - G - (mu + a) * k, 0, Imax)
    X = np.clip(G - L_hat - (mu + b) * k, 0, Xmax)
    return G, I, X, ("ok" if all("!" not in s for s in status) else "anchor_unreachable:" + ",".join(status))


def reconstruct_gap_qp(G_hat, L_hat, Gmax, Lmin, Lmax, anchors, wG=1.0, wL=1.0, mu=1e-3):
    """Counter-anchored, physics-constrained reconstruction of one gap of n minutes.

    Variables x = [G (n), I (n), X (n)] in W.  Load L = G + I - X.
      min  wG*||G - G_hat||^2 + wL*||L - L_hat||^2 + mu*sum(I + X)      (scaled by 1e-6)
      s.t. 0 <= G <= Gmax,  I, X >= 0,  Lmin <= G + I - X <= Lmax,  X <= G
           |sum(G)/60 - E_G| <= tol_G,  |sum(I)/60 - E_I| <= tol_I,  |sum(X)/60 - E_X| <= tol_X
    anchors: dict channel -> (E, tol) or None
    """
    n = len(G_hat)
    N = 3 * n
    rows, cols, vals, rlo, rhi = [], [], [], [], []
    r = 0
    for t in range(n):  # load bounds
        rows += [r, r, r]; cols += [t, n + t, 2 * n + t]; vals += [1, 1, -1]
        rlo.append(Lmin); rhi.append(Lmax); r += 1
    for t in range(n):  # export cannot exceed generation
        rows += [r, r]; cols += [2 * n + t, t]; vals += [1, -1]
        rlo.append(-INF); rhi.append(0.0); r += 1
    for k, ch in enumerate(("G", "I", "X")):
        an = anchors.get(ch)
        if an is None:
            continue
        E, tol = an
        rows += [r] * n; cols += list(range(k * n, (k + 1) * n)); vals += [1 / 60] * n
        rlo.append(E - tol); rhi.append(E + tol); r += 1
    A = sp.csc_matrix((vals, (rows, cols)), shape=(r, N))
    s = 1e-6
    # objective 0.5 x'Qx + c'x ; L-term couples G, I, X
    Qd = np.zeros(N)
    Qd[:n] += 2 * wG
    B = sp.hstack([sp.eye(n), sp.eye(n), -sp.eye(n)]).tocsc()      # L = B x
    Q = sp.diags(Qd) + 2 * wL * (B.T @ B)
    c = np.zeros(N)
    c[:n] += -2 * wG * G_hat
    c += -2 * wL * (B.T @ L_hat)
    c[n:] += mu
    lo = np.zeros(N)
    hi = np.r_[Gmax, np.full(n, Lmax), Gmax]
    res = solve(c * s, A, rlo, rhi, lo, hi, Q=Q * s)
    x = res["x"]
    if len(x) != N or res["status"] not in ("Optimal",):
        # infeasible anchors (corrupt counter): drop anchors and retry
        res = solve(c * s, A[:2 * n], rlo[:2 * n], rhi[:2 * n], lo, hi, Q=Q * s)
        x = res["x"]
        res["status"] = "anchor_dropped:" + res["status"]
    return x[:n], x[n:2 * n], x[2 * n:], res["status"]


def joint_objective(G, I, X, G_hat, L_hat, wG, wL, mu):
    """Objective of Eq. (9) (scaled by 1e-6) for a candidate reconstruction of one gap."""
    L = G + I - X
    return 1e-6 * float(wG * np.sum((G - G_hat) ** 2) + wL * np.sum((L - L_hat) ** 2) + mu * np.sum(I + X))


def reconstruct_gap_joint(G_hat, L_hat, Gmax, Lmin, Lmax, anchors, wG=1.0, wL=1.0, mu=1.0, Gmin=0.0,
                          pattern=None):
    """Joint (non-sequential) solution of Eq. (9) for one gap.

    pattern=None : convex relaxation without the complementarity I*X = 0 -> its optimum is a
                   LOWER bound on the optimum of Eq. (9) (the true problem is a MIQP).
    pattern=bool array (True = export minute): I = 0 on export minutes, X = 0 on import minutes,
                   a convex QP whose optimum is a FEASIBLE point of Eq. (9) -> UPPER bound.
    Variables x = [G, I, X] (W).  Returns G, I, X, objective (scaled 1e-6), status."""
    G_hat = np.asarray(G_hat, float); L_hat = np.asarray(L_hat, float)
    n = len(G_hat); N = 3 * n
    w0 = max(wG, wL)                        # normalise weights (the minimiser is unchanged)
    wG, wL, mu = wG / w0, wL / w0, mu / w0
    Gmax = np.broadcast_to(np.asarray(Gmax, float), (n,)).copy()
    Gmin = np.minimum(np.broadcast_to(np.asarray(Gmin, float), (n,)), Gmax)
    Lmin = np.broadcast_to(np.asarray(Lmin, float), (n,)); Lmax = np.broadcast_to(np.asarray(Lmax, float), (n,))
    rows, cols, vals, rlo, rhi = [], [], [], [], []
    r = 0
    for t in range(n):
        rows += [r, r, r]; cols += [t, n + t, 2 * n + t]; vals += [1, 1, -1]
        rlo.append(Lmin[t]); rhi.append(Lmax[t]); r += 1
        rows += [r, r]; cols += [2 * n + t, t]; vals += [1, -1]
        rlo.append(-INF); rhi.append(0.0); r += 1
    for k, ch in enumerate(("G", "I", "X")):
        an = anchors.get(ch)
        if an is None:
            continue
        E, tol = an
        rows += [r] * n; cols += list(range(k * n, (k + 1) * n)); vals += [1 / 60] * n
        rlo.append(E - tol); rhi.append(E + tol); r += 1
    import clarabel
    k = 1e-3                                 # work in kW for conditioning
    A = sp.csc_matrix((vals, (rows, cols)), shape=(r, N))
    rlo = np.asarray(rlo, float) * k; rhi = np.asarray(rhi, float) * k
    B = sp.hstack([sp.eye(n), sp.eye(n), -sp.eye(n)]).tocsc()
    Q = sp.diags(np.r_[np.full(n, 2 * wG), np.zeros(2 * n)]) + 2 * wL * (B.T @ B)
    c = np.zeros(N)
    c[:n] += -2 * wG * G_hat * k
    c += -2 * wL * (B.T @ L_hat) * k
    c[n:] += mu * k
    lo = np.r_[Gmin, np.zeros(2 * n)] * k
    hi = np.r_[Gmax, np.maximum(Lmax, 0), Gmax] * k
    if pattern is not None:
        pattern = np.asarray(pattern, bool)
        hi[n:2 * n][pattern] = 0.0          # export minute: no import
        hi[2 * n:][~pattern] = 0.0          # import minute: no export
    # Clarabel form: A x + s = b, s >= 0  (all constraints as <=)
    blocks, rhs = [], []
    fin = np.isfinite(rhi); blocks.append(A[fin]); rhs.append(rhi[fin])
    fin = np.isfinite(rlo); blocks.append(-A[fin]); rhs.append(-rlo[fin])
    E = sp.eye(N, format="csc")
    fin = np.isfinite(hi); blocks.append(E[fin]); rhs.append(hi[fin])
    blocks.append(-E); rhs.append(-lo)
    Ac = sp.vstack(blocks).tocsc(); bc = np.concatenate(rhs)
    st = clarabel.DefaultSettings(); st.verbose = False
    st.tol_gap_abs = st.tol_gap_rel = 1e-9; st.tol_feas = 1e-9
    solver = clarabel.DefaultSolver(sp.triu(Q).tocsc(), c, Ac, bc, [clarabel.NonnegativeConeT(Ac.shape[0])], st)
    sol = solver.solve()
    status = str(sol.status)
    if "Solved" not in status:
        return None, None, None, np.inf, status
    x = np.asarray(sol.x) / k
    G, I, X = x[:n], np.clip(x[n:2 * n], 0, None), np.clip(x[2 * n:], 0, None)
    G = np.clip(G, Gmin, Gmax)
    return G, I, X, joint_objective(G, I, X, G_hat, L_hat, wG * w0, wL * w0, mu * w0), "Optimal"


# ----------------------------------------------------------------------------- certified interval
def bias_interval(I_obs, X_obs, unknown, Gmax, Lmin, Lmax, anchors, block, sense, time_limit=300.0,
                  dt_h=1 / 60, Gmin=None, settled_upper=False, eps=None, net_band=None, x_slack=None):
    """Certified bound of the temporal aggregation bias B_Delta = Q_Delta - Q_1 (kWh) over a
    window whose length is a multiple of `block` and that starts at a block boundary, written in
    the form of Theorem 1:  B = dt * sum_B min(P_B, N_B),  P_B = sum_t p_t, N_B = sum_t n_t,
    p_t - n_t = S_t - D_t,  p, n >= 0.
    sense = +1 -> B- (minimise): minimisation drives p, n to the positive/negative parts, one
                  binary per settlement interval selects the smaller sum; every term is >= 0.
    sense = -1 -> B+ (maximise): p_t n_t = 0 enforced with one binary per minute.
    settled_upper=True -> instead the upper bound of Q_Delta itself (max sum_B min(sum S, sum D)).
    eps given (with sense = -1) -> joint worst-case TSB test:
                  Phi(eps) = max [(1 - eps) B_Delta - eps Q_1]  over the same set, where
                  Q_1 = dt sum_t (S_t - p_t) because p_t is the positive part of S_t - D_t.
                  Phi <= 0 certifies TSB_Delta <= eps on every trajectory of the window.
    Same feasible set as sharing_interval (counter anchors, envelopes, complementarity).
    Returned 'B' and 'Q1' are those of the incumbent trajectory (kWh)."""
    t_start = time.time()
    T, N = I_obs.shape
    assert T % block == 0
    nB = T // block
    unk_idx = [(t, i) for i in range(N) for t in np.where(unknown[:, i])[0]]
    m = len(unk_idx)
    S0 = np.where(unknown, 0, X_obs).sum(1)
    D0 = np.where(unknown, 0, I_obs).sum(1)
    pos = {k: j for j, k in enumerate(unk_idx)}
    # x_slack (W): measurement-error-aware set, export may exceed PV output by x_slack (register error)
    XS = np.zeros_like(np.asarray(Gmax, float)) if x_slack is None else np.asarray(x_slack, float)
    XM = Gmax + XS
    oG, oI, oX, oz = 0, m, 2 * m, 3 * m
    op = 4 * m; on = op + T; ow = on + T; orr = ow + T; oy = orr + nB
    nv = oy + nB
    lo = np.zeros(nv); hi = np.full(nv, INF)
    integ = np.zeros(nv, bool)
    for j, (t, i) in enumerate(unk_idx):
        hi[oG + j] = Gmax[t, i]
        if Gmin is not None:
            lo[oG + j] = min(Gmin[t, i], Gmax[t, i])
        hi[oI + j] = Lmax[t, i]
        hi[oX + j] = XM[t, i]
        hi[oz + j] = 1.0 if XM[t, i] > 0 else 0.0
        integ[oz + j] = XM[t, i] > 0
    hi[ow:ow + T] = 0.0
    hi[oy:oy + nB] = 0.0
    rows, cols, vals, rlo, rhi = [], [], [], [], []
    r = 0

    def add(cs, vs, a, b):
        nonlocal r
        rows.extend([r] * len(cs)); cols.extend(cs); vals.extend(vs); rlo.append(a); rhi.append(b); r += 1

    for j, (t, i) in enumerate(unk_idx):
        add([oG + j, oI + j, oX + j], [1, 1, -1], Lmin[t, i], Lmax[t, i])
        add([oX + j, oG + j], [1, -1], -INF, XS[t, i])
        if XM[t, i] > 0:
            add([oX + j, oz + j], [1, -XM[t, i]], -INF, 0.0)
            add([oI + j, oz + j], [1, Lmax[t, i]], -INF, Lmax[t, i])
    for an in anchors:
        i, s, e = an["house"], an["s"], an["e"]
        js = [pos[(t, i)] for t in range(s, e + 1) if (t, i) in pos]
        for ch, off in (("G", oG), ("I", oI), ("X", oX)):
            if an.get(ch) is None:
                continue
            E, tol = an[ch]
            add([off + j for j in js], [1 / 60] * len(js), E - tol, E + tol)
    byt = {}
    for j, (t, i) in enumerate(unk_idx):
        byt.setdefault(t, []).append(j)
    _add_net_band(add, net_band, byt, oX, oI, S0, D0)
    Mt = (XM.sum(1) + Lmax.sum(1) + S0 + D0) + 1.0
    c = np.zeros(nv)
    if settled_upper:
        # r_B <= sum_B S, r_B <= sum_B D  (exact epigraph of the concave maximisation)
        hi[op:op + T] = 0.0; hi[on:on + T] = 0.0
        for b in range(nB):
            ts = range(b * block, (b + 1) * block)
            cx = [oX + j for t in ts for j in byt.get(t, [])]
            ci = [oI + j for t in ts for j in byt.get(t, [])]
            add([orr + b] + cx, [1] + [-1] * len(cx), -INF, float(S0[b * block:(b + 1) * block].sum()))
            add([orr + b] + ci, [1] + [-1] * len(ci), -INF, float(D0[b * block:(b + 1) * block].sum()))
        c[orr:orr + nB] = dt_h * 1e-3
        A = sp.csc_matrix((vals, (rows, cols)), shape=(r, nv))
        res = solve(c, A, rlo, rhi, lo, hi, integ=integ, sense=-1, time_limit=time_limit)
        return _bias_out(res, 0.0, oI, oX, m, byt, S0, D0, block, nB, dt_h, t_start)
    for t in range(T):
        js = byt.get(t, [])
        cx = [oX + j for j in js]; ci = [oI + j for j in js]
        # p_t - n_t - sum X_unk + sum I_unk = S0_t - D0_t
        add([op + t, on + t] + cx + ci, [1, -1] + [-1] * len(cx) + [1] * len(ci), S0[t] - D0[t], S0[t] - D0[t])
        if sense == -1:
            if js:
                hi[ow + t] = 1.0; integ[ow + t] = True
                add([op + t, ow + t], [1, -Mt[t]], -INF, 0.0)           # p_t <= M w_t
                add([on + t, ow + t], [1, Mt[t]], -INF, Mt[t])          # n_t <= M (1 - w_t)
            else:
                d = S0[t] - D0[t]
                lo[op + t] = hi[op + t] = max(d, 0.0); lo[on + t] = hi[on + t] = max(-d, 0.0)
    for b in range(nB):
        ts = list(range(b * block, (b + 1) * block))
        has = any(byt.get(t) for t in ts)
        if sense == -1:     # r_B <= P_B, r_B <= N_B
            add([orr + b] + [op + t for t in ts], [1] + [-1] * block, -INF, 0.0)
            add([orr + b] + [on + t for t in ts], [1] + [-1] * block, -INF, 0.0)
        else:               # r_B >= P_B - M y_B, r_B >= N_B - M (1 - y_B), r_B >= 0
            MB = float(Mt[ts].sum())
            hi[oy + b] = 1.0; integ[oy + b] = True
            add([orr + b] + [op + t for t in ts] + [oy + b], [1] + [-1] * block + [MB], 0.0, INF)
            add([orr + b] + [on + t for t in ts] + [oy + b], [1] + [-1] * block + [-MB], -MB, INF)
    k = dt_h * 1e-3
    const = 0.0
    if eps is None:
        c[orr:orr + nB] = k
    else:
        assert sense == -1
        c[orr:orr + nB] = (1 - eps) * k
        c[op:op + T] += eps * k                       # -eps Q_1 = -eps dt sum (S0 + sum X_unk - p)
        for j in range(m):
            c[oX + j] -= eps * k
        const = -eps * k * float(S0.sum())
    A = sp.csc_matrix((vals, (rows, cols)), shape=(r, nv))
    res = solve(c, A, rlo, rhi, lo, hi, integ=integ, sense=sense, time_limit=time_limit)
    out = _bias_out(res, const, oI, oX, m, byt, S0, D0, block, nB, dt_h, t_start)
    if sense == 1 and eps is None:
        out["value"] = max(out["value"], 0.0)     # Theorem 1: every term is non-negative
    return out


def _bias_out(res, const, oI, oX, m, byt, S0, D0, block, nB, dt_h, t_start):
    """Bound (dual), incumbent, gaps and the incumbent trajectory's Q_1, Q_Delta (kWh)."""
    dual = res.get("dual_bound", res["obj"]) + const
    primal = res["obj"] + const
    out = {"status": res["status"], "value": dual, "primal": primal, "gap": res.get("mip_gap", 0.0),
           "abs_gap": abs(dual - primal), "residual": res.get("residual", np.nan),
           "runtime": time.time() - t_start, "incumbent_ok": res.get("incumbent_ok", False),
           "int_violation": res.get("int_violation", np.nan), "dual_side_ok": res.get("dual_side_ok", True),
           "bound_valid": res.get("bound_valid", False), "value_valid": res.get("value_valid", False)}
    x = res["x"]
    # the incumbent trajectory is reported only if it is a verified feasible point of the set
    if out["incumbent_ok"] and len(x) >= 3 * m and np.all(np.isfinite(x[:3 * m])):
        S = S0.astype(float).copy(); D = D0.astype(float).copy()
        for t, js in byt.items():
            S[t] += x[[oX + j for j in js]].sum(); D[t] += x[[oI + j for j in js]].sum()
        q1v = float(np.minimum(S, D).sum() * dt_h * 1e-3)
        qd = float(np.minimum(S.reshape(nB, block).sum(1), D.reshape(nB, block).sum(1)).sum() * dt_h * 1e-3)
        out.update(Q1=q1v, QD=qd, B=qd - q1v)
    return out


def _add_net_band(add, net_band, byt, oX, oI, S0, D0):
    """Optional community aggregate net-energy evidence (Proposition 5, step 17): for every
    (t0, t1, lo_Wh, hi_Wh) the community net energy sum_{t0..t1} (S_t - D_t) dt lies in [lo, hi]."""
    for t0, t1, a, b in net_band or ():
        cx = [oX + j for t in range(t0, t1 + 1) for j in byt.get(t, [])]
        ci = [oI + j for t in range(t0, t1 + 1) for j in byt.get(t, [])]
        if not cx and not ci:
            continue
        base = float((S0[t0:t1 + 1] - D0[t0:t1 + 1]).sum()) / 60
        add(cx + ci, [1 / 60] * len(cx) + [-1 / 60] * len(ci), a - base, b - base)


def sharing_interval(I_obs, X_obs, unknown, Gmax, Lmin, Lmax, anchors, sense, time_limit=300.0,
                     G_anch=None, dt_h=1 / 60, Gmin=None, net_band=None, x_slack=None):
    """Bound the community shared energy over a window.

    I_obs, X_obs : [T, N] observed import/export (W); values at unknown minutes ignored
    unknown      : [T, N] bool
    Gmax, Lmin, Lmax : [T, N] envelopes (W) for unknown minutes
    anchors      : list of dicts {house, s, e, I:(E,tol), X:(E,tol), G:(E,tol)} (indices within window)
    sense        : +1 -> Q- (minimise), -1 -> Q+ (maximise)
    Returns dict with value (bound valid in the stated direction), status, gap.
    """
    t_start = time.time()
    T, N = I_obs.shape
    unk_idx = [(t, i) for i in range(N) for t in np.where(unknown[:, i])[0]]
    m = len(unk_idx)
    if m == 0:
        S = X_obs.sum(1); D = I_obs.sum(1)
        v = float(np.minimum(S, D).sum() * dt_h * 1e-3)
        return {"value": v, "status": "no_unknown", "gap": 0.0, "bound_valid": True}
    pos = {k: j for j, k in enumerate(unk_idx)}
    XS = np.zeros_like(np.asarray(Gmax, float)) if x_slack is None else np.asarray(x_slack, float)
    XM = Gmax + XS
    # variable layout: G(m) I(m) X(m) z(m) | q(T) | y(T)  (y only used for sense=+1)
    oG, oI, oX, oz = 0, m, 2 * m, 3 * m
    oq = 4 * m
    oy = oq + T
    nv = oy + T
    lo = np.zeros(nv); hi = np.full(nv, INF)
    integ = np.zeros(nv, bool)
    for j, (t, i) in enumerate(unk_idx):
        hi[oG + j] = Gmax[t, i]
        if Gmin is not None:
            lo[oG + j] = min(Gmin[t, i], Gmax[t, i])
        hi[oI + j] = Lmax[t, i]
        hi[oX + j] = XM[t, i]
        hi[oz + j] = 1.0
        integ[oz + j] = XM[t, i] > 0
        if XM[t, i] <= 0:
            hi[oz + j] = 0.0
    hi[oy:oy + T] = 1.0
    integ[oy:oy + T] = sense == 1
    rows, cols, vals, rlo, rhi = [], [], [], [], []
    r = 0

    def add(cs, vs, a, b):
        nonlocal r
        rows.extend([r] * len(cs)); cols.extend(cs); vals.extend(vs); rlo.append(a); rhi.append(b); r += 1

    for j, (t, i) in enumerate(unk_idx):
        add([oG + j, oI + j, oX + j], [1, 1, -1], Lmin[t, i], Lmax[t, i])      # load bounds
        add([oX + j, oG + j], [1, -1], -INF, XS[t, i])                         # X <= G (+ slack)
        if XM[t, i] > 0:                                                      # complementarity
            add([oX + j, oz + j], [1, -XM[t, i]], -INF, 0.0)                   # X <= Gmax z
            add([oI + j, oz + j], [1, Lmax[t, i]], -INF, Lmax[t, i])           # I <= Lmax (1-z)
    for an in anchors:
        i, s, e = an["house"], an["s"], an["e"]
        js = [pos[(t, i)] for t in range(s, e + 1) if (t, i) in pos]
        for ch, off in (("G", oG), ("I", oI), ("X", oX)):
            if an.get(ch) is None:
                continue
            E, tol = an[ch]
            add([off + j for j in js], [1 / 60] * len(js), E - tol, E + tol)
    S0 = np.where(unknown, 0, X_obs).sum(1)
    D0 = np.where(unknown, 0, I_obs).sum(1)
    M = (XM.sum(1) + Lmax.sum(1) + S0 + D0) + 1.0
    byt = {}
    for j, (t, i) in enumerate(unk_idx):
        byt.setdefault(t, []).append(j)
    _add_net_band(add, net_band, byt, oX, oI, S0, D0)
    for t in range(T):
        js = byt.get(t, [])
        cx = [oX + j for j in js]; ci = [oI + j for j in js]
        if sense == -1:   # q <= S, q <= D
            add([oq + t] + cx, [1] + [-1] * len(cx), -INF, S0[t])
            add([oq + t] + ci, [1] + [-1] * len(ci), -INF, D0[t])
        else:             # q >= S - M y, q >= D - M(1-y)
            if js:
                add([oq + t] + cx + [oy + t], [1] + [-1] * len(cx) + [M[t]], S0[t], INF)
                add([oq + t] + ci + [oy + t], [1] + [-1] * len(ci) + [-M[t]], D0[t] - M[t], INF)
            else:
                lo[oq + t] = min(S0[t], D0[t])
            if not js:
                hi[oy + t] = 0.0
    c = np.zeros(nv)
    c[oq:oq + T] = dt_h * 1e-3          # kWh
    A = sp.csc_matrix((vals, (rows, cols)), shape=(r, nv))
    res = solve(c, A, rlo, rhi, lo, hi, integ=integ, sense=sense, time_limit=time_limit)
    out = {"status": res["status"], "obj": res["obj"]}
    # a valid bound is the dual bound for the MILP (lower for min, upper for max)
    out["value"] = res.get("dual_bound", res["obj"])
    out["primal"] = res["obj"]
    out["gap"] = res.get("mip_gap", 0.0)
    out["abs_gap"] = abs(out["value"] - out["primal"])
    out["residual"] = res.get("residual", np.nan)
    out["runtime"] = time.time() - t_start
    out["incumbent_ok"] = res.get("incumbent_ok", False)
    out["dual_side_ok"] = res.get("dual_side_ok", True)
    out["bound_valid"] = res.get("bound_valid", False)
    out["value_valid"] = res.get("value_valid", False)
    if len(res["x"]) == nv:
        out["q"] = res["x"][oq:oq + T]
    return out

