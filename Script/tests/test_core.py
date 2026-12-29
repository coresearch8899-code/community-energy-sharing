"""Small exhaustive-enumeration tests of the core results of TRACE-Flex.

Run from the code folder:   python tests/test_core.py      (or: python -m pytest tests)
No data files are needed except for test_battery_balance_results, which reads results/battery_value.json.

Tested:
  * Theorem 1: Q_Delta - Q_1 equals the within-interval netting bias, is >= 0 and grows over nested intervals
  * sharing_interval: Q- and Q+ equal the minimum and maximum of Q_1 over an enumerated feasible set
    (all breakpoints lie on the grid, so the enumeration contains the exact extremes)
  * bias_interval: B- and B+ likewise; the joint test Phi(eps) equals the enumerated maximum of
    (1 - eps) B - eps Q_1, so Phi <= 0 certifies TSB <= eps
  * counter anchors restrict the set (bounds remain valid and become no wider)
  * units: powers in W, anchors in Wh, outputs in kWh
  * the battery energy balance of results/battery_value.json
"""
import itertools
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import trace_flex as tf  # noqa: E402

DT = 1 / 60
TOL = 1e-6


# ----------------------------------------------------------------------------- helpers
def q_of(S, D, block=1):
    """Shared energy in kWh for S, D in W at 1-min resolution."""
    return tf.sharing(np.asarray(S) / 1000, np.asarray(D) / 1000, block, DT)


def instance():
    """Two houses, four minutes, one house unknown in minutes 1-2 (two unknown cells).
    Unknown cell: G in {0..Gmax}, L in {Lmin..Lmax}; I = max(L-G, 0), X = max(G-L, 0).
    Values are multiples of 500 W so that every breakpoint of the piecewise-linear objectives
    (S = D, G = L, bound limits) lies on the 500 W grid."""
    T, N = 4, 2
    I_obs = np.array([[0, 1000], [0, 1500], [0, 500], [1000, 0]], float)
    X_obs = np.array([[1500, 0], [0, 0], [0, 0], [0, 500]], float)
    unknown = np.zeros((T, N), bool)
    unknown[1, 0] = unknown[2, 0] = True
    Gmax = np.full((T, N), 2000.0)
    Lmin = np.full((T, N), 0.0)
    Lmax = np.full((T, N), 1500.0)
    return I_obs, X_obs, unknown, Gmax, Lmin, Lmax


def enumerate_set(I_obs, X_obs, unknown, Gmax, Lmin, Lmax, anchors=(), step=500.0):
    """All grid trajectories of the feasible set: yields (S, D) community surplus/deficit in W."""
    cells = list(zip(*np.where(unknown)))
    grids = []
    for t, i in cells:
        gs = np.arange(0, Gmax[t, i] + 1e-9, step)
        ls = np.arange(Lmin[t, i], Lmax[t, i] + 1e-9, step)
        grids.append([(g, l) for g in gs for l in ls])
    for combo in itertools.product(*grids):
        I = I_obs.copy(); X = X_obs.copy(); G = np.zeros_like(I)
        for (t, i), (g, l) in zip(cells, combo):
            I[t, i] = max(l - g, 0.0); X[t, i] = max(g - l, 0.0); G[t, i] = g
        ok = True
        for an in anchors:
            i, s, e = an["house"], an["s"], an["e"]
            for ch, arr in (("G", G), ("I", I), ("X", X)):
                if an.get(ch) is None:
                    continue
                E, tol = an[ch]
                val = arr[s:e + 1, i].sum() / 60          # Wh
                if not (E - tol - 1e-9 <= val <= E + tol + 1e-9):
                    ok = False
        if ok:
            yield X.sum(1), I.sum(1)


# ----------------------------------------------------------------------------- Theorem 1
def test_theorem1_identity_sign_nesting():
    rng = np.random.default_rng(0)
    for _ in range(200):
        S = rng.uniform(0, 5, 120) * (rng.random(120) < 0.6)
        D = rng.uniform(0, 5, 120) * (rng.random(120) < 0.6)
        q1 = tf.sharing(S, D, 1)
        prev = 0.0
        for b in (5, 15, 30, 60):              # nested ladder: each divides the next
            bias, qd, q1b = tf.aggregation_bias(S, D, b)
            assert abs(q1b - q1) < TOL
            assert abs((qd - q1) - bias) < 1e-9, "Theorem 1 identity"
            assert bias >= -1e-12, "bias is non-negative"
            assert bias >= prev - 1e-12, "bias grows over nested intervals"
            prev = bias


def virtual_battery(S, D, b, E0):
    """Simulate Corollary 1 at 1 min: an ideal (lossless, unlimited power and capacity) store with
    initial state of charge E0 (kWh) that, in every interval of b minutes, discharges into the first
    deficits and charges from the first surpluses, each up to the netted energy
    m = min(sum surplus, sum deficit), so it is cyclic (same SOC at every interval boundary).
    Returns the shared energy min(S, D) + discharge (kWh) and the SOC trajectory (kWh);
    a store that would have to go below zero stops discharging (returned shared energy is then lower)."""
    soc = E0; shared = 0.0; traj = [soc]
    for k in range(0, len(S), b):
        s, d = S[k:k + b], D[k:k + b]
        sur = np.clip(s - d, 0, None) * DT; dfc = np.clip(d - s, 0, None) * DT
        m = min(sur.sum(), dfc.sum())
        ch_left = dis_left = m
        for t in range(len(s)):
            shared += min(s[t], d[t]) * DT
            dis = min(dfc[t], dis_left, soc)          # cannot discharge below empty
            ch = min(sur[t], ch_left)
            soc += ch - dis; dis_left -= dis; ch_left -= ch; shared += dis
            traj.append(soc)
    return shared, np.array(traj)


def test_theorem1_virtual_battery():
    """Corollary 1: an ideal store with sufficient initial SOC and cyclic SOC over every settlement
    interval, moving surplus to deficit within the interval, reproduces Q_Delta when applied at 1 min."""
    rng = np.random.default_rng(1)
    for _ in range(100):
        S = rng.uniform(0, 4, 60) * (rng.random(60) < 0.6); D = rng.uniform(0, 4, 60) * (rng.random(60) < 0.6)
        for b in (5, 15, 60):
            E0 = float(np.clip(D - S, 0, None).sum() * DT)       # sufficient: covers every deficit
            q, soc = virtual_battery(S, D, b, E0)
            assert abs(q - tf.sharing(S, D, b)) < 1e-9, "Q_Delta reproduced"
            assert soc.min() >= -1e-12, "SOC never negative"
            assert np.allclose(soc[::b], E0, atol=1e-9), "SOC cyclic at every interval boundary"


def test_deficit_before_surplus():
    """Within one interval the deficit precedes the surplus: settlement nets them, so the virtual store
    must start charged (it discharges first and is refilled later in the same interval).  With an empty
    store the 1-min sharing cannot reach Q_Delta."""
    S = np.array([0.0, 0.0, 3.0, 1.0]); D = np.array([2.0, 1.0, 0.0, 0.0])     # kW
    q1, q4 = tf.sharing(S, D, 1), tf.sharing(S, D, 4)
    assert abs(q1) < 1e-12 and abs(q4 - 3 * DT) < 1e-12
    bias, qd, _ = tf.aggregation_bias(S, D, 4)
    assert abs(bias - 3 * DT) < 1e-12 and abs(qd - q4) < 1e-12, "Theorem 1 with deficit first"
    q_empty, _ = virtual_battery(S, D, 4, 0.0)
    assert q_empty < q4 - 1e-9, "an initially empty store cannot reproduce Q_Delta"
    q_full, soc = virtual_battery(S, D, 4, 3 * DT)
    assert abs(q_full - q4) < 1e-12 and abs(soc[-1] - 3 * DT) < 1e-12 and soc.min() >= -1e-12
    # the same holds in the MILP bound: house 0 unknown in minute 0 can only be bounded, and the
    # certified bias must contain the deficit-first trajectory
    I_obs = np.array([[2000.0, 0], [1000, 0], [0, 0], [0, 0]]); X_obs = np.array([[0.0, 0], [0, 0], [3000, 0], [1000, 0]])
    unknown = np.zeros((4, 2), bool); unknown[0, 0] = True
    G = np.full((4, 2), 2000.0); Lmin = np.zeros((4, 2)); Lmax = np.full((4, 2), 2000.0)
    lo = tf.bias_interval(I_obs, X_obs, unknown, G, Lmin, Lmax, [], 4, sense=1)
    hi = tf.bias_interval(I_obs, X_obs, unknown, G, Lmin, Lmax, [], 4, sense=-1)
    assert lo["value"] - 1e-6 <= bias <= hi["value"] + 1e-6


# ----------------------------------------------------------------------------- MILP bounds
def test_sharing_interval_equals_enumeration():
    I_obs, X_obs, unknown, Gmax, Lmin, Lmax = instance()
    vals = [q_of(S, D) for S, D in enumerate_set(I_obs, X_obs, unknown, Gmax, Lmin, Lmax)]
    lo = tf.sharing_interval(I_obs, X_obs, unknown, Gmax, Lmin, Lmax, [], sense=1)
    hi = tf.sharing_interval(I_obs, X_obs, unknown, Gmax, Lmin, Lmax, [], sense=-1)
    assert lo["status"] == "Optimal" and hi["status"] == "Optimal"
    assert lo["value"] <= min(vals) + TOL and hi["value"] >= max(vals) - TOL, "bounds valid"
    assert abs(lo["value"] - min(vals)) < 1e-5 and abs(hi["value"] - max(vals)) < 1e-5, "bounds exact"


def test_anchor_restricts_set_and_units():
    I_obs, X_obs, unknown, Gmax, Lmin, Lmax = instance()
    # anchor: house 0 exported 25 Wh +- 1 Wh over minutes 1-2 (e.g. 1500 W for one minute)
    anchors = [{"house": 0, "s": 1, "e": 2, "X": (25.0, 1.0)}]
    vals = [q_of(S, D) for S, D in enumerate_set(I_obs, X_obs, unknown, Gmax, Lmin, Lmax, anchors)]
    assert vals, "anchored set is non-empty"
    lo = tf.sharing_interval(I_obs, X_obs, unknown, Gmax, Lmin, Lmax, anchors, sense=1)
    hi = tf.sharing_interval(I_obs, X_obs, unknown, Gmax, Lmin, Lmax, anchors, sense=-1)
    lo0 = tf.sharing_interval(I_obs, X_obs, unknown, Gmax, Lmin, Lmax, [], sense=1)
    hi0 = tf.sharing_interval(I_obs, X_obs, unknown, Gmax, Lmin, Lmax, [], sense=-1)
    assert lo["value"] <= min(vals) + TOL and hi["value"] >= max(vals) - TOL
    assert lo["value"] >= lo0["value"] - TOL and hi["value"] <= hi0["value"] + TOL, "anchor narrows"
    # units: one minute at 1 kW of fully shared power is 1/60 kWh
    one = tf.sharing_interval(np.array([[1000.0, 0.0]]), np.array([[0.0, 1000.0]]),
                              np.zeros((1, 2), bool), *[np.ones((1, 2))] * 3, [], sense=1)
    assert abs(one["value"] - 1 / 60) < 1e-12


def test_bias_interval_and_joint_test_equal_enumeration():
    I_obs, X_obs, unknown, Gmax, Lmin, Lmax = instance()
    traj = list(enumerate_set(I_obs, X_obs, unknown, Gmax, Lmin, Lmax))
    for block in (2, 4):
        B = [q_of(S, D, block) - q_of(S, D) for S, D in traj]
        lo = tf.bias_interval(I_obs, X_obs, unknown, Gmax, Lmin, Lmax, [], block, sense=1)
        hi = tf.bias_interval(I_obs, X_obs, unknown, Gmax, Lmin, Lmax, [], block, sense=-1)
        assert lo["value"] <= min(B) + TOL and hi["value"] >= max(B) - TOL, "bias bounds valid"
        assert abs(lo["value"] - min(B)) < 1e-5 and abs(hi["value"] - max(B)) < 1e-5, "bias bounds exact"
        for eps in (0.1, 0.3, 0.5):
            phi = [(1 - eps) * b - eps * q_of(S, D) for b, (S, D) in zip(B, traj)]
            r = tf.bias_interval(I_obs, X_obs, unknown, Gmax, Lmin, Lmax, [], block, sense=-1, eps=eps)
            assert r["value"] >= max(phi) - TOL and abs(r["value"] - max(phi)) < 1e-5, "joint test exact"
            tsb = [b / (q_of(S, D) + b) if q_of(S, D) + b > 0 else 0.0 for b, (S, D) in zip(B, traj)]
            if r["value"] <= 0:
                assert max(tsb) <= eps + 1e-9, "Phi <= 0 certifies TSB <= eps"
            else:
                assert max(tsb) > eps - 1e-9, "Phi > 0 only if some trajectory exceeds eps"


def test_settled_upper_bound():
    I_obs, X_obs, unknown, Gmax, Lmin, Lmax = instance()
    qd = [q_of(S, D, 2) for S, D in enumerate_set(I_obs, X_obs, unknown, Gmax, Lmin, Lmax)]
    r = tf.bias_interval(I_obs, X_obs, unknown, Gmax, Lmin, Lmax, [], 2, sense=-1, settled_upper=True)
    assert abs(r["value"] - max(qd)) < 1e-5


def test_corollary2_counterexample():
    """Corollary 2: one exporting and one importing house, totals e over two unknown minutes; the counters
    allow Q_1 = e or 0, so the minimax radius is e/2 and the MILP interval is [0, e]."""
    I_obs = np.zeros((2, 2)); X_obs = np.zeros((2, 2)); unknown = np.ones((2, 2), bool)
    Gmax = np.array([[1000.0, 0.0], [1000.0, 0.0]]); Lmin = np.zeros((2, 2)); Lmax = np.array([[0.0, 1000.0]] * 2)
    e_wh = 1000 / 60
    anchors = [{"house": 0, "s": 0, "e": 1, "X": (e_wh, 0.0), "I": (0.0, 0.0)},
               {"house": 1, "s": 0, "e": 1, "I": (e_wh, 0.0), "X": (0.0, 0.0)}]
    lo = tf.sharing_interval(I_obs, X_obs, unknown, Gmax, Lmin, Lmax, anchors, sense=1)
    hi = tf.sharing_interval(I_obs, X_obs, unknown, Gmax, Lmin, Lmax, anchors, sense=-1)
    assert abs(lo["value"]) < 1e-6 and abs(hi["value"] - e_wh / 1000) < 1e-6
    # the community net power in each minute (Corollary 3) identifies Q_1 exactly
    for net in ((0.0, 0.0), (1000.0, -1000.0)):          # both in minute 0, or export first
        band = [(t, t, net[t] / 60, net[t] / 60) for t in range(2)]
        lo = tf.sharing_interval(I_obs, X_obs, unknown, Gmax, Lmin, Lmax, anchors, sense=1, net_band=band)
        hi = tf.sharing_interval(I_obs, X_obs, unknown, Gmax, Lmin, Lmax, anchors, sense=-1, net_band=band)
        q = 0.5 * (2 * e_wh - sum(abs(n) / 60 for n in net)) / 1000
        assert abs(lo["value"] - q) < 1e-6 and abs(hi["value"] - q) < 1e-6, "Corollary 3: identified"
    # a two-minute aggregate leaves exactly the Theorem-1 bias unidentified
    band = [(0, 1, 0.0, 0.0)]
    lo = tf.sharing_interval(I_obs, X_obs, unknown, Gmax, Lmin, Lmax, anchors, sense=1, net_band=band)
    hi = tf.sharing_interval(I_obs, X_obs, unknown, Gmax, Lmin, Lmax, anchors, sense=-1, net_band=band)
    assert abs(lo["value"]) < 1e-6 and abs(hi["value"] - e_wh / 1000) < 1e-6


def test_corollary3_bound_random():
    """Corollary 3: with exact counters and the per-minute community net power known to +-e_t, the
    certified interval has width at most sum e_t dt (tau = 0)."""
    rng = np.random.default_rng(7)
    for _ in range(5):
        T, N = 6, 3
        G = rng.choice([0.0, 500.0, 1000.0, 1500.0], (T, N)); L = rng.choice([0.0, 500.0, 1000.0], (T, N))
        P = L - G; I_true = np.clip(P, 0, None); X_true = np.clip(-P, 0, None)
        unknown = np.zeros((T, N), bool); unknown[1:5, 0] = True; unknown[2:4, 1] = True
        Gmax = np.full((T, N), 1500.0); Lmin = np.zeros((T, N)); Lmax = np.full((T, N), 1000.0)
        anchors = []
        for i, (s, e) in ((0, (1, 4)), (1, (2, 3))):
            anchors.append({"house": i, "s": s, "e": e, "X": (X_true[s:e + 1, i].sum() / 60, 0.0),
                            "I": (I_true[s:e + 1, i].sum() / 60, 0.0), "G": (G[s:e + 1, i].sum() / 60, 0.0)})
        err = 50.0                                                     # W, per minute
        net = (X_true - I_true).sum(1)
        band = [(t, t, (net[t] - err) / 60, (net[t] + err) / 60) for t in range(T)]
        lo = tf.sharing_interval(I_true, X_true, unknown, Gmax, Lmin, Lmax, anchors, sense=1, net_band=band)
        hi = tf.sharing_interval(I_true, X_true, unknown, Gmax, Lmin, Lmax, anchors, sense=-1, net_band=band)
        q = q_of(X_true.sum(1), I_true.sum(1))
        assert lo["value"] - 1e-6 <= q <= hi["value"] + 1e-6, "interval contains the truth"
        assert hi["value"] - lo["value"] <= T * err / 60 / 1000 + 1e-6, "width within the Corollary 3 bound"


# ----------------------------------------------------------------------------- battery
def test_partial_final_block():
    """A record whose length is not a multiple of the interval: the final partial block is its own
    interval, coarse and fine sharing cover the same samples and Theorem 1 holds exactly."""
    rng = np.random.default_rng(5)
    for n in (7, 61, 119, 1441):
        S = rng.uniform(0, 4, n); D = rng.uniform(0, 4, n)
        for b in (5, 15, 60):
            bias, qd, q1 = tf.aggregation_bias(S, D, b)
            assert abs(q1 - float(np.minimum(S, D).sum() * DT)) < 1e-12, "fine sharing uses every sample"
            assert abs((qd - q1) - bias) < 1e-9 and bias >= -1e-12
            full = (n // b) * b
            manual = (sum(min(S[k:k + b].sum(), D[k:k + b].sum()) for k in range(0, full, b))
                      + (min(S[full:].sum(), D[full:].sum()) if full < n else 0.0)) * DT
            assert abs(qd - manual) < 1e-9, "partial block settled as its own interval"
    # 7 minutes, 5-min interval: blocks [0-4] and [5-6]
    S = np.array([1, 0, 0, 0, 0, 0, 1.0]); D = np.array([0, 1, 0, 0, 0, 1, 0.0])
    assert abs(tf.sharing(S, D, 5) - 2 * DT) < 1e-12 and abs(tf.sharing(S, D, 1)) < 1e-12


def test_incumbent_validity_flags():
    """Solutions reported as incumbents are verified: full length, finite objective, residual and
    integrality within 1e-6, dual bound on the correct side."""
    I_obs, X_obs, unknown, Gmax, Lmin, Lmax = instance()
    for sense in (1, -1):
        r = tf.bias_interval(I_obs, X_obs, unknown, Gmax, Lmin, Lmax, [], 2, sense=sense)
        assert r["incumbent_ok"] and r["dual_side_ok"] and r["int_violation"] <= 1e-6 and r["value_valid"]
    r = tf.bias_interval(I_obs, X_obs, unknown, Gmax, Lmin, Lmax, [], 2, sense=-1, eps=0.3)
    assert r["incumbent_ok"] and "B" in r and "Q1" in r
    # an infeasible anchor: no incumbent may be reported
    bad = [{"house": 0, "s": 1, "e": 2, "X": (1.0e6, 1.0)}]
    r = tf.bias_interval(I_obs, X_obs, unknown, Gmax, Lmin, Lmax, bad, 2, sense=-1, eps=0.3)
    assert not r["incumbent_ok"] and "B" not in r


def test_solver_outcomes_and_margin():
    """Relaxation is raised only for a proven infeasible set; a time limit or numerical failure
    without a bound is retried and then reported, never relaxed.  An LP subproblem (no integer
    variable) returns its optimal objective as the bound.  Certification needs Phi + delta <= 0."""
    import pipeline as pl
    ok = {"value": 1.0, "status": "Optimal"}
    inf = {"value": np.nan, "status": "Infeasible"}
    tl = {"value": np.nan, "status": "Time limit reached"}
    assert pl._ladder_step((ok, ok), 0, 0, 60) == "ok"
    assert pl._ladder_step((ok, inf), 0, 0, 60) == "relax"
    assert pl._ladder_step((ok, tl), 0, 0, 60) == "retry"
    for args in (((ok, tl), 0, 1, 240), ((inf, inf), 3, 0, 60)):
        try:
            pl._ladder_step(*args); raise AssertionError("SolverFailure expected")
        except pl.SolverFailure:
            pass
    # LP: max x s.t. x <= 2  -> bound 2, valid
    import scipy.sparse as sp
    r = tf.solve([1.0], sp.csc_matrix([[1.0]]), [-np.inf], [2.0], [0.0], [10.0], integ=np.array([False]), sense=-1)
    assert r["status"] == "Optimal" and abs(r["dual_bound"] - 2.0) < 1e-9 and r["bound_valid"] and r["dual_side_ok"]
    # infeasible: no bound, no incumbent
    r = tf.solve([1.0], sp.csc_matrix([[1.0]]), [5.0], [6.0], [0.0], [1.0], integ=np.array([True]), sense=-1)
    assert r["status"] == "Infeasible" and not r["bound_valid"] and not r["incumbent_ok"]
    assert pl.DELTA_NUM > 0


def _skip(msg):
    try:
        import pytest
        pytest.skip(msg)
    except ImportError:
        raise _Skipped(msg)


class _Skipped(Exception):
    pass


def test_battery_balance_results():
    p = HERE.parent.parent / "results" / "battery_value.json"
    if not p.exists():
        _skip("results/battery_value.json not available (run s09b_battery_value.py)")
    d = json.load(open(p, encoding="utf-8"))
    eta = d["battery"]["eta"]; cI = d["tariff_THB_per_kWh"]["import"]; cX = d["tariff_THB_per_kWh"]["export"]
    for k in ("synthetic_year", "adihome_month"):
        b = d[k]
        soc = b["SOC0_kWh"] + eta * b["E_ch_kWh"] - b["E_dis_kWh"] / eta
        assert abs(soc - b["SOCend_kWh"]) < 1e-6, "state-of-charge balance"
        loss = b["E_ch_kWh"] - b["E_dis_kWh"] - (b["SOCend_kWh"] - b["SOC0_kWh"])
        assert abs(loss - b["round_trip_loss_kWh"]) < 1e-6
        v = cI * b["E_dis_kWh"] - cX * b["E_ch_kWh"] + cI * (b["SOCend_kWh"] - b["SOC0_kWh"])
        assert abs(v - b["value_net_THB"]) < 1e-6
        assert d["battery"]["soc_min"] * d["battery"]["E"] - 1e-9 <= b["SOCend_kWh"] <= d["battery"]["E"] + 1e-9
        mc = d.get(k + "_minute_checks")
        if mc:     # minute-level dispatch checks written by s09b_battery_value.py
            assert mc["max_SOC_recursion_error_kWh"] < 1e-9 and abs(mc["balance_residual_kWh"]) < 1e-9
            for flag in ("SOC_within_limits", "power_within_limit", "charge_only_from_surplus",
                         "discharge_only_into_deficit", "no_simultaneous_charge_discharge"):
                assert mc[flag], flag
            assert abs(mc["loss_kWh"] - b["round_trip_loss_kWh"]) < 1e-6
    assert d["synthetic_year"].get("synthetic_year_days", 349) == 349
    if "synthetic_year_minute_checks" in d:
        assert d["synthetic_year_minute_checks"]["minutes"] == 349 * 1440


if __name__ == "__main__":
    fails = skips = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print("ok  ", name)
            except _Skipped as e:
                skips += 1; print("SKIP", name, e)
            except AssertionError as e:
                fails += 1; print("FAIL", name, e)
    print(f"{fails} failed, {skips} skipped")
    sys.exit(1 if fails else 0)


def test_period_bias_bounds_complete_and_failed_periods():
    """A fully observed period has an exact, finite bias (B- = B+ = fixed part); a component without a valid
    bound makes only the period that contains it uncertified, with its status (s17f review fix)."""
    B, st = tf.period_bias_bounds(fixed=0.088, qd_known=1.471, Q_minus=1.383, components=[])
    assert st == "ok" and np.isfinite(B[1]) and abs(B[0] - 0.088) < 1e-12 and abs(B[1] - 0.088) < 1e-9
    ok = (0, 59, 0.1, 0.4, "Optimal", "Optimal", 0.0, 0.0, 0, 2.0, "ok")
    B, st = tf.period_bias_bounds(0.5, 3.0, 2.0, [ok])
    assert st == "ok" and abs(B[0] - 0.6) < 1e-12 and abs(B[1] - min(0.9, 3.0)) < 1e-12
    bad = (60, 119, float("nan"), float("inf"), None, None, float("nan"), float("nan"), 0, float("inf"),
           "infeasible_frozen")
    B, st = tf.period_bias_bounds(0.5, 3.0, 2.0, [ok, bad])
    assert st == "infeasible_frozen" and np.isinf(B[1])
    # the legacy 10-field component (on_fail="raise") is still accepted
    B, st = tf.period_bias_bounds(0.5, 3.0, 2.0, [ok[:10]])
    assert st == "ok" and np.isfinite(B[1])
