"""Step 04 - computational experiments E2-E4 and E10 (fault injection on trusted data).

For each dataset (adiHOME, OPSD Konstanz, Pecan Street) gaps are injected into a target house
where the truth is known; P and G are reconstructed with five methods, and the certified
interval of community sharing is computed for the gap window (two trust tiers).
Outputs results/fault_injection.csv, results/fault_detection.json
"""
import sys
import time
import warnings
import numpy as np
import pandas as pd
import xgboost as xgb
from statsmodels.tsa.statespace.structural import UnobservedComponents
from common import DATA, RES, save_json, load_opsd, load_pecan, SITE_LAT, SITE_LON, SITE_TZ
from pipeline import Community, clear_sky_shape, solar_elevation
import trace_flex as tf

warnings.filterwarnings("ignore")
rng = np.random.default_rng(42)
LENGTHS = [5, 15, 30, 60, 120, 240, 480]
REPS = 20


# ----------------------------------------------------------------------------- datasets
def ds_adihome():
    """adiHOME 1-17 Sep (before both logging-regime changes); targets H1, H3 (near-complete).
    Counter anchors are quantised to 100 Wh to emulate an independent register."""
    c = pd.read_pickle(DATA / "adihome_clean.pkl")
    frames, unk = {}, {}
    for h, d in c.items():
        d = d.loc[:"2026-09-17 23:59"].copy()
        frames[h] = d[["P", "G", "CI", "CX", "CG"]]
        unk[h] = (d["missing"] | d.P.isna() | d.G.isna()).values
    for h in ("H1", "H3"):
        for ch in ("CI", "CX", "CG"):
            frames[h][ch] = np.floor(frames[h][ch] / 100.0) * 100.0
    return dict(name="adiHOME", frames=frames, unk=unk, targets=["H1", "H3"], lat=SITE_LAT, lon=SITE_LON,
                tz=SITE_TZ, q=[100, 10, 100, 10])


def ds_opsd():
    h = load_opsd("2016-06-01", "2016-07-31 23:59")
    frames, unk = {}, {}
    for k, d in h.items():
        d = d.copy()
        d.index = d.index.tz_convert("Europe/Berlin").tz_localize(None)
        d = d[~d.index.duplicated()]
        d = d.reindex(pd.date_range(d.index[0].ceil("D"), "2016-07-31 23:59", freq="min"))
        frames[k] = d[["P", "G", "CI", "CX", "CG"]]
        unk[k] = (d["interp"].fillna(True).astype(bool) | d.P.isna() | d.G.isna()).values
    return dict(name="OPSD", frames=frames, unk=unk, targets=["R3", "R4", "R6"], lat=47.66, lon=9.18,
                tz="Europe/Berlin", q=[5, 5, 5, 5, 5])


def ds_pecan():
    h = load_pecan()
    frames, unk = {}, {}
    for k, d in h.items():
        d = d.copy()
        d = d.reindex(pd.date_range(d.index[0].ceil("D"), periods=3 * 1440, freq="min"))
        d["CI"] = np.floor(np.nancumsum(d.I.fillna(0)) / 60 / 10) * 10
        d["CX"] = np.floor(np.nancumsum(d.X.fillna(0)) / 60 / 10) * 10
        d["CG"] = np.floor(np.nancumsum(d.G.fillna(0)) / 60 / 10) * 10
        frames[k] = d[["P", "G", "CI", "CX", "CG"]]
        unk[k] = (d.P.isna() | d.G.isna()).values
    return dict(name="Pecan", frames=frames, unk=unk, targets=list(frames), lat=30.27, lon=-97.74,
                tz="America/Chicago", q=[10] * 10)


# ----------------------------------------------------------------------------- baselines
def li(y):
    return pd.Series(y).interpolate(limit_direction="both").values


def kalman(y):
    s = pd.Series(y).astype(float)
    if s.notna().sum() < 50:
        return li(y)
    try:
        mod = UnobservedComponents(s.values, level="llevel")
        r = mod.fit(disp=False, maxiter=30)
        return r.smoother_results.smoothed_state[0]
    except Exception:
        return li(y)


def xgb_fill(target, feats, train_mask, pred_mask):
    m = xgb.XGBRegressor(n_estimators=250, max_depth=6, learning_rate=0.06, subsample=0.8,
                         colsample_bytree=0.9, n_jobs=8, verbosity=0)
    ok = train_mask & np.isfinite(target)
    m.fit(feats[ok], target[ok])
    return m.predict(feats[pred_mask])


# ----------------------------------------------------------------------------- one replicate
def window_frames(ds, d0, d1):
    fr = {k: v.iloc[d0:d1].copy() for k, v in ds["frames"].items()}
    un = {k: v[d0:d1].copy() for k, v in ds["unk"].items()}
    return fr, un


def run_rep(ds, target, s_abs, length, tag, rate=None, gaps=None):
    T = len(next(iter(ds["frames"].values())))
    day = 1440
    d_s = max(0, (s_abs // day - 3) * day)
    d_e = min(T, (s_abs // day + 4) * day) if gaps is None else T
    if gaps is not None:
        d_s = 0
    fr, un = window_frames(ds, d_s, d_e)
    idx = fr[target].index
    Tw = len(idx)
    inj = np.zeros(Tw, bool)
    if gaps is None:
        inj[s_abs - d_s: s_abs - d_s + length] = True
    else:
        for a, b in gaps:
            inj[a:b + 1] = True
    inj &= ~un[target]
    truthP = fr[target]["P"].values.copy(); truthG = fr[target]["G"].values.copy()
    un2 = dict(un); un2[target] = un[target] | inj
    shape = clear_sky_shape(idx, ds["lat"], ds["lon"], ds["tz"])
    elev = solar_elevation(idx, ds["lat"], ds["lon"], ds["tz"])
    com = Community(fr, un2, shape, quantum=ds["q"], elev=elev)
    j = com.h.index(target)
    com.set_tier("data")
    Pt, Gt, _ = com.reconstruct("trace")
    Pe, Ge, _ = com.reconstruct("eb")
    # baselines on the target channels
    Pobs = np.where(un2[target], np.nan, truthP); Gobs = np.where(un2[target], np.nan, truthG)
    Pli, Gli = li(Pobs), li(Gobs)
    Pks, Gks = kalman(Pobs), kalman(Gobs)
    # XGBoost: time-of-day, solar elevation, neighbours' observed P and G; block-exclusion of gap days
    mod = idx.hour.values * 60 + idx.minute.values
    nb = [k for k in com.h if k != target]
    F = [np.sin(2 * np.pi * mod / 1440), np.cos(2 * np.pi * mod / 1440), elev]
    for k in nb:
        F += [np.nan_to_num(com.P[:, com.h.index(k)]), np.nan_to_num(com.G[:, com.h.index(k)])]
    F = np.column_stack(F)
    dayid = (idx.normalize() - idx[0].normalize()).days.values
    gapdays = np.unique(dayid[inj])
    train = ~un2[target] & ~np.isin(dayid, gapdays)
    if train.sum() < 500:
        train = ~un2[target]
    Px, Gx = Pli.copy(), Gli.copy()
    Px[inj] = xgb_fill(truthP, F, train, inj)
    Gx[inj] = np.clip(xgb_fill(truthG, F, train, inj), 0, None)
    # metrics on injected minutes
    rows = []
    Iall = np.clip(np.nan_to_num(com.P), 0, None); Xall = np.clip(-np.nan_to_num(com.P), 0, None)
    win = np.where(inj)[0]
    w0, w1 = win.min(), win.max()
    others_I = np.delete(Iall, j, axis=1)[w0:w1 + 1].sum(1)
    others_X = np.delete(Xall, j, axis=1)[w0:w1 + 1].sum(1)
    def Qwin(P):
        I = np.clip(P[w0:w1 + 1], 0, None); X = np.clip(-P[w0:w1 + 1], 0, None)
        return float(np.minimum(others_X + X, others_I + I).sum() / 60e3)
    def SC(P, G):
        g = np.clip(G[w0:w1 + 1], 0, None); L = np.clip(g + P[w0:w1 + 1], 0, None)
        return float(np.minimum(g, L).sum() / 60e3)
    # truth: other houses' unknown minutes inside the window are not truth -> skip if present
    clean_window = not np.delete(com.unk, j, axis=1)[w0:w1 + 1].any()
    Qtrue = Qwin(truthP); SCtrue = SC(truthP, truthG)
    Etrue = (np.clip(truthP[inj], 0, None).sum() + np.clip(-truthP[inj], 0, None).sum()) / 60
    for name, P, G in (("LI", Pli, Gli), ("KS", Pks, Gks), ("XGB", Px, Gx), ("EB", Pe[:, j], Ge[:, j]),
                       ("TRACE", Pt[:, j], Gt[:, j])):
        e = P[inj] - truthP[inj]; eg = G[inj] - truthG[inj]
        Ehat = (np.clip(P[inj], 0, None).sum() + np.clip(-P[inj], 0, None).sum()) / 60
        rows.append(dict(dataset=ds["name"], tag=tag, target=target, length=int(inj.sum()), rate=rate, method=name,
                         mae_P=float(np.mean(np.abs(e))), rmse_P=float(np.sqrt(np.mean(e ** 2))),
                         mae_G=float(np.mean(np.abs(eg))), energy_err_Wh=float(abs(Ehat - Etrue)),
                         Q_true=Qtrue, Q_err=float(Qwin(P) - Qtrue), SC_true=SCtrue, SC_err=float(SC(P, G) - SCtrue),
                         clean_window=clean_window))
    # certified intervals (both tiers) for the window of the injected gap(s)
    if clean_window:
        for tier in ("phys", "data"):
            com.set_tier(tier)
            iv = com.interval(time_limit=60, window=(int(w0), int(w1)))
            rows.append(dict(dataset=ds["name"], tag=tag, target=target, length=int(inj.sum()), rate=rate,
                             method="interval_" + tier, Q_true=Qtrue, Q_lo=iv["Q_minus"], Q_hi=iv["Q_plus"],
                             covered=bool(iv["Q_minus"] - 1e-6 <= Qtrue <= iv["Q_plus"] + 1e-6),
                             relax=int(max([c[7] for c in iv["components"]] + [0])), clean_window=True))
    return rows


def sample_start(ds, target, length, daytime_frac=0.7):
    T = len(ds["frames"][target])
    allun = np.column_stack([v for v in ds["unk"].values()]).any(1)
    idx = ds["frames"][target].index
    for _ in range(2000):
        if rng.random() < daytime_frac:
            hour = rng.uniform(7, 17)
            day = rng.integers(0, T // 1440)
            s = int(day * 1440 + hour * 60 - length / 2)
        else:
            s = int(rng.integers(0, T - length))
        s = max(0, min(s, T - length - 1))
        if not allun[max(0, s - 1): s + length + 1].any():
            return s
    return None


def random_gaps(ds, target, rate, mean_len=10, days=(5, 9)):
    """Gaps with geometric lengths until `rate` of a 4-day window is missing (E2)."""
    T0, T1 = days[0] * 1440, days[1] * 1440
    n_target = rate * (T1 - T0)
    gaps, tot = [], 0
    while tot < n_target:
        L = int(rng.geometric(1 / mean_len))
        s = int(rng.integers(T0, T1 - L))
        gaps.append((s, s + L - 1)); tot += L
    return gaps


def main(which=("adiHOME", "OPSD", "Pecan")):
    rows = []
    t0 = time.time()
    for ds in (ds_adihome(), ds_opsd(), ds_pecan()):
        if ds["name"] not in which:
            continue
        print("dataset", ds["name"], flush=True)
        for L in LENGTHS:
            if ds["name"] == "Pecan" and L > 240:
                continue
            for r in range(REPS):
                tg = ds["targets"][r % len(ds["targets"])]
                s = sample_start(ds, tg, L)
                if s is None:
                    continue
                try:
                    rows += run_rep(ds, tg, s, L, "block")
                except Exception as ex:
                    print("   rep failed", L, r, repr(ex)[:120], flush=True)
            print("  length", L, "done", round(time.time() - t0), "s", flush=True)
            pd.DataFrame(rows).to_csv(RES / "fault_injection.csv", index=False)
        # E2: random missing rate over a 4-day window
        if ds["name"] != "Pecan":
            for rate in (0.01, 0.05, 0.10, 0.20, 0.30):
                for r in range(5):
                    tg = ds["targets"][r % len(ds["targets"])]
                    g = random_gaps(ds, tg, rate)
                    try:
                        rows += run_rep(ds, tg, g[0][0], 0, "random", rate=rate, gaps=g)
                    except Exception as ex:
                        print("   random rep failed", rate, r, repr(ex)[:120], flush=True)
                print("  rate", rate, "done", round(time.time() - t0), "s", flush=True)
        pd.DataFrame(rows).to_csv(RES / "fault_injection.csv", index=False)


if __name__ == "__main__":
    main(tuple(sys.argv[1:]) if len(sys.argv) > 1 else ("adiHOME", "OPSD", "Pecan"))
