"""Step 06 - meter-fault detection benchmark (E4).

Faults are injected into trusted segments (adiHOME H3, 1-20 Sep; OPSD R3, R4, R6, Jun-Jul 2016):
  alias    a power sample replaced by 10^-1 or 10^-2 x a concurrent counter value, or a counter
           sample replaced by 10 x another counter (register misread, as observed in H2/H4)
  sentinel counter sample set to 4,294,967,295 x 10 (2^32-scale register value)
  reset    counter drops to zero and continues (persistent)
  offset   counter jumps by +50 kWh and continues (persistent re-synchronisation)
  spike    power sample x 8 (implausible but within 10^k of nothing)
Detectors: TRACE-Flex physics rules, IQR (1.5 x IQR) and z-score (|z| > 3) on power values and
counter increments.  Outputs results/fault_detection.json
"""
import numpy as np
import pandas as pd
from common import DATA, save_json, load_opsd

rng = np.random.default_rng(11)
PCAP = 15000.0


def detect_trace(df, pcap=PCAP, cross=True):
    """Physics rules.  Returns boolean flags per sample for P, G and per counter increment."""
    f = {}
    f["P"] = (df.P.abs() > pcap).values
    f["G"] = ((df.G > pcap) | (df.G < -1000)).values
    for c in ("CI", "CX", "CG"):
        x = df[c]
        med = x.rolling(31, center=True, min_periods=5).median()
        spike = ((x - med).abs() > 5000) | (x.abs() > 1e9)
        inc = x.diff()
        # increment outside the physically possible range of one minute at <= pcap
        bad_inc = (inc < -5) | (inc > pcap / 60 + 20)
        # a step is a persistent break if the counter does not return to the pre-step trend
        f[c] = (spike | (bad_inc & ~spike.shift(1, fill_value=False) & ~spike)).values
    # cross-channel power-energy consistency (applies where the counters refresh every minute)
    if cross:
        e = {"CI": df.P.clip(lower=0) / 60, "CX": (-df.P).clip(lower=0) / 60, "CG": df.G.clip(lower=0) / 60}
        for c, pw in (("CI", "P"), ("CX", "P"), ("CG", "G")):
            inc = df[c].diff()
            mis = (e[c] - inc).abs()
            ok_inc = ~pd.Series(f[c], index=df.index) & ~pd.Series(f[c], index=df.index).shift(-1, fill_value=False)
            thr = max(50.0, 5 * float(mis[ok_inc].median()))
            f[pw] = f[pw] | ((mis > thr) & ok_inc & (inc.abs() < pcap / 60 + 20)).values
    return f


def detect_iqr(df, k=1.5):
    f = {}
    for c in ("P", "G"):
        x = df[c]; q1, q3 = x.quantile([.25, .75]); iqr = q3 - q1
        f[c] = ((x < q1 - k * iqr) | (x > q3 + k * iqr)).values
    for c in ("CI", "CX", "CG"):
        x = df[c].diff(); q1, q3 = x.quantile([.25, .75]); iqr = q3 - q1
        f[c] = ((x < q1 - k * iqr) | (x > q3 + k * iqr)).fillna(False).values
    return f


def detect_z(df, z=3.0):
    f = {}
    for c in ("P", "G"):
        x = df[c]; f[c] = ((x - x.mean()).abs() > z * x.std()).values
    for c in ("CI", "CX", "CG"):
        x = df[c].diff(); f[c] = ((x - x.mean()).abs() > z * x.std()).fillna(False).values
    return f


def inject(df, n_each=40):
    d = df.copy()
    T = len(d)
    lab = {c: np.zeros(T, bool) for c in ("P", "G", "CI", "CX", "CG")}
    kinds = {}
    used = set()
    def pick():
        while True:
            t = int(rng.integers(60, T - 60))
            if all(abs(t - u) > 40 for u in used):
                used.add(t); return t
    for kind in ("alias", "sentinel", "reset", "offset", "spike"):
        for _ in range(n_each):
            t = pick()
            if kind == "alias":
                if rng.random() < 0.5:
                    ch = str(rng.choice(["P", "G"]))
                    src = str(rng.choice(["CI", "CX", "CG"]))
                    d.iloc[t, d.columns.get_loc(ch)] = -d[src].iloc[t] / 10 ** int(rng.integers(1, 3)) * (1 if ch == "G" else rng.choice([-1, 1]))
                else:
                    ch = str(rng.choice(["CI", "CX", "CG"]))
                    src = str(rng.choice([c for c in ("CI", "CX", "CG") if c != ch]))
                    d.iloc[t, d.columns.get_loc(ch)] = d[src].iloc[t] * 10
            elif kind == "sentinel":
                ch = str(rng.choice(["CI", "CX", "CG"]))
                d.iloc[t, d.columns.get_loc(ch)] = 4294967295.0 * 10
            elif kind == "reset":
                ch = str(rng.choice(["CI", "CX", "CG"]))
                base = d[ch].iloc[t]
                d.iloc[t:, d.columns.get_loc(ch)] = d[ch].iloc[t:] - base
            elif kind == "offset":
                ch = str(rng.choice(["CI", "CX", "CG"]))
                d.iloc[t:, d.columns.get_loc(ch)] = d[ch].iloc[t:] + 50000.0
            elif kind == "spike":
                ch = str(rng.choice(["P", "G"]))
                v = d[ch].iloc[t]
                d.iloc[t, d.columns.get_loc(ch)] = (v if abs(v) > 300 else 1000.0) * 8
            lab[ch][t] = True
            kinds.setdefault(kind, []).append((ch, t))
    return d, lab, kinds


def score(flags, lab, kinds, peaks):
    """Precision/recall over labelled samples (a detection within +-1 minute counts)."""
    out = {}
    tp = fp = fn = 0
    for c in lab:
        fl = flags[c]
        near = fl | np.roll(fl, 1) | np.roll(fl, -1)
        tp += int((lab[c] & near).sum()); fn += int((lab[c] & ~near).sum())
        lab_near = lab[c] | np.roll(lab[c], 1) | np.roll(lab[c], -1)
        fp += int((fl & ~lab_near).sum())
    out["precision"] = tp / max(tp + fp, 1); out["recall"] = tp / max(tp + fn, 1)
    out["F1"] = 2 * out["precision"] * out["recall"] / max(out["precision"] + out["recall"], 1e-9)
    out["false_flags"] = fp
    per = {}
    for kind, lst in kinds.items():
        hit = 0
        for ch, t in lst:
            fl = flags[ch]
            hit += bool(fl[max(t - 1, 0): t + 2].any())
        per[kind] = hit / len(lst)
    out["recall_by_kind"] = per
    # genuine peaks (top 0.5 % of |P| in the clean data) wrongly flagged
    out["genuine_peaks_flagged"] = float(np.mean(flags["P"][peaks])) if peaks.any() else None
    return out


def segments():
    c = pd.read_pickle(DATA / "adihome_clean.pkl")
    d = c["H3"].loc[:"2026-09-20 23:59", ["P", "G", "CI", "CX", "CG"]].interpolate(limit_direction="both")
    yield "adiHOME-H3", d
    h = load_opsd("2016-06-01", "2016-07-31 23:59")
    for k in ("R3", "R4", "R6"):
        d = h[k][["P", "G", "CI", "CX", "CG"]].interpolate(limit_direction="both").dropna()
        yield f"OPSD-{k}", d


def main():
    res = {}
    agg = {m: {"tp": 0} for m in ("TRACE", "IQR", "Z")}
    for name, d in segments():
        clean_flags = {m: f(d) for m, f in (("TRACE", detect_trace), ("IQR", detect_iqr), ("Z", detect_z))}
        P = d.P.values
        peaks = np.abs(P) >= np.quantile(np.abs(P), 0.995)
        res[name] = {"clean_false_flag_rate": {m: float(np.mean(np.concatenate([v for v in fl.values()])))
                                               for m, fl in clean_flags.items()},
                     "clean_genuine_peaks_flagged": {m: float(np.mean(fl["P"][peaks])) for m, fl in clean_flags.items()}}
        reps = []
        for r in range(5):
            di, lab, kinds = inject(d)
            row = {}
            for m, f in (("TRACE", detect_trace), ("IQR", detect_iqr), ("Z", detect_z)):
                row[m] = score(f(di), lab, kinds, peaks)
            reps.append(row)
        summ = {}
        for m in ("TRACE", "IQR", "Z"):
            summ[m] = {k: float(np.mean([rp[m][k] for rp in reps])) for k in ("precision", "recall", "F1", "false_flags")}
            summ[m]["recall_by_kind"] = {k: float(np.mean([rp[m]["recall_by_kind"][k] for rp in reps]))
                                         for k in reps[0][m]["recall_by_kind"]}
        res[name]["injected"] = summ
        print(name, {m: (round(v["precision"], 3), round(v["recall"], 3), round(v["F1"], 3)) for m, v in summ.items()},
              "clean FFR", {m: round(v, 4) for m, v in res[name]["clean_false_flag_rate"].items()},
              "peaks", res[name]["clean_genuine_peaks_flagged"])
        print("    by kind", {m: {k: round(x, 2) for k, x in v["recall_by_kind"].items()} for m, v in summ.items()})
    save_json(res, "fault_detection.json")


if __name__ == "__main__":
    main()
