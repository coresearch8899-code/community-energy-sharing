"""Step 01 - forensic audit of the adiHOME meter channels (Phase 1-2 of TRACE-Flex).

Outputs
  results/audit_adihome.json   fault statistics per house and channel
  data/adihome_clean.pkl       dict house -> cleaned 1-min frame (faulty samples set to NaN,
                               counters rescaled), plus per-minute flags
"""
import numpy as np
import pandas as pd
import pvlib
from common import load_adihome_raw, save_json, DATA, SITE_LAT, SITE_LON

P_PHYS = 15000.0        # W, >3x the largest inverter: a physical plausibility cap
CNT_TOL = 5000.0        # Wh, deviation of a counter sample from its local median
SENTINEL = 1.0e9        # Wh, register sentinel / overflow level (2^32-scale values)
POW_CH, CNT_CH = ["P", "G"], ["CI", "CG", "CX"]


def solar_elevation(index):
    loc = pvlib.location.Location(SITE_LAT, SITE_LON, tz="Asia/Bangkok")
    sp = loc.get_solarposition(index.tz_localize("Asia/Bangkok"))
    return sp["apparent_elevation"].values


def explain_alias(value, others):
    """Does `value` equal 10^k times another concurrent channel value (|k|<=1, sign free)?"""
    for name, ref in others.items():
        if not np.isfinite(ref) or abs(ref) < 1:
            continue
        for k in (-2, -1, 0, 1, 2):
            if abs(abs(value) - abs(ref) * 10.0 ** k) <= max(0.01 * abs(ref) * 10.0 ** k, 20):
                return f"{name}x10^{k}"
    return None


def audit_house(k):
    raw = load_adihome_raw(k)
    present = raw["P"].notna()
    d = raw.copy()
    flags = pd.DataFrame(False, index=d.index, columns=["P", "G", "CI", "CG", "CX"])
    # --- 1. implausible power samples
    flags["P"] = d.P.abs() > P_PHYS
    flags["G"] = (d.G > P_PHYS) | (d.G < -1000)
    # --- 2. counter spikes / sentinels (local robust median)
    for c in CNT_CH:
        med = d[c].rolling(31, center=True, min_periods=5).median()
        flags[c] = ((d[c] - med).abs() > CNT_TOL) | (d[c].abs() > SENTINEL)
    # --- 3. classify flagged samples
    cls = {"cross_register_alias": 0, "sentinel_overflow": 0, "unexplained": 0}
    examples = []
    medians = {c: d[c].where(~flags[c]).rolling(31, center=True, min_periods=3).median() for c in flags.columns}
    for c in flags.columns:
        for t in d.index[flags[c].values]:
            v = d.at[t, c]
            if abs(v) > SENTINEL:
                cls["sentinel_overflow"] += 1
                continue
            others = {o: medians[o].at[t] for o in flags.columns if o != c}
            m = explain_alias(v, others)
            if m:
                cls["cross_register_alias"] += 1
                if len(examples) < 6:
                    examples.append([str(t), c, float(v), m])
            else:
                cls["unexplained"] += 1
    clean = d.mask(flags)
    # --- 4. counter gain: daily ratio counter-increment / integrated power, clean full days
    I = clean.P.clip(lower=0); X = (-clean.P).clip(lower=0)
    daily = pd.DataFrame({
        "n": clean.P.notna().groupby(clean.index.date).sum(),
        "Gi": clean.G.clip(lower=0).groupby(clean.index.date).sum() / 60,
        "Ii": I.groupby(clean.index.date).sum() / 60,
        "Xi": X.groupby(clean.index.date).sum() / 60})
    for c in CNT_CH:
        s = clean[c].interpolate(limit_area="inside")
        daily["d" + c] = s.groupby(s.index.date).last() - s.groupby(s.index.date).first()
    full = daily[daily.n >= 1430]
    gains = {}
    for c, pw in (("CI", "Ii"), ("CG", "Gi"), ("CX", "Xi")):
        r = (full["d" + c] / full[pw]).replace([np.inf, -np.inf], np.nan)
        r = r[(full[pw] > 500)]
        gains[c] = {"median": float(r.median()) if len(r) else None, "min": float(r.min()) if len(r) else None,
                    "max": float(r.max()) if len(r) else None, "days": int(len(r))}
    # decimal scale errors (x10^k) are corrected; residual gain spread is kept as uncertainty
    scale = {}
    for c in CNT_CH:
        g = gains[c]["median"]
        kpow = int(np.round(np.log10(g))) if g and g > 0 else 0
        scale[c] = 10.0 ** (-kpow)
        clean[c] = clean[c] * scale[c]
    # --- 5. counter provenance and regime: derived (= integral of power) or independent register
    prov = {}
    regime_start = None
    for c, pw in (("CI", I), ("CG", clean.G), ("CX", X)):
        dc = clean[c].diff()
        e = pw.clip(lower=0) / 60 if c != "CG" else pw / 60
        act = (e > 5 / 60) & dc.notna()                     # minutes with >5 W on that channel
        exact = ((dc - e).abs() < 0.05) & act
        by_day = exact.groupby(clean.index.date).sum() / act.groupby(clean.index.date).sum().clip(lower=1)
        unchanged = (dc == 0) & act
        ref = unchanged.groupby(clean.index.date).sum() / act.groupby(clean.index.date).sum().clip(lower=1)
        prov[c] = {"share_exact_match_active": float(exact.sum() / max(act.sum(), 1)),
                   "days_derived": int((by_day > 0.5).sum()),
                   "days_10min_refresh": int((ref > 0.5).sum()),
                   "share_unchanged_while_power": float(unchanged.sum() / max(act.sum(), 1))}
        late = ref[ref > 0.5]
        if len(late) and c == "CG":
            regime_start = str(late.index[0])
    # alignment test (lag 0 vs lag 1) on derived days
    G = clean.G
    dcg = clean.CG.diff()
    lag0 = float(((dcg - G / 60).abs() < 0.05).mean())
    lag1 = float(((dcg - G.shift(1) / 60).abs() < 0.05).mean())
    # --- 6. physical consistency
    L = clean.G + clean.P
    elev = solar_elevation(clean.index)
    night = elev < -2
    phys = {"negative_load_minutes": int((L < -50).sum()),
            "negative_load_share": float((L < -50).sum() / L.notna().sum()),
            "night_generation_minutes_gt50W": int(((clean.G > 50) & night).sum()),
            "night_generation_first": str(clean.index[((clean.G > 50) & night).values][0]) if ((clean.G > 50) & night).any() else None,
            "night_generation_mean_W": float(clean.G[(clean.G > 50) & night].mean()) if ((clean.G > 50) & night).any() else 0.0,
            "max_G_W": float(clean.G.max()),
            "p995_G_W": float(clean.G.quantile(0.995)),
            "min_load_W": float(L.quantile(0.001)), "p999_load_W": float(L.quantile(0.999))}
    # counter offset (negative counters)
    neg_counter = {c: int((raw[c] < 0).sum()) for c in CNT_CH}
    # gaps
    miss = ~present
    runs = (miss != miss.shift()).cumsum()
    glen = miss.groupby(runs).sum()
    glen = glen[glen > 0]
    gaps = {"records": int(present.sum()), "missing_minutes": int(miss.sum()),
            "completeness": float(present.mean()), "n_gaps": int(len(glen)),
            "longest_gap_min": int(glen.max()) if len(glen) else 0,
            "gaps_le_5min": int((glen <= 5).sum()), "gaps_gt_60min": int((glen > 60).sum())}
    flagged = {c: int(flags[c].sum()) for c in flags.columns}
    res = {"gaps": gaps, "flagged_samples": flagged, "fault_classes": cls, "alias_examples": examples,
           "counter_gain_raw": gains, "counter_scale_applied": scale, "provenance": prov,
           "regime_start_10min_refresh": regime_start, "alignment_share_lag0": lag0,
           "alignment_share_lag1": lag1, "physical": phys, "negative_counter_samples": neg_counter}
    # per-day post-correction gain of the generation counter (needed for the G-channel ambiguity)
    s = clean.CG.interpolate(limit_area="inside")
    dd = s.groupby(s.index.date).last() - s.groupby(s.index.date).first()
    gi = clean.G.clip(lower=0).groupby(clean.index.date).sum() / 60
    n = clean.G.notna().groupby(clean.index.date).sum()
    res["daily_G_gain"] = {str(i): (float(dd[i] / gi[i]) if gi[i] > 500 and n[i] >= 1430 else None) for i in dd.index}
    clean["missing"] = miss
    clean["flag_any"] = flags.any(axis=1)
    clean["L"] = L
    clean["elev"] = elev
    return clean, res


def main():
    out, audit = {}, {}
    for k in range(1, 5):
        clean, res = audit_house(k)
        out[f"H{k}"] = clean
        audit[f"H{k}"] = res
        print(f"H{k}", res["gaps"], res["flagged_samples"], res["fault_classes"])
        print("   gains", {c: round(v["median"], 3) if v["median"] else None for c, v in res["counter_gain_raw"].items()},
              "regime", res["regime_start_10min_refresh"], "lag0/lag1", round(res["alignment_share_lag0"], 3),
              round(res["alignment_share_lag1"], 3))
        print("   prov", res["provenance"])
        print("   phys", res["physical"], "negC", res["negative_counter_samples"])
    tot_rec = sum(a["gaps"]["records"] for a in audit.values())
    tot_miss = sum(a["gaps"]["missing_minutes"] for a in audit.values())
    audit["total"] = {"records": tot_rec, "missing": tot_miss, "completeness": tot_rec / (tot_rec + tot_miss)}
    print(audit["total"])
    pd.to_pickle(out, DATA / "adihome_clean.pkl")
    save_json(audit, "audit_adihome.json")


if __name__ == "__main__":
    main()
