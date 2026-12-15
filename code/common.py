"""Common paths and loaders for the TRACE-Flex study.

All raw data stay outside the code folder.  Paths are set here once.
"""
from pathlib import Path
import glob
import json
import os
import numpy as np
import pandas as pd

# Portable paths: the project folder is the parent of this code folder unless TRACE_FLEX_ROOT is set;
# raw inputs live in TRACE_FLEX_WORK (default: <project>/../work); external station, ERA5 and NASA
# POWER folders are set by TRACE_FLEX_STATION, TRACE_FLEX_ERA5 and TRACE_FLEX_POWER (see README).
PROJ = Path(os.getenv("TRACE_FLEX_ROOT", Path(__file__).resolve().parents[1]))
ROOT = PROJ.parent
WORK = Path(os.getenv("TRACE_FLEX_WORK", ROOT / "work"))
DATA = PROJ / "data"          # processed (private) data, not for GitHub
RES = PROJ / "results"
FIG = PROJ / "figures"
for p in (DATA, RES, FIG):
    p.mkdir(parents=True, exist_ok=True)

ADI_RAW = WORK / "adihome_raw" / "adihome"
OPSD_PKL = WORK / "ext" / "opsd_res_1min.pkl"
PECAN_CSV = WORK / "ext" / "PecanStreet_10_Homes_1Min_Data.csv"
AUSGRID_DIR = WORK / "ext" / "ausgrid"

# Site (approximate, from the master plan: CMRU Mae Rim Centre, Chiang Mai, Thailand)
SITE_LAT, SITE_LON, SITE_TZ = 18.92, 98.93, "Asia/Bangkok"

CHANNELS = ["P", "CI", "G", "CG", "CX"]   # net grid power (W, +import), import counter (Wh),
                                          # generator power (W), generator counter (Wh), export counter (Wh)


def save_json(obj, name):
    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (pd.Timestamp,)):
            return str(o)
        raise TypeError(type(o))
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=conv)


def load_json(name):
    with open(RES / name, encoding="utf-8") as f:
        return json.load(f)


def load_adihome_raw(k):
    """Raw adiHOME house k on a full 1-min local-time index (NaN = no record)."""
    f = glob.glob(str(ADI_RAW / f"*house{k}.xlsx"))[0]
    d = pd.read_excel(f)
    d.columns = ["ts", "time", "P", "CI", "G", "CG", "CX"]
    d["t"] = pd.to_datetime(d.ts, unit="s") + pd.Timedelta(hours=7)   # UTC+7, equals Timestamp_time
    d = d.set_index("t")[CHANNELS].astype(float)
    idx = pd.date_range("2026-09-01 00:00", "2026-09-29 23:59", freq="min")
    return d.reindex(idx)


def load_opsd(start="2016-06-01", end="2016-12-31 23:59"):
    """OPSD Konstanz households (1-min cumulative kWh counters) -> per-minute W.

    Returns dict house -> DataFrame(I, X, G) in W, plus a mask of minutes
    flagged as interpolated by OPSD for that house (treated as missing).
    """
    o = pd.read_pickle(OPSD_PKL)
    o = o.loc[start:end]
    houses = {"R2": ("residential2", False, False), "R3": ("residential3", True, True),
              "R4": ("residential4", True, True), "R5": ("residential5", False, False),
              "R6": ("residential6", True, True)}
    interp = o["interpolated"].fillna("").astype(str)
    out = {}
    for h, (name, has_x, has_pv) in houses.items():
        df = pd.DataFrame(index=o.index)
        c_i = o[f"DE_KN_{name}_grid_import"]
        df["CI"] = c_i * 1000.0
        df["I"] = c_i.diff() * 1000.0 * 60.0
        if has_x:
            c_x = o[f"DE_KN_{name}_grid_export"]
            df["CX"] = c_x * 1000.0
            df["X"] = c_x.diff() * 1000.0 * 60.0
        else:
            df["CX"] = 0.0
            df["X"] = 0.0
        if has_pv:
            c_g = o[f"DE_KN_{name}_pv"]
            df["CG"] = c_g * 1000.0
            df["G"] = c_g.diff() * 1000.0 * 60.0
        else:
            df["CG"] = 0.0
            df["G"] = 0.0
        df["interp"] = interp.str.contains(name + "_grid") | (interp.str.contains(name + "_pv") if has_pv else False)
        df["P"] = df["I"] - df["X"]
        out[h] = df
    return out


def load_pecan():
    """Pecan Street 10 homes, 3 days, 1-min.  Main Panel = net grid power (kW)."""
    p = pd.read_csv(PECAN_CSV)
    p = p[p.Measure == "Real Power"]
    p["t"] = pd.to_datetime(p["Datetime (UTC)"]).dt.tz_convert("America/Chicago").dt.tz_localize(None)
    pv = p.pivot_table(index="t", columns=["Home ID", "Circuit"], values="Value", aggfunc="sum")
    out = {}
    for h in range(1, 11):
        df = pd.DataFrame(index=pv.index)
        df["P"] = pv[(h, "Main Panel")] * 1000.0
        df["G"] = pv[(h, "Solar")].clip(lower=0) * 1000.0
        df["I"] = df.P.clip(lower=0)
        df["X"] = (-df.P).clip(lower=0)
        out[f"P{h}"] = df
    return out


def load_ausgrid(year="2012-2013"):
    """Ausgrid 300 solar homes, 30-min, gross-metered GC, CL, GG (kWh per half hour).

    Returns (load kWh array [T, N], generation kWh array [T, N], time index, capacities)."""
    f = AUSGRID_DIR / f"Solar home {year}.csv"
    a = pd.read_csv(f, skiprows=1)
    tcols = [c for c in a.columns if ":" in c]
    a["date"] = pd.to_datetime(a["date"], dayfirst=True)
    piv = {}
    for cat in ("GC", "CL", "GG"):
        s = a[a["Consumption Category"] == cat].set_index(["Customer", "date"])[tcols]
        piv[cat] = s
    cust = sorted(set(piv["GC"].index.get_level_values(0)) & set(piv["GG"].index.get_level_values(0)))
    dates = sorted(set(piv["GC"].index.get_level_values(1)))
    T = len(dates) * 48
    L = np.zeros((T, len(cust)))
    G = np.zeros((T, len(cust)))
    for j, c in enumerate(cust):
        gc = piv["GC"].loc[c].reindex(dates).fillna(0).values.ravel()
        cl = piv["CL"].loc[c].reindex(dates).fillna(0).values.ravel() if c in piv["CL"].index.get_level_values(0) else 0
        gg = piv["GG"].loc[c].reindex(dates).fillna(0).values.ravel()
        L[:, j] = gc + cl
        G[:, j] = gg
    idx = pd.date_range(dates[0], periods=T, freq="30min")
    cap = a.drop_duplicates("Customer").set_index("Customer")["Generator Capacity"].reindex(cust).values
    return L, G, idx, np.array(cust), cap
