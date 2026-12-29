"""Step 09a - load the 1-min Chiang Mai weather/PV station (Aug 2024 - Aug 2025) into one frame.

Two daily-file layouts exist: (1) sheet 'Data' with Time, Irradiance (W/m2), ..., Output Power (kW);
(2) sheet 'Data' with Time, Time 1h, Time 5mn, Irradiance (W/m2), Irradiance (kW/m2), Output Power, PV Power, ...
Columns are found by header name and unit row.  Output: data/station_1min.pkl (private).
"""
import re
from pathlib import Path
import numpy as np
import pandas as pd
import os
from common import DATA, WORK

SRC = Path(os.getenv("TRACE_FLEX_STATION", WORK / "station_1min"))   # daily station workbooks (private, on request)


def parse_day(f):
    day = pd.to_datetime(re.sub(r"\.xlsx$", "", f.name).replace(",", ""), dayfirst=True)
    x = pd.read_excel(f, sheet_name="Data", header=None)
    h, u = x.iloc[0].astype(str).str.strip(), x.iloc[1].astype(str).str.strip()
    col = {}
    for j in range(x.shape[1]):
        name, unit = h[j], u[j]
        if name == "Time" and "Time" not in col:
            col["Time"] = j
        elif name == "Irradiance" and unit == "(W/m2)":
            col["GI"] = j
        elif name == "Air Temperature":
            col["Ta"] = j
        elif name == "Wind Speed":
            col["WS"] = j
        elif name == "Air Humidity":
            col["RH"] = j
        elif name == "Rainfall":
            col["Rain"] = j
        elif name == "Output Power" and unit.startswith("(kW)"):
            col.setdefault("Pac", j)
    d = x.iloc[2:, list(col.values())].copy()
    d.columns = list(col.keys())
    t = pd.to_timedelta(d["Time"].astype(str), errors="coerce")
    d.index = day + t
    d = d.drop(columns="Time").apply(pd.to_numeric, errors="coerce")
    d = d[d.index.notna()]
    return d[~d.index.duplicated()]


def main():
    files = sorted(SRC.rglob("*.xlsx"))
    out, bad = [], []
    for f in files:
        try:
            out.append(parse_day(f))
        except Exception as e:
            bad.append((f.name, repr(e)[:80]))
    st = pd.concat(out).sort_index()
    st = st[~st.index.duplicated()]
    full = pd.date_range(st.index[0].normalize(), st.index[-1].normalize() + pd.Timedelta("1439min"), freq="min")
    st = st.reindex(full)
    st.to_pickle(DATA / "station_1min.pkl")
    print("files", len(files), "failed", len(bad), bad[:5])
    print(st.describe().T.round(2))
    print("days with >=95% irradiance:", int((st.GI.notna().groupby(st.index.date).mean() >= 0.95).sum()))
    g = st.GI.groupby(st.index.to_period("M"))
    print(pd.DataFrame({"max": g.max(), "cover": g.apply(lambda s: s.notna().mean()).round(3),
                        "kWh_m2_day": g.mean() * 24 / 1000, "Pac_cover": st.Pac.groupby(st.index.to_period("M")).apply(
                            lambda s: s.notna().mean()).round(3)}).round(2).to_string())


if __name__ == "__main__":
    main()
