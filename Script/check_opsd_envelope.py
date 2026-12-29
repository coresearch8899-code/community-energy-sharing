"""Diagnose certified-interval misses in OPSD: share of observed minutes outside the feasible set per house."""
import numpy as np
from s04_fault_injection import ds_opsd
from pipeline import Community, clear_sky_shape, solar_elevation

ds = ds_opsd()
idx = next(iter(ds["frames"].values())).index
shape = clear_sky_shape(idx, ds["lat"], ds["lon"], ds["tz"])
elev = solar_elevation(idx, ds["lat"], ds["lon"], ds["tz"])
com = Community(ds["frames"], ds["unk"], shape, quantum=ds["q"], elev=elev)
for tier in ("phys", "data"):
    com.set_tier(tier)
    for j, h in enumerate(com.h):
        G = com.G[:, j]; ok = np.isfinite(G)
        if np.nanmax(G) <= 0:
            continue
        over = ok & (G > com.Gmax[:, j] + 1e-6)
        under = ok & (G < com.Gmin[:, j] - 1e-6)
        dark = ok & (elev < -1) & (G > 1)
        L = com.L[:, j]; okl = np.isfinite(L)
        lo = okl & (L < com.Lmin[:, j] - 1e-6); hi = okl & (L > com.Lmax[:, j] + 1e-6)
        print(tier, h, "G>env %.4f%%" % (100 * over.sum() / ok.sum()), "G<min %.4f%%" % (100 * under.sum() / ok.sum()),
              "G>1W in dark %.4f%%" % (100 * dark.sum() / ok.sum()),
              "L out %.4f%%" % (100 * (lo | hi).sum() / okl.sum()))
