"""Step 07 - economic and carbon value of shared energy, and of 'phantom' sharing created by
coarse settlement (E9).  Thai parameters: import price c_I (base 3.88 THB/kWh, IEEFA 2026
average retail tariff; range 3.5-4.9), net-billing buy-back c_X = 2.20 THB/kWh (ERC residential
programme), grid factor EF (base 0.4750 kgCO2e/kWh, TGO Scope-2 factor; range 0.4371-0.4999).
Outputs results/econ_carbon.json
"""
import numpy as np
from common import save_json, load_json

CI_BASE, CI_RANGE = 3.88, (3.5, 4.9)
CX = 2.20
EF_BASE, EF_RANGE = 0.4750, (0.4371, 0.4999)
DAYS = 29


def main():
    agg = load_json("aggregation.json")["adihome"]
    rec = load_json("recon_adihome.json")
    Q1 = agg["1"]["Q_kWh"]
    out = {"params": {"c_I": CI_BASE, "c_I_range": CI_RANGE, "c_X": CX, "EF": EF_BASE, "EF_range": EF_RANGE, "days": DAYS}}
    dc = CI_BASE - CX
    lv = {"1min": Q1, "15min": agg["15"]["Q_kWh"], "60min": agg["60"]["Q_kWh"], "day": agg["1440"]["Q_kWh"]}
    out["levels_kWh"] = lv
    out["certified_kWh"] = {"Q_minus_phys": rec["interval"]["Q_minus"], "Q_plus_phys": rec["interval"]["Q_plus"],
                            "Q_minus_data": rec["interval_data"]["Q_minus"], "Q_plus_data": rec["interval_data"]["Q_plus"]}
    out["value_THB"] = {k: v * dc for k, v in lv.items()}
    out["phantom_THB"] = {k: (v - Q1) * dc for k, v in lv.items() if k != "1min"}
    out["phantom_kgCO2e"] = {k: (v - Q1) * EF_BASE for k, v in lv.items() if k != "1min"}
    out["community_accounting_kgCO2e"] = {k: v * EF_BASE for k, v in lv.items()}
    out["system_wide_avoided_kgCO2e_pure_accounting"] = 0.0
    out["certified_value_THB"] = [out["certified_kWh"]["Q_minus_phys"] * dc, out["certified_kWh"]["Q_plus_phys"] * dc]
    # annualised per community (365/29 scaling, stated as indicative only)
    f = 365 / DAYS
    out["annual_indicative"] = {"value_1min_THB": Q1 * dc * f, "phantom_60min_THB": (lv["60min"] - Q1) * dc * f,
                                "phantom_day_THB": (lv["day"] - Q1) * dc * f,
                                "phantom_60min_kgCO2e": (lv["60min"] - Q1) * EF_BASE * f}
    # sensitivity grid of the hourly phantom value per year
    grid = []
    for ci in np.linspace(*CI_RANGE, 5):
        for ef in EF_RANGE + (EF_BASE,):
            grid.append({"c_I": ci, "EF": ef, "phantom60_THB_yr": (lv["60min"] - Q1) * (ci - CX) * f,
                         "phantom60_kgCO2e_yr": (lv["60min"] - Q1) * ef * f})
    out["sensitivity"] = grid
    # external datasets: phantom share (TSB) is tariff independent
    a = load_json("aggregation.json")
    out["TSB"] = {ds: {b: a[ds][b]["TSB"] for b in ("15", "30", "60", "1440") if b in a[ds]} for ds in a}
    print({k: round(v, 2) for k, v in out["value_THB"].items()}, {k: round(v, 2) for k, v in out["phantom_THB"].items()})
    print(out["annual_indicative"])
    save_json(out, "econ_carbon.json")


if __name__ == "__main__":
    main()
