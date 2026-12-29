"""Step 13 - E14 sub-optimality statistics restricted to heuristic solutions that are feasible for
Eq. (9): complementarity, load bounds AND all counter anchors met. Only for those does the gap
(J_seq - J_LB)/J_LB bound the sub-optimality of a feasible solution.
Outputs results/e14_feasible.json
"""
import json
import pandas as pd
from common import RES, save_json
from s02_reconstruct_adihome import build


def main():
    com, _ = build()
    com.set_tier("data")
    com.reconstruct("trace", diagnose=True)
    d = pd.DataFrame(com.diag)
    unreach = d.status_seq.str.startswith("anchor")
    has_lb = d.J_lb.notna()
    feas = d.seq_feasible & ~unreach
    ok = has_lb & feas
    rel = ((d.J_seq - d.J_lb) / d.J_lb)[ok]
    out = {"n_gaps": int(len(d)), "n_no_lower_bound": int((~has_lb).sum()),
           "n_seq_violates_complementarity_or_load": int((~d.seq_feasible).sum()),
           "n_seq_anchor_unreachable": int(unreach.sum()),
           "n_excluded": int((~ok).sum()), "n_compared": int(ok.sum()),
           "rel_gap_median": float(rel.median()), "rel_gap_p90": float(rel.quantile(0.9)),
           "share_within_0p1pct": float((rel <= 1e-3).mean()), "share_within_1pct": float((rel <= 1e-2).mean()),
           "weighted_rel_gap": float((d.J_seq - d.J_lb)[ok].sum() / d.J_lb[ok].sum())}
    print(out)
    save_json(out, "e14_feasible.json")


if __name__ == "__main__":
    main()
