"""Build the confidential package for the editor and reviewers: release/TRACE-Flex-results-for-review.zip

Not for the public repository: these files are derived from the private adiHOME meter and station data.
Contains the result files that the manuscript and the Supplementary Material are built from, the
solver logs, the relaxation manifest, the verification and unit-test reports and the latest
manuscript, Supplementary Material and PDFs. A SHA-256 manifest is written into the archive.
"""
import hashlib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES, MS, OUT = ROOT / "results", ROOT / "manuscript", ROOT / "release"
RESULT_FILES = ["revision2.json", "decision_frontier.json", "relaxation_manifest.csv", "verification_report.json",
                "battery_value.json", "staleness_check.json", "staleness_check.csv", "coverage_tiers_adihome.csv",
                "network_worstcase.json", "network.json", "aggregation.json", "e14_feasible.json",
                "weather_season.json", "test_report.txt"]
DOCS = ["Manuscript_TRACE-Flex_AppliedEnergy.docx", "Manuscript_TRACE-Flex_AppliedEnergy.pdf",
        "Supplementary_Material_TRACE-Flex.docx", "Supplementary_Material_TRACE-Flex.pdf"]
README = """TRACE-Flex - results package for the editor and reviewers (confidential)

Derived from private meter and station data; please do not redistribute.
results/revision2.json          certified bounds (E15-E19), joint TSB tests, relaxation manifest (relax_used)
results/decision_frontier.json  certified settlement decision frontier (Fig. 10)
results/solver_log_*.csv        one row per MILP component (Q and B problems): status, dual bound, incumbent,
                                gap, residual, incumbent validity, bound validity, relaxation level
results/solver_log_phi_*.csv    the same for every component of every joint TSB test (kind PHI<interval>_<eps>)
results/relaxation_manifest.csv frozen relaxation level of every Q component (common feasible set)
results/verification_report.json  audit by s15_verify_results.py (statuses, bounds, margins, nesting)
results/battery_value.json      battery energy accounting incl. minute-level checks (349-day scenario)
results/test_report.txt         python -m pytest tests -v
The code is in the public repository; rerun with s11_revision2.py, s12_frontier.py, s15_verify_results.py.
"""


def main():
    OUT.mkdir(exist_ok=True)
    zp = OUT / "TRACE-Flex-results-for-review.zip"
    items = [(RES / f, f"results/{f}") for f in RESULT_FILES]
    items += [(p, f"results/{p.name}") for p in sorted(RES.glob("solver_log_*.csv"))]
    items += [(MS / f, f"manuscript/{f}") for f in DOCS]
    missing = [a for p, a in items if not p.exists()]
    if missing:
        raise SystemExit(f"missing: {missing}")
    lines = []
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("README.txt", README)
        for p, arc in items:
            z.write(p, arc)
            lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {arc}")
        z.writestr("SHA256SUMS.txt", "\n".join(lines) + "\n")
    print(zp, len(items), "files")


if __name__ == "__main__":
    main()
