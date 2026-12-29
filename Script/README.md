# TRACE-Flex

Code for "Identifiability limits and recoverability of community energy sharing under incomplete metering:
implications for settlement and metering design" (submitted to Sustainable Energy, Grids and Networks).

Repository: https://github.com/coresearch8899-code/community-energy-sharing

This repository contains code only. The adiHOME meter data are available from the corresponding author on
reasonable request. Public datasets must be downloaded from their providers:

| Dataset | Source | Used by |
|---|---|---|
| OPSD household data (1-min) | https://data.open-power-system-data.org/household_data/ (CC BY 4.0) | s03, s04, s06 |
| Pecan Street Dataport, 1-min sample | https://www.pecanstreet.org/dataport/ (licence required) | s03, s04 |
| Ausgrid solar home electricity data | Ausgrid website (Ausgrid terms of use) | s03, s05 |
| SimBench feeders | `pip install simbench` (ODbL) | s05 |
| ERA5 single levels (hourly) | Copernicus Climate Data Store (Copernicus licence) | s09 |
| NASA POWER (hourly) | https://power.larc.nasa.gov/ | s09 |

Paths are portable: the project folder is the parent of this code folder (override with `TRACE_FLEX_ROOT`);
raw inputs are read from `TRACE_FLEX_WORK` (default `<project>/../work`), and the station, ERA5 and NASA POWER
folders from `TRACE_FLEX_STATION`, `TRACE_FLEX_ERA5` and `TRACE_FLEX_POWER`. Outputs go to `<project>/data`
(private intermediate files), `results/`, `figures/` and `manuscript/`.

The public release is built with `python make_release.py` (code, tests, README, requirements and LICENSE only; no
data, results or `__pycache__`). The result files (`results/*.json`, `solver_log_*.csv`, the gap-level
relaxation manifest `relax_used` in `revision2.json`) are derived from the private meter data and are shared
with editors and reviewers, or on request, together with the data.
`python make_review_package.py` collects them, with the verification and unit-test reports and the latest
manuscript, into `release/TRACE-Flex-results-for-review.zip` for the editor and reviewers only (not for the
public repository).

## Requirements

`pip install -r requirements.txt` installs the exact versions used for the published results (Python 3.13.7).
None of the data above is redistributed here.

## Tests

`python -m pip install -r requirements.txt`, then `python -m pytest tests -v > ../results/test_report.txt`
(or `python tests/test_core.py`), checks the core results on small instances by exhaustive
enumeration: the identity, sign and nesting of Theorem 1 (also for a final partial settlement block) and the virtual
battery of Corollary 1; that solver incumbents are reported only when verified feasible (residual, integrality, finite
objective, dual bound on the correct side); that the MILP bounds
of shared energy, of the settlement bias and of the joint TSB test equal the enumerated extremes of a grid feasible
set that contains every breakpoint; that counter anchors only narrow the set; the units (W, Wh, kWh); and the
state-of-charge and value balance of `results/battery_value.json`, including its minute-level dispatch checks; a
deficit-before-surplus interval (the virtual store of Corollary 1 needs a sufficient initial state of charge and is
cyclic over each interval); and the solver outcome rules (relaxation only after proven infeasibility, retry and
stop on a solver failure, LP bounds, the numerical margin of the joint test).

## Run order

| Script | Purpose | Output (results/) |
|---|---|---|
| `s01_audit_adihome.py` | Meter audit, fault taxonomy, counter provenance and regime detection | `audit_adihome.json` |
| `s02_reconstruct_adihome.py` | Sequential counter-anchored reconstruction (heuristic) and MILP-certified intervals | `recon_adihome.json` |
| `s03_aggregation.py` | Settlement bias (Theorem 1), TSB with day-block bootstrap, community-size effect | `aggregation.json` |
| `s04_fault_injection.py` | Gap-injection benchmark (LI, Kalman, XGBoost, energy balance, TRACE-Flex) and interval coverage | `fault_injection.csv` |
| `s05_network.py` | Backward–forward sweep power flow on SimBench feeders, voltage and thermal curtailment, curtailment-loss identity (Proposition 4), worst-case export test | `network.json` |
| `s06_fault_detection.py` | Physical fault-detection rules vs IQR and z-score | `fault_detection.json` |
| `s07_econ_carbon.py` | Phantom credit and carbon accounting with sensitivity | `econ_carbon.json` |
| `s09a_load_station.py` | Load the 1-min Chiang Mai weather/PV station files (data on request) | `data/station_1min.pkl` |
| `s09_weather_season.py` | Weather-driven synthetic community scenario (349 days), mechanism, Corollary 1 check, battery dispatch, ERA5/NASA POWER comparison | `weather_season.json` |
| `s10_revision.py` | E14 sequential heuristic vs joint reconstruction (Clarabel), E15 device/empirical/statistical tiers, E16 certified settlement bias and interval choice, E17 value of meter information, paired bootstrap, curtailment identity stress test | `revision.json`, `revision_identity.json`, `joint_vs_seq_benchmark.csv` |
| `s05b_worstcase.py` | Device-tier worst cases on N1: maximum export and maximum import (service limit), slack voltage ±0.02 pu | `network_worstcase.json` |
| `s09b_battery_value.py` | Battery value net of charging energy and state-of-charge change | `battery_value.json` |
| `s11_revision2.py` | Second revision, run as `py s11_revision2.py starts stats anchor window bench full stalesens stats2 stats3` (parts can run separately; `stats2` recomputes the clustered statistics from stored results; `stats3` repeats them with 7-day blocks and with overlap-merged clusters): exact replicate starts of s04, day-clustered paired statistics, hybrid-inverter counter sensitivity (E18), shared relaxation levels across tiers, solver logs, joint worst-case TSB test Φ and R* brackets (E16b), E14 on the exact replicates, three-tier coverage | `revision2.json`, `solver_log_*.csv`, `replicate_starts.csv`, `joint_vs_seq_benchmark.csv`, `coverage_tiers_adihome.csv` |
| `s14_staleness_check.py` | Measured counter lag per house, channel and logging regime (check of the staleness allowance, Eq. 6); run after `s01` | `staleness_check.json`, `staleness_check.csv` |
| `s15_verify_results.py` | Component-level audit of the certification results: gap-by-gap relaxation levels identical in all tiers and used by every Q, B and PHI component (common feasible set), solver statuses, bound validity, dual side, incumbent verification, joint-test margins and component logs, nesting of both endpoints; run after `s11` | `verification_report.json`, `relaxation_manifest.csv` |
| `s13_e14_feasible.py` | E14 sub-optimality statistics restricted to feasible heuristic solutions (complementarity, load bounds and all anchors met) | `e14_feasible.json` |
| `s12_frontier.py` | Certified settlement decision frontier (longest certified interval vs tolerance, M1/M2/M3) from `revision2.json`; run after `s11` | `figures/Fig10_frontier.*`, `decision_frontier.json` |
| `s08_figures.py` | All figures (600 dpi PNG and PDF) | `figures/` |
| `build_manuscript.py`, `build_extras.py` | Word manuscript, supplementary material, highlights, cover letter | `manuscript/` |

Core modules: `trace_flex.py` (sharing, aggregation bias, counter-anchored sequential heuristic, joint QP, MILP intervals of
sharing and of the settlement bias), `pipeline.py` (community object, trust tiers, priors, anchors, relaxation
ladder), `network.py` (feeder model, BFS solver, voltage and thermal export control).

Run times on a laptop: `s04_fault_injection.py` about 40 min; `s11_revision2.py` several hours (`full` and
`bench` dominate; `bench` checkpoints every 20 replicates and resumes after an interruption).

Certification settings in `s11`: counter staleness allowance per house, channel and logging regime, from
`s14`: adiHOME 1 and 3 device rating × 10-min refresh (import 2.5 kWh, export and generation 0.935 kWh) from the
start of the day of their regime change, adiHOME 2 and 4 0.1 kWh on every channel (measured lag at most 77 Wh); relaxation levels are fixed per gap by the statistical tier
and reused by every tier and by the bias and joint-TSB programmes, so all bounds refer to the same feasible set.
`results/revision2_prev_uniform_stale.json` keeps the earlier run with a uniform 0.9 kWh allowance and
`results/_backup_before_stale_fix_2026-12-07/` the run without an allowance for adiHOME 2 and 4.

Reproducibility: random seeds are fixed in each script (`numpy.random.default_rng` with explicit seeds; the
cluster bootstrap uses seed 1 and 5,000 resamples). `s11 starts` re-creates the replicate starts of s04 from the
same random stream and checks them against the stored true shared energy. Every MILP solve is logged per
component: the Q and B problems in `results/solver_log_<period>_<tier>.csv` and the joint TSB tests (decision
ladder and R* brackets; kind `PHI<interval>_<tolerance>`) in `results/solver_log_phi_<period>_<tier>.csv`,
with status, dual bound, incumbent, absolute and relative gap, residual, runtime, relaxation level, incumbent and
bound validity flags. `s11 phi` reruns only the joint tests on the stored, frozen manifest and bounds. The MILPs use HiGHS with a 120 s limit per component; reported bounds are dual
bounds, so a run on a faster or slower machine can give slightly tighter or looser values, which remain valid.

## Licence

MIT (code). Data remain under their providers' licences.
