# IQM `[[4,2,2]]` star-QPU leakage, reset, and calibration study

Six linked notebooks reproduce the `[[4,2,2]]` error-detection experiment on IQM's six-transmon, central-resonator star architecture (`arXiv:2503.12869v3`, Configurations A and B), model photon-conditioned leakage in the `MOVE` gate (`arXiv:2503.10903v3`), and test what diagnostic sequences separate candidate leakage mechanisms under drift.

The code under `src/iqm_star/` implements the square-pulse Jaynes-Cummings `MOVE` Hamiltonian, thermal transmon and resonator channels, readout assignment and state transitions, a two-state CZ exchange scenario (using the published `sqrt(n)` coupling rule), an open-system two-probe bus sensor, and the shared vectorized cycle simulator used by Notebooks 02 and 06.

## Notebooks

1. [`01_star_baseline_and_jc_move.ipynb`](01_star_baseline_and_jc_move.ipynb): embeds Configuration A, lays out the `0 to 2000 ns` cycle schedule (`w2` before `SQRT_Y`, end-of-cycle extensions in `A_X` slack), samples `10^6` shots per point in `Stim`, runs the Appendix J ablation, solves the `3 x 4` Jaynes-Cummings `MOVE` gate in `QuTiP`, and checks Table II, Table I (Config B shadow-tomography estimator), and Bell `|Phi>_L` with a deterministic `128 x 128` Kraus density-matrix solver (Figures 1 and 2).
2. [`02_two_channel_leakage_study.ipynb`](02_two_channel_leakage_study.ipynb): tracks transmon `|2>` levels and resonator Fock states inside the `2000 ns` cycle using `src/iqm_star/qec_simulator.py`, with nine regression assertions. Compares ancilla reset, data-qubit LRU, Appendix G readout sensitivity, passive draining, hypothetical `M = 1, 2, 3` photon dumps, and the `n = 1` Pauli-frame upper bracket (Figure 3).
3. [`03_leakage_identifiability_and_doe.ipynb`](03_leakage_identifiability_and_doe.ipynb): extracts exact PDF vector coordinates from `Fig. 10` and `Fig. 11`, fits all `24` data-qubit traces, compares cross-run markers against single-run `N_run = 20` trajectories, derives the rank-1 Fisher ridge algebraically, tests `Fig. 10` (`|00>_L`) under sticky ancilla leakage, runs `E0` to `E5` DoE with `lambda_bg` as a nuisance, evaluates misspecified generators, and runs the two-probe bus-sensor and readout-floor drift profiling suite (Figure 4).
4. [`04_fig10_syndrome_excess.ipynb`](04_fig10_syndrome_excess.ipynb): scores candidate mechanisms across all `114` `Fig. 10` points plus `P_S` (Config A and B), sweeping unmeasured data-`|2>` return over `T10/T21 = 0, 1, 2, 4` and running the `|Phi>_L` sign test against `Fig. 11d` (Figure 5).
5. [`05_calibration_landscape.ipynb`](05_calibration_landscape.ipynb): benchmarks grid scan, coordinate descent, and constrained Bayesian optimization (`cEI`, static and sliding-window `W = 20`) on a synthetic 4D pulse landscape (`A_ro, t_ro, s_mv, tau_r`) with `F_RO >= 98%`, `F_MOVE >= 99%`, and a resonant drift jump (Figure 6).
6. [`06_decision_value.ipynb`](06_decision_value.ipynb): exploratory mitigation-ranking and `EVPI` study sharing the Notebook 02 simulator across assumed `H_ro`, `H_mv`, `H_mix`, and `H_bg` scenarios, plus a `T21` sensitivity sweep (Figure 7).

## Key results

- **Baseline and Kraus check (01):** `Stim` (`T2e`, Table 6 formulas) gives `P_S = 0.672` (published `0.67`). Exact amplitude damping lowers Table II `chi^2(16)` from `294.2` to `251.2`; asymmetric readout raises it to `275.7`. Coherent spectator `ZZ` (`6.5 / 8.5 kHz`) shifts `chi^2(16)` by `+0.06 / +0.11`. On Config B Table I, emulating the shadow-tomography estimator isolates a `-7.8%` readout bias.
- **`MOVE` gate leakage (01):** given an excited qubit and one stray bus photon, an ideal `80 ns` swap transfers `63.3%` to `|g,2>` and `0.14%` to `|f,0>`.
- **Two-channel cycle trade-offs (02, conditional on assumed rates):** at `10^6` shots and `N = 10` under `0.5%` ancilla readout leakage, `zero_leak` gives `1.123%` (`zero_leak + anc_reset`: `1.121%`), `none` gives `0.827%`, `postselection` gives `0.832%`, `anc_only` lifts survival to `0.918%` (`+11.0%` relative, `z = +6.90`), and `anc+data` lowers it to `0.865%` (`-5.8%`, with assumed `0.25%` depolarizing cost per data LRU). Passive `5.4 us` draining collapses survival to `0.045%`; hypothetical `dump_M1` / `dump_M2` reach `0.909%` / `0.903%` against their `anc+data` control (`0.865%`).
- **Vector extraction and `Fig. 11` drift (03):** `data/extract_fig10_11.py` extracts `720` `Fig. 11` end markers, `2508` mid-circuit nodes (`0.000000` endpoint residual across `228` trajectories), `120` `Fig. 10` end markers, and `1254` mid-circuit nodes; overlay checks sit in `data/overlays/`. On `Fig. 11`, `22/24` data-qubit traces rise at `> 2 sigma` (`QB1` to `QB5` median `+0.173%/cycle`, `lambda_bg = 0.0048/cycle`; `QB6` `N = 1` offset `0.054 to 0.103`, `lambda_bg = 0.0066/cycle`). Cross-run vs. `N_run = 20` mean `chi^2/dof` drops from `157.3` to `17.79`, with `6/12` ancilla traces jumping by `> 0.05`.
- **Joint `Fig. 10` test (04, `114` points + `2` `P_S`):**

| Model | `k` | `RMS` | `BIC_loose` | `P_S` (A / B) | `sl_00Z` | `sl_PhiZ` | `sl_PhiX` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `M0a: paper_table6, 0 leak` | 0 | 0.0753 | 5907.6 | 0.680 / 0.711 | +0.02 | +0.01 | +0.00 |
| `M0b: standard_favg, 0 leak` | 0 | 0.0833 | 7229.9 | 0.693 / 0.719 | -0.00 | +0.00 | -0.00 |
| `M1a: sticky |2>->1 (0.018/cyc)` | 0 | 0.0809 | 6815.7 | 0.663 / 0.702 | -0.08 | -0.13 | -0.11 |
| `M3a-nk: Fig.11 rates, no CZ kick` | 0 | 0.0806 | 6774.7 | 0.690 / 0.719 | +0.01 | +0.02 | +0.00 |
| `M3a: Fig.11 rates, T21=T10/2` | 0 | 0.0451 | 2116.2 | 0.683 / 0.707 | +0.23 | +0.23 | +0.21 |
| `M3b: fitted lam_bg = 0.010` | 1 | 0.0186 | 374.5 | 0.669 / 0.688 | +0.36 | +0.38 | +0.37 |
| `M1b: random P(1|2)=0.5 (0.040)` | 1 | 0.0226 | 567.2 | 0.646 / 0.668 | +0.26 | +0.48 | +0.44 |
| `M2b: Res thermal 120 mK` | 1 | 0.0246 | 638.2 | 0.667 / 0.701 | +0.16 | +0.20 | +0.19 |
| `Hardware Fig. 10 (exact PDF)` | - | 0.0000 | - | 0.675 / 0.714 | +0.41 | +0.19 | +0.56 |

- **`Fig. 10c` sign test (04):** hardware gives `sigma_Z(20) - sigma_X(20) = -0.060`. With `Fig. 11` data rates and assumed `T21 = T10/2`, sticky `P(1|2) = 0.95` at `A_Z = 0.040` gives `-0.032`; random `P(1|2) = 0.50` gives `+0.053`.
- **DoE, bus sensor, and drift profiling (03):** with `lambda_bg` as a nuisance, `E1 + E2 + E5` needs `6.96e3` shots (`~1.4 s` at assumed `200 us` `t_rep`). Omitting `lambda_bg = 0.004` biases `(lambda_ro, lambda_mv)` by `-16.0% / -15.0%`; sequential `2x` drift biases both by `+56.4% / +54.8%` vs. `+0.5%` interleaved. The open-system two-probe bus sensor gives `P(11|n=2) = 0.586` at assumed `43 mK` (`0.633` idealized), with `16.9%` one-photon decay during the preceding `1 us` readout window. Shifting the `|2>` false-positive floor `c01` by `+0.5` pp drops fixed-calibration readout classification from `99.4%` to `44.6%` (`0.6%` at `+1` pp); profiling `c01` over `[0, 0.05]` recovers `97.4%` (`96.6%` at `+1` pp; `91.8%` macro at `+3` pp). The five-parameter local Fisher matrix is full rank (`cond = 25.57`).
- **Synthetic calibration (05):** sliding-window BO (`W = 20`) lands within `1.2x` of the post-jump constrained optimum in `19/25` seeds (`21.0` evals median), vs. `15/25` frozen BO, `6/25` coordinate descent, and `0/25` grid scan.
- **Exploratory decision study (06):** at `250k` shots per point under assumed hypotheses, `dump_M2` ranks first in-cycle across all four hypotheses (`1.030% / 0.893% / 0.846% / 0.762%`); one-shot winners are `anc_reset` (`H_ro`, `H_mix`), `tune_MOVE` (`H_mv`), and `tune_BG` (`H_bg`), with `EVPI = 0.039` pp under a uniform prior. In the `T21` sweep (`results/decision_t21_sensitivity.csv`), only `H_bg` with no mitigation rises monotonically (`+0.052` pp from factor `0` to `4`, `~2.3` unpaired SE, single run).

## Assumptions and limits

- All per-gate leakage rates, reset residuals, LRU errors, `T_r`, `t_rep` (`50 / 200 us`), probe assignment matrices, and the `1%` readout transition / `MOVE` exposure rates are conditional inputs, not measurements on IQM hardware.
- `Fig. 10` and `Fig. 11` come from separate measurement blocks; quantitative comparisons assume comparable leakage rates across runs.
- Data-`|2>` return time `T21` is unmeasured and swept explicitly; `M3a` assumes `T21 = T10/2`, and `M3b` hits the upper edge of its grid (`0.010/cycle`). Neither identifies the hardware mechanism.
- The `dephase_res` CZ kick is phenomenological. The `MOVE` solver is an RWA continuation outside the one-excitation subspace. Measurement backaction after the terminal two-probe readout is omitted.
- Repeated `photon_dump` is hypothetical and not demonstrated by IQM. Notebook `05`'s 4D pulse landscape is synthetic. Notebook `06` is exploratory.
- The `c01` drift-profiling MLE is evaluated against the same synthetic model family used to generate the test data.

## Reproduce

```bash
pip install -r requirements.txt
pip install -e .
python -m unittest discover -s tests -v
python data/extract_fig10_11.py --pdf ../2503.12869v3.pdf
jupyter notebook 01_star_baseline_and_jc_move.ipynb
```

Notebooks `02` through `06` run from the cached CSV and JSON outputs under `results/` (`02` defaults to `USE_CACHE = True`).

## Layout

```text
01_star_baseline_and_jc_move.ipynb
02_two_channel_leakage_study.ipynb
03_leakage_identifiability_and_doe.ipynb
04_fig10_syndrome_excess.ipynb
05_calibration_landscape.ipynb
06_decision_value.ipynb
src/iqm_star/    # channels, move, cz, measurement, bus_probe, diagnostics, scenario_trial, qec_simulator
tests/           # 63 unit and notebook regression tests
data/            # PDF vector extractor, extracted CSVs, overlay checks in data/overlays/
results/         # cached CSV/JSON outputs and figures fig1 to fig7 + step3_diagnostics_summary.png
pyproject.toml
requirements.txt
```
