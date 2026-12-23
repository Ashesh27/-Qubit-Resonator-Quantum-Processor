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


## Reproduce

```bash
pip install -r requirements.txt
pip install -e .
jupyter notebook 01_star_baseline_and_jc_move.ipynb
```

Notebooks `02` through `06` run from the cached CSV and JSON outputs under `results/` (`02` defaults to `USE_CACHE = True`).

