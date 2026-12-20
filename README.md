# IQM `[[4,2,2]]` star-QPU error budget and two-channel leakage study

Two self-contained Jupyter notebooks analyze IQM's six-transmon, central-resonator star architecture (`arXiv:2503.12869v3`, Configuration A) and the Jaynes-Cummings `MOVE` gate (`arXiv:2503.10903v3`).

Question: on a `[[4,2,2]]` star processor, when transmon `|2>` leakage and resonator `n >= 2` leakage are tracked separately inside the `2000 ns` overlapping cycle, which faults survive postselection, how much survival can reset and LRU recover without excessive error or cycle-time penalty, and what happens when residual photons remain in the shared bus?

## Notebooks

1. [`01_star_baseline_and_jc_move.ipynb`](01_star_baseline_and_jc_move.ipynb) embeds Configuration A verbatim, builds the `0 to 2000 ns` schedule (`w2` before `SQRT_Y`, end-of-cycle extensions in `A_X`'s post-readout slack, exact `pre_dump_ns`), samples `10^6` shots per point in `Stim` across all eight cardinal states (`N = 1..10`), runs the Appendix J ablation with quadratic `d = 2` fault-budget scaling, solves the `3 x 4` Jaynes-Cummings `MOVE` Hamiltonian in `QuTiP`, computes exact binomial resonator drain times, and exports `results/baseline_cache.json` plus Figures 1 and 2.
2. [`02_two_channel_leakage_study.ipynb`](02_two_channel_leakage_study.ipynb) loads `results/baseline_cache.json` and runs a vectorized two-channel Pauli plus excitation-level Monte Carlo with eight inline verification assertions, three baselines (`zero_leak`, `zero_leak + anc_reset`, `thermal_only`), a three-way LRU ablation bracketed by `dephase_res` and `no_kick`, readout sensitivity (`p_2to1 = 0.9` and Appendix G `none` vs. `post`), hypothetical `M = 1, 2, 3` photon dumps, a symmetric `1% + 1%` seeding check tracking mid-cycle `S_X` occupancy, an `n = 1` Pauli-frame upper bracket, and `|10>` / `|++>` checks (Figure 3).

## Main results

### Baseline and Jaynes-Cummings `MOVE` (`01_star_baseline_and_jc_move.ipynb`)

- Moving `w2` before `SQRT_Y` (`10^6` shots, `T2e`, verbatim Table 6 conversion) gives `P_S = 0.6723` (published `0.67`), survival `R^2 >= 0.99992`, `MAE = 0.112 pp`, and `chi^2(16) = 286.1` (down from `288.1` with `w2` after `SQRT_Y`). Standard `F_avg` gives `P_S = 0.6855` (`chi^2 = 218.7`); `T2*` gives `P_S = 0.6526` (`chi^2 = 675.8`). Because state-independent `T1` twirling cannot reproduce the experimental `Z`-basis spread (`0.25% to 0.58%`), `chi^2` only ranks variants.
- On `|00>_L`, the `N >= 2` refit keeps `P_L = 1.048` (vs. `1.061` for `N >= 1`), matching the analytical Cycle-1 random-`S_X`-projection intercept `p_final|SZ / p_SX_est = 1.079`. The remaining drop to hardware `P_L = 0.87` is an unexplained ~18% loss at `N = 0` beyond Tables 3 and 6.
- Appendix J ablation (`|00>_L`, `T2e`, `10^6` shots): `CZ` (`+13.87 pp` rejection, `+0.347 pp` `eps_L1`) and idling (`+9.23 pp`, `+0.333 pp`) dominate. Because `[[4,2,2]]` has distance `d = 2`, `eps_L` scales roughly as `(sum p_i)^2`: fractional budget contributions `1 - sqrt(eps_no_i / eps_all)` give `CZ ~ 51%`, idling `~48%`, `SQG ~ 8%`, and the rest `~6%` (sum `~1.13`), explaining why linear differences sum to `0.809%` versus `0.458%` baseline.
- `QuTiP` `3 x 4` `MOVE` (`alpha_q / 2pi = -187 MHz`, `80 ns`, `g / 2pi = 3.125 MHz`): `|e,1> -> |g,2> = 63.31%`, `|e,1> -> |e,1> = 36.54%`, and `|e,1> -> |f,0> = 0.143%`. Two `80 ns` dumps on pure `|g,2>` leave `63.37%` (`n = 0`, including `0.06%` via `|f,0>` after reset), `23.20%` (`n = 1`), and `13.43%` (`n = 2`).
- Static `+-5%` `MOVE` angle error gives `0.62%` single-`MOVE` and `2.45%` coherent double-`MOVE` swap infidelity, exceeding Table 3's worst qubit (`0.66% to 2.05%`). Table 3 thus bounds `|delta| <= 2.6% to 4.6%`, making the `+-10 pp` branching shift (`73.59% / 52.38%`) an upper bound and per-unload seeds above `~1%` stress tests.
- Passive decay to `1%` (`T1,res = 5.4 us`) takes `12.43 us` (`n = 2 -> P_2`), `24.87 us` (`n = 1 -> P_1`), or `28.60 us` (`n = 2 -> P_1 + P_2`). Per-cycle thermal repopulation over the `1.04 us` idle window is `0.16%` (`43 mK`), `0.60%` (`60 mK`), `1.39%` (`80 mK`), and `2.31%` (`100 mK`).

### Two-channel leakage (`02_two_channel_leakage_study.ipynb`, `N = 10`, `10^6` shots)

Nominal conditional inputs: `p_leak_q_ro = 0.5%` (post-assignment MIST), `p_leak_q_cz = 0.2%` (state-averaged), `T_r = 43 mK`, `p_res_seed = 0.5%` after `S_X` unload, `p_reset_residual = 0.5%`, `p_lru_comp_err = 0.25%`, active-reset thermal repopulation scaled to `83 ns / T1_q` (`~0.0025%` on `A_Z`), and shared Table 3 readout (`p_2to1 = 1.0`).

| Regime / case | `eta_10` (%) | `eps_L1 +- SE` (%) | `Q_dat` u (%) | `Res >= 2` mid / end (%) |
|---|---:|---:|---:|---:|
| `zero_leak (T_r -> 0)` | 0.977 | 0.530 +- 0.024 | 0.00 | 0.04 / 0.03 |
| `zero_leak + anc_reset` | 1.081 | 0.532 +- 0.023 | 0.00 | 0.03 / 0.03 |
| `thermal_only (43 mK)` | 0.993 | 0.555 +- 0.025 | 0.00 | 0.53 / 0.37 |
| `none` | 0.746 | 0.571 +- 0.029 | 9.83 | 1.70 / 1.18 |
| `postselection` (`93%` `|2>` flag) | 0.739 | 0.545 +- 0.028 | 9.82 | 1.72 / 1.21 |
| `anc_only` | 0.869 | 0.557 +- 0.027 | 9.80 | 1.52 / 1.08 |
| `data_only` | 0.691 | 0.587 +- 0.031 | 0.01 | 1.70 / 1.19 |
| `anc+data` | 0.842 | 0.608 +- 0.028 | 0.01 | 1.50 / 1.04 |
| `dump_M1 (246 ns)` *(hypothetical)* | 0.869 | 0.671 +- 0.029 | 0.01 | 0.18 / 0.06 |
| `dump_M2 (409 ns)` *(hypothetical)* | 0.875 | 0.633 +- 0.028 | 0.01 | 0.02 / 0.00 |
| `dump_M3 (572 ns, +132 ns)` *(hypothetical)* | 0.778 | 0.667 +- 0.031 | 0.01 | 0.02 / 0.00 |
| `passive_drain_5.4us` | 0.029 | 4.588 +- 0.647 | 0.01 | 0.49 / 0.05 |

- Ancilla reset produces the main survival gain (`0.869%` vs. `0.746%`), including a `+10.6%` relative lift even at zero leakage (`1.081%` vs. `0.977%`) from clearing hidden `|1>` states left after `1 -> 0` readout errors.
- Data-qubit LRU lowers survival under both detection brackets (`dephase_res`: `0.691%` vs. `0.746%`, `0.842%` vs. `0.869%`; `no_kick`, `500k` shots: `0.726%` vs. `0.844%`, `0.854%` vs. `0.978%`). Shifts in `eps_L1` across `none`, `anc_only`, and `anc+data` are not statistically significant (`SE ~ 0.028 pp`).
- Under Appendix G lower bounds (`e0 = 1%`, `e1 = 6%`, `e2 = 7%`), `none` (no `|2>` flag) gives `0.788%` (`eps_L1 = 0.768%`) and `post` (3-state flag) gives `0.785%` (`eps_L1 = 0.738%`), showing how `|1> -> |0>` relaxation bias raises `eps_L1` by `~0.20 pp`. At `p_2to1 = 0.9`, `anc_only` rises to `0.889%` (`none = 0.743%`).
- With active-reset thermal pumping fixed, `dump_M1` (`246 ns`) and `dump_M2` (`409 ns`) cut `Res >= 2` (mid-`S_X` / end) to `0.18% / 0.06%` and `0.02% / 0.00%`, lifting `eta_10` to `0.869% / 0.875%` (vs. `0.842%` for `anc+data`). Under the `couple_n1_frame=True` upper bracket (`500k` shots), `thermal_only` drops to `0.965%` and `dump_M2` keeps the same lift (`0.866%` vs. `0.836%`). At symmetric `1% + 1%` seeding (`couple_n1_frame=True`), `dump_M2` lifts `eta_10` from `0.723%` to `0.802%`, while mid-`S_X` `Res >= 2` remains `0.38%` (vs. `0.04%` post-dump and `0.03%` for `S_X`-only `2%` seeding at `eta_10 = 0.900%`).
- State checks (`250k` shots) keep the same ordering: `|10>_L` (`0.729%`, `0.845%`, `0.845%`) and `|++>_L` (`0.765%`, `0.858%`, `0.874%`).

## Limitations

- All leakage rates, reset residuals, LRU errors, and `T_r` values are conditional sensitivity inputs; `p_res_seed = 5%` exceeds realistic thermal heating and Table 3 angle bounds.
- The `data_only` / `anc+data` survival loss reflects `p_lru_comp_err = 0.25%` relative to `p_leak_q_cz = 0.2%` in postselected `[[4,2,2]]` detection, not scalable error correction without postselection.
- `p_leak_q_cz` is state-averaged and leaves `res_n` unchanged (physically `|e,1> -> |f,0>` consumes the photon); `p_leak_q_ro` ignores current-round outcome corruption; last-round `p_anc_surv` includes untested post-readout leaks and is not quoted.
- Repeated `photon_dump` is hypothetical and not demonstrated by IQM. The `83 ns` reset (`arXiv:2409.16748v2`) is a speed anchor from fixed-frequency qubits with tunable couplers; the `50 ns` flux LRU (`arXiv:2309.07060v1`) matches IQM's frequency-tunable transmons more closely.
- The `56.57 ns` (`tau / sqrt(2)`) tuned dump pulse, `w >= 6` flag circuits (`App. K-L`), and automated calibration workflows are out of scope.

## Reproduce

```bash
pip install -r requirements.txt
jupyter notebook 01_star_baseline_and_jc_move.ipynb
jupyter notebook 02_two_channel_leakage_study.ipynb
```

Notebook 2 defaults to `USE_CACHE = True` to verify all eight inline assertions and rebuild `fig3` from `results/leakage_sweeps.csv` quickly; set `USE_CACHE = False` to re-run all `~28M` Monte Carlo shots (~14 min single-process).

## Files

```text
01_star_baseline_and_jc_move.ipynb
02_two_channel_leakage_study.ipynb
requirements.txt
README.md
results/
  baseline_cache.json
  stim_table2_comparison.csv
  stim_ablation.csv
  jc_move_table.csv
  leakage_sweeps.csv
  fig1_stim_validation_ablation.png
  fig2_jc_move_and_drain.png
  fig3_two_channel_regimes.png
```
