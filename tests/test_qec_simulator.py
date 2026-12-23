import json
import math
from pathlib import Path
import unittest

import numpy as np

from iqm_star.qec_simulator import (
    LeakageParams,
    _apply_jc_move,
    _apply_q_t1_th,
    build_cycle_schedule,
    simulate_decision_action,
    simulate_mc,
)

ROOT = Path(__file__).resolve().parents[1]
CACHE = json.loads((ROOT / "results" / "baseline_cache.json").read_text(encoding="utf-8"))
CONFIG = CACHE["config_a"]
MOVE_TABLE = CACHE["move_nom"]


class QecSimulatorTests(unittest.TestCase):
    def test_n10_zero_leak_reference_matches_nb02_cached_baseline(self):
        result = simulate_mc(
            CONFIG,
            MOVE_TABLE,
            LeakageParams(
                p_leak_q_ro=0.0,
                p_leak_q_cz=0.0,
                p_res_seed=0.0,
                p_reset_residual=0.0,
                p_lru_comp_err=0.0,
                res_temp_mk=1.0,
                twirl_post_ro_anc=False,
            ),
            "00",
            10,
            1_000_000,
            seed=101,
        )
        self.assertEqual(result["n_cycles"], 10)
        self.assertEqual(result["shots"], 1_000_000)
        self.assertEqual(result["survivors"], 11_230)
        self.assertAlmostEqual(result["eta_n"], 0.01123, places=12)
        self.assertAlmostEqual(result["eps1_eff"], 0.005618601152905189, places=12)
        self.assertIn("eps1_eff", result)

    def test_data_t21_factor_zero_disables_return_and_four_returns(self):
        levels = np.full(128, 2, dtype=np.uint8)
        ex = np.zeros((128, 7), dtype=np.uint8)
        ez = np.zeros_like(ex)
        _apply_q_t1_th(np.random.default_rng(5), levels, 1e9, 20.0, 0.0, True, ex, ez, 2, q2_factor=0.0)
        self.assertTrue(np.all(levels == 2))
        levels = np.full(128, 2, dtype=np.uint8)
        _apply_q_t1_th(np.random.default_rng(5), levels, 1_000.0, 20.0, 0.0, True, ex, ez, 2, q2_factor=4.0)
        self.assertGreater(float(np.mean(levels == 1)), 0.10)

    def test_optional_direct_move_leakage_acts_on_excited_move_population(self):
        shots = 50_000
        levels = np.ones(shots, dtype=np.uint8)
        res_n = np.zeros(shots, dtype=np.uint8)
        ex = np.zeros((shots, 7), dtype=np.uint8)
        ez = np.zeros_like(ex)
        _apply_jc_move(
            np.random.default_rng(6), ex, ez, 0, levels, res_n,
            MOVE_TABLE, 0.0, p_q_leak=1.0,
        )
        self.assertGreater(float(np.mean(levels == 2)), 0.40)

    def test_new_leakage_parameters_preserve_legacy_positional_field_order(self):
        params = LeakageParams(0.001, 0.002, 43.0)
        self.assertEqual(params.p_leak_q_ro, 0.001)
        self.assertEqual(params.p_leak_q_cz, 0.002)
        self.assertEqual(params.res_temp_mk, 43.0)
        self.assertEqual(params.p_leak_q_mv, 0.0)
        self.assertEqual(params.p_leak_q_bg, 0.0)

    def test_direct_move_leakage_accumulates_on_even_repeat_counts(self):
        leakage_rates = []
        for repeats in (1, 2, 4):
            shots = 50_000
            levels = np.ones(shots, dtype=np.uint8)
            res_n = np.zeros(shots, dtype=np.uint8)
            ex = np.zeros((shots, 7), dtype=np.uint8)
            ez = np.zeros_like(ex)
            rng = np.random.default_rng(17)
            for _ in range(repeats):
                _apply_jc_move(rng, ex, ez, 0, levels, res_n, MOVE_TABLE, 0.0, p_q_leak=0.1)
            leakage_rates.append(float(np.mean(levels == 2)))
        self.assertGreater(leakage_rates[1], leakage_rates[0] + 0.03)
        self.assertGreater(leakage_rates[2], leakage_rates[1] + 0.05)

    def test_optional_background_leakage_is_active_and_default_is_zero(self):
        base = dict(
            p_leak_q_ro=0.0,
            p_leak_q_cz=0.0,
            p_res_seed=0.0,
            res_temp_mk=1.0,
            p_reset_residual=0.0,
            p_lru_comp_err=0.0,
            apply_level_t1=False,
        )
        no_bg = simulate_mc(CONFIG, MOVE_TABLE, LeakageParams(**base), "00", 1, 5_000, seed=11)
        with_bg = simulate_mc(
            CONFIG, MOVE_TABLE, LeakageParams(**base, p_leak_q_bg=1.0), "00", 1, 5_000, seed=11
        )
        self.assertEqual(no_bg["p_data_uncond"], 0.0)
        self.assertGreater(with_bg["p_data_uncond"], 0.0)

    def test_decision_adapter_returns_finite_metrics_and_maps_actions(self):
        eta, eps1 = simulate_decision_action(
            CONFIG, MOVE_TABLE, 0.01, 0.01, 0.005,
            anc_reset=True, data_lru=True, dump_m2=True,
            shots=5_000, n_cycles=2, seed=9,
        )
        self.assertTrue(math.isfinite(eta))
        self.assertTrue(math.isfinite(eps1))
        schedule = build_cycle_schedule(t_lru_ns=83.0, m_dumps=2)
        self.assertTrue(schedule["dump_fits_in_slack"])


if __name__ == "__main__":
    unittest.main()
