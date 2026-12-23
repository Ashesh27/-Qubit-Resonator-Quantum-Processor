import unittest

import numpy as np
import qutip as qt

from iqm_star.channels import (
    resonator_collapse_operators,
    thermal_occupation,
    thermal_populations,
    transmon_collapse_operators,
)


class ChannelTests(unittest.TestCase):
    def test_transmon_thermal_populations_obey_boltzmann_ratios(self):
        populations = thermal_populations(3, 4.67, 43.0, alpha_q_mhz=-187.0)
        ratio_01 = populations[1] / populations[0]
        ratio_12 = populations[2] / populations[1]
        self.assertAlmostEqual(float(populations.sum()), 1.0)
        expected_01 = thermal_occupation(4.67, 43.0) / (1.0 + thermal_occupation(4.67, 43.0))
        expected_12 = thermal_occupation(4.483, 43.0) / (1.0 + thermal_occupation(4.483, 43.0))
        self.assertAlmostEqual(ratio_01, expected_01)
        self.assertAlmostEqual(ratio_12, expected_12)

    def test_measured_t1_sets_total_up_down_rate(self):
        ops = transmon_collapse_operators(2, [20.0], 4.67, 43.0)
        self.assertEqual(len(ops), 2)
        down_rate = abs(ops[0].full()[0, 1]) ** 2
        up_rate = abs(ops[1].full()[1, 0]) ** 2
        self.assertAlmostEqual(down_rate + up_rate, 1.0 / 20.0)
        self.assertGreater(up_rate, 0.0)

    def test_resonator_has_thermal_up_jump_and_consistent_dephasing(self):
        ops = resonator_collapse_operators(4, 5.4, 4.22, 43.0, t2_01_us=10.3)
        self.assertEqual(len(ops), 3)
        self.assertGreater(thermal_occupation(4.22, 43.0), 0.0)
        self.assertGreater(abs(ops[1].full()[1, 0]), 0.0)
        self.assertTrue(np.isfinite(np.asarray(ops[-1].full())).all())

    def test_unphysical_t2_is_rejected(self):
        with self.assertRaises(ValueError):
            transmon_collapse_operators(2, [20.0], 4.67, 0.0, t2_01_us=60.0)

    def test_small_rounded_t1_t2_inconsistency_is_clipped(self):
        ops = transmon_collapse_operators(
            3, [26.1, 13.05], 4.67, 46.3, alpha_q_mhz=-187.0, t2_01_us=51.3
        )
        self.assertEqual(len(ops), 4)

    def test_thermal_steady_states_match_truncated_boltzmann_populations(self):
        f_q, temp_q, alpha = 4.67, 43.0, -187.0
        q_ops = transmon_collapse_operators(3, [26.1, 13.05], f_q, temp_q, alpha_q_mhz=alpha)
        q_ss = qt.steadystate(0 * qt.qeye(3), q_ops)
        np.testing.assert_allclose(
            np.real(q_ss.diag()), thermal_populations(3, f_q, temp_q, alpha), atol=1e-10
        )

        f_r, temp_r = 4.22, 120.0
        r_ops = resonator_collapse_operators(5, 5.4, f_r, temp_r)
        r_ss = qt.steadystate(0 * qt.qeye(5), r_ops)
        np.testing.assert_allclose(
            np.real(r_ss.diag()), thermal_populations(5, f_r, temp_r), atol=1e-10
        )

    def test_t1_and_t2_decay_match_analytic_exponentials(self):
        t1_us, t2_us = 20.0, 30.0
        times = np.array([0.0, 0.5, 1.0, 2.0])
        ground = qt.basis(2, 0)
        excited = qt.basis(2, 1)
        plus = (ground + excited).unit()
        h = 0 * qt.qeye(2)

        for c_ops in (
            transmon_collapse_operators(2, [t1_us], 4.67, 0.0, t2_01_us=t2_us),
            resonator_collapse_operators(2, t1_us, 4.67, 0.0, t2_01_us=t2_us),
        ):
            options = {"atol": 1e-12, "rtol": 1e-12}
            pop_result = qt.mesolve(
                h, qt.ket2dm(excited), times, c_ops=c_ops, e_ops=[qt.num(2)], options=options
            )
            coh_result = qt.mesolve(
                h, qt.ket2dm(plus), times, c_ops=c_ops, e_ops=[qt.sigmax()], options=options
            )
            np.testing.assert_allclose(pop_result.expect[0], np.exp(-times / t1_us), atol=1e-9)
            np.testing.assert_allclose(coh_result.expect[0], np.exp(-times / t2_us), atol=1e-9)

    def test_temperature_sweep_can_use_explicit_pure_dephasing_rate(self):
        with self.assertRaises(ValueError):
            transmon_collapse_operators(
                3, [26.1, 13.05], 4.67, 120.0, alpha_q_mhz=-187.0, t2_01_us=51.3
            )
        ops = transmon_collapse_operators(
            3,
            [26.1, 13.05],
            4.67,
            120.0,
            alpha_q_mhz=-187.0,
            gamma_phi_01_per_us=0.01,
        )
        self.assertEqual(len(ops), 5)

    def test_bosonic_t2_bound_includes_one_to_two_thermal_excitation(self):
        # At this temperature, |1> -> |2> makes T2=6.5 us impossible for a
        # 3-level oscillator; the 2-level truncation has no such channel.
        resonator_collapse_operators(2, 5.4, 4.22, 120.0, t2_01_us=6.5)
        with self.assertRaises(ValueError):
            resonator_collapse_operators(3, 5.4, 4.22, 120.0, t2_01_us=6.5)


if __name__ == "__main__":
    unittest.main()
