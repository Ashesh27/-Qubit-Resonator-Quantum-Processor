import unittest

import numpy as np

from iqm_star.bus_probe import bus_probe_response_matrix
from iqm_star.move import MoveParameters


class BusProbeTests(unittest.TestCase):
    def test_two_sequential_moves_build_joint_binary_response(self):
        move = MoveParameters(move_ns=80.0, alpha_q_mhz=-187.0, detuning_mhz=0.0,
                              n_transmon=3, n_resonator=4)
        assignment = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
        response = bus_probe_response_matrix(
            move=move,
            probe_assignment=assignment,
            probe_transition_t1_us=(1e12, 1e12),
            resonator_t1_us=1e12,
            resonator_frequency_ghz=4.22,
            temperature_mk=0.0,
        )
        self.assertEqual(response.shape, (4, 4))
        np.testing.assert_allclose(response.sum(axis=1), 1.0, atol=1e-10)
        self.assertAlmostEqual(response[0, 0], 1.0, delta=1e-8)
        self.assertAlmostEqual(response[1, 2], 1.0, delta=2e-8)
        self.assertAlmostEqual(response[2, 3], 0.6331, delta=0.01)

    def test_thermal_probe_initialization_changes_empty_bus_background(self):
        move = MoveParameters(move_ns=80.0, alpha_q_mhz=-187.0, detuning_mhz=0.0,
                              n_transmon=3, n_resonator=4)
        assignment = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
        common = dict(
            move=move,
            probe_assignment=assignment,
            probe_transition_t1_us=(1e12, 1e12),
            resonator_t1_us=1e12,
            resonator_frequency_ghz=4.22,
        )
        cold = bus_probe_response_matrix(**common, temperature_mk=0.0)
        warm = bus_probe_response_matrix(**common, temperature_mk=43.0)
        self.assertGreater(warm[0, 1] - cold[0, 1], 0.004)


if __name__ == "__main__":
    unittest.main()
