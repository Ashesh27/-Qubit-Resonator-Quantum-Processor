import unittest

import numpy as np

from iqm_star.diagnostics import DiagnosticModel
from iqm_star.move import MoveParameters
from iqm_star.scenario_trial import _profile_c01_likelihoods, _shared_conditions


class ScenarioTrialTests(unittest.TestCase):
    def test_shared_suite_has_consistent_terminal_readout_and_probe_usage(self):
        model = DiagnosticModel(
            move=MoveParameters(n_transmon=4, n_resonator=4),
            qubit_assignment=np.eye(4),
            probe_response=np.eye(4),
        )
        conditions = _shared_conditions(model)
        self.assertEqual(len(conditions), 18)
        self.assertTrue(all(condition.readout_cycle_ns == 1000.0 for condition in conditions))
        self.assertEqual(sum(condition.probe_bus for condition in conditions), 6)
        self.assertEqual(len({condition.name for condition in conditions}), 18)

    def test_profiled_c01_mle_recovers_interior_floor(self):
        p0 = np.array([[[0.9, 0.1]]])
        pmax = np.array([[[0.4, 0.6]]])
        counts = np.array([[[70, 30]]])
        scores, estimate = _profile_c01_likelihoods(counts, p0, pmax)
        self.assertEqual(scores.shape, (1, 1))
        self.assertAlmostEqual(estimate[0, 0], 0.02, places=8)

    def test_profiled_c01_mle_can_recover_beyond_previous_three_point_ceiling(self):
        p0 = np.array([[[0.9, 0.1]]])
        pmax = np.array([[[0.4, 0.6]]])
        counts = np.array([[[50, 50]]])
        _, estimate = _profile_c01_likelihoods(counts, p0, pmax)
        self.assertAlmostEqual(estimate[0, 0], 0.04, places=8)


if __name__ == "__main__":
    unittest.main()
