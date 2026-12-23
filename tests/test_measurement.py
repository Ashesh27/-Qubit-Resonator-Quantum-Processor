import unittest

import numpy as np

from iqm_star.measurement import (
    assignment_from_diagonal,
    readout_joint_probabilities,
    readout_probabilities,
    readout_transition_matrix,
    sample_readout,
)


class MeasurementTests(unittest.TestCase):
    def setUp(self):
        weights = np.array([[0.0, 0.8, 0.2], [0.5, 0.0, 0.5], [0.3, 0.7, 0.0]])
        self.confusion = assignment_from_diagonal(np.array([0.99, 0.94, 0.93]), weights)

    def test_confusion_rows_are_reported_label_probabilities(self):
        np.testing.assert_allclose(self.confusion.sum(axis=1), 1.0)
        np.testing.assert_allclose(np.diag(self.confusion), [0.99, 0.94, 0.93])

    def test_transition_rates_generate_stochastic_post_readout_state(self):
        transitions = readout_transition_matrix(3, {(0, 1): 1.0, (1, 0): 0.2}, 1000.0)
        np.testing.assert_allclose(transitions.sum(axis=1), 1.0, atol=1e-12)
        self.assertGreater(transitions[0, 1], 0.0)
        composed = readout_probabilities(self.confusion, transitions)
        np.testing.assert_allclose(composed.sum(axis=1), 1.0, atol=1e-12)

    def test_qutrit_to_binary_assignment_and_post_mist_order(self):
        confusion = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
        post = np.array([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        labels = readout_probabilities(confusion, post_transitions=post)
        np.testing.assert_array_equal(labels, confusion)
        joint = readout_joint_probabilities(confusion, post_transitions=post)
        self.assertEqual(joint.shape, (3, 2, 3))
        self.assertEqual(joint[0, 0, 1], 1.0)

    def test_sampling_keeps_physical_transition_and_assignment_separate(self):
        transition = np.array([[0.0, 1.0], [0.0, 1.0]])
        assignment = np.eye(2)
        post, reported = sample_readout(
            np.zeros(100, dtype=int), assignment, np.random.default_rng(7), transition
        )
        self.assertTrue(np.all(post == 1))
        np.testing.assert_array_equal(reported, post)

    def test_sampling_supports_rectangular_assignment_without_python_shot_loop(self):
        confusion = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
        true = np.array([0, 1, 2] * 1000)
        post, reported = sample_readout(true, confusion, np.random.default_rng(11))
        np.testing.assert_array_equal(post, true)
        np.testing.assert_array_equal(reported, np.where(true == 0, 0, 1))

    def test_invalid_confusion_is_rejected(self):
        with self.assertRaises(ValueError):
            assignment_from_diagonal(np.array([0.9, 0.9]), np.array([[0.0, 0.0], [0.0, 0.0]]))


if __name__ == "__main__":
    unittest.main()
