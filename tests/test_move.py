import unittest

import qutip as qt

from iqm_star.move import (
    MoveParameters,
    excitation_number_operator,
    move_hamiltonian,
    move_propagator,
    transition_probabilities,
)


class MoveModelTests(unittest.TestCase):
    def setUp(self):
        self.params = MoveParameters()

    def test_jc_move_matches_notebook_nominal_regression(self):
        probs = transition_probabilities((1, 1), self.params)
        self.assertAlmostEqual(probs[(0, 2)], 0.6331300001878519, delta=5e-7)
        self.assertAlmostEqual(probs[(1, 1)], 0.3654406719310948, delta=5e-7)
        self.assertAlmostEqual(probs[(2, 0)], 0.0014293278810535513, delta=5e-7)

    def test_rwa_jc_move_conserves_total_excitation(self):
        hamiltonian = move_hamiltonian(self.params)
        number = excitation_number_operator(self.params)
        self.assertLess((hamiltonian * number - number * hamiltonian).norm(), 1e-10)

    def test_move_propagator_is_unitary_and_matches_evolution(self):
        unitary = move_propagator(self.params)
        identity = qt.tensor(qt.qeye(self.params.n_transmon), qt.qeye(self.params.n_resonator))
        self.assertLess((unitary.dag() * unitary - identity).norm(), 1e-10)
        state = unitary * qt.tensor(
            qt.basis(self.params.n_transmon, 1), qt.basis(self.params.n_resonator, 1)
        )
        p = transition_probabilities((1, 1), self.params)
        self.assertAlmostEqual(abs(state.full().ravel()[2]) ** 2, p[(0, 2)], delta=1e-12)

    def test_e0_to_f0_is_forbidden_by_excitation_conservation(self):
        probs = transition_probabilities((1, 0), self.params)
        self.assertLess(probs[(2, 0)], 1e-12)

    def test_cutoffs_cover_nominal_two_photon_move(self):
        initial = (1, 2)
        q3 = transition_probabilities(initial, MoveParameters(n_transmon=3, n_resonator=4))
        q4 = transition_probabilities(initial, MoveParameters(n_transmon=4, n_resonator=4))
        q4r6 = transition_probabilities(initial, MoveParameters(n_transmon=4, n_resonator=6))
        q3_q4_difference = max(abs(q3.get(k, 0.0) - q4.get(k, 0.0)) for k in q4)
        r4_r6_difference = max(abs(q4.get(k, 0.0) - q4r6.get(k, 0.0)) for k in q4r6)
        self.assertLess(q3_q4_difference, 1e-5)
        self.assertLess(q4[(3, 0)], 1e-6)
        self.assertLess(r4_r6_difference, 1e-12)

    def test_invalid_truncations_are_rejected(self):
        with self.assertRaises(ValueError):
            MoveParameters(n_transmon=2)
        with self.assertRaises(ValueError):
            MoveParameters(n_resonator=1)


if __name__ == "__main__":
    unittest.main()
