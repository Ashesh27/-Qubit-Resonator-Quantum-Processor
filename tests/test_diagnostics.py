import unittest

import numpy as np
import qutip as qt

from iqm_star.diagnostics import (
    DiagnosticCondition,
    DiagnosticModel,
    chernoff_information,
    diagnostic_response_matrix,
    joint_chernoff_information,
    pairwise_total_variation,
    shots_per_condition_for_error,
    simulate_condition,
)
from iqm_star.move import MoveParameters, move_propagator


def make_model(
    *, pulse_leak=0.0, post=None, q_t1=None, idle_leak=0.0, residual_photons=0.0, res_t1=5.4
):
    move = MoveParameters(n_transmon=4, n_resonator=4)
    return DiagnosticModel(
        move=move,
        qubit_assignment=np.eye(4),
        probe_response=np.eye(4),
        t1_res_us=res_t1,
        resonator_frequency_ghz=4.22,
        temperature_mk=0.0,
        readout_post_transitions=post,
        pulse_e_to_f_probability=pulse_leak,
        qubit_transition_t1_us=q_t1,
        idle_e_to_f_rate_per_us=idle_leak,
        residual_photon_probability=residual_photons,
    )


class DiagnosticTests(unittest.TestCase):
    def test_seeded_photon_move_populates_bus_two_photon_sector(self):
        result = simulate_condition(
            make_model(), DiagnosticCondition("seeded", initial_q_level=1, initial_photons=1)
        )
        self.assertGreater(result.true_q_resonator[0, 2], 0.60)
        self.assertAlmostEqual(float(result.true_q_resonator.sum()), 1.0)

    def test_delay_signature_is_strong_in_bus_but_weak_in_transmon_f_level(self):
        model = make_model()
        results = [
            simulate_condition(
                model,
                DiagnosticCondition(
                    f"{multiple}T1",
                    initial_q_level=0,
                    initial_photons=1,
                    wait_ns=multiple * 5400.0,
                    q_level_after_wait=1,
                ),
            )
            for multiple in (0, 1, 2)
        ]
        p_bus_two = [result.true_q_resonator[:, 2].sum() for result in results]
        p_transmon_f = [result.true_q_resonator[2, :].sum() for result in results]
        self.assertGreater(p_bus_two[0], p_bus_two[1])
        self.assertGreater(p_bus_two[1], p_bus_two[2])
        self.assertLess(p_bus_two[1], 0.5 * p_bus_two[0])
        self.assertLess(max(p_transmon_f), 0.002)

    def test_wait_scan_decays_single_seeded_photon_with_resonator_t1(self):
        result = simulate_condition(
            make_model(),
            DiagnosticCondition("one_t1", initial_q_level=0, initial_photons=1, wait_ns=5400.0, apply_move=False),
        )
        self.assertAlmostEqual(result.true_q_resonator[0, 1], np.exp(-1.0), delta=1e-8)

    def test_qubit_can_be_prepared_after_bus_wait(self):
        result = simulate_condition(
            make_model(),
            DiagnosticCondition(
                "seed_wait_prepare_move",
                initial_q_level=0,
                initial_photons=1,
                wait_ns=0.0,
                q_level_after_wait=1,
            ),
        )
        self.assertGreater(result.true_q_resonator[0, 2], 0.60)

    def test_qubit_t1_is_included_during_matched_wait(self):
        result = simulate_condition(
            make_model(q_t1=(20.0, 10.0, 6.7)),
            DiagnosticCondition("q_idle", initial_q_level=1, wait_ns=20_000.0, apply_move=False),
        )
        self.assertAlmostEqual(result.true_q_resonator[1, :].sum(), np.exp(-1.0), delta=1e-8)

    def test_phenomenological_idle_leakage_accumulates_during_wait(self):
        result = simulate_condition(
            make_model(idle_leak=0.02),
            DiagnosticCondition("idle_leak", initial_q_level=1, wait_ns=10_000.0, apply_move=False),
        )
        self.assertAlmostEqual(result.true_q_resonator[2, :].sum(), 1.0 - np.exp(-0.2), delta=1e-8)

    def test_repeated_move_pulses_apply_the_same_unitary_repeatedly(self):
        model = make_model(res_t1=1e12)
        condition = DiagnosticCondition(
            "two_moves", initial_q_level=1, initial_photons=0, move_repeats=2
        )
        actual = simulate_condition(model, condition).true_q_resonator.ravel()
        unitary = move_propagator(model.move)
        initial = qt.tensor(
            qt.basis(model.move.n_transmon, 1),
            qt.basis(model.move.n_resonator, 0),
        )
        rho = qt.ket2dm(initial)
        for _ in range(2):
            rho = unitary * rho * unitary.dag()
        expected = np.real(np.diag(rho.full()))
        np.testing.assert_allclose(actual, expected, atol=1e-8)

    def test_move_leakage_accumulates_on_even_and_odd_pulse_counts(self):
        model = make_model(pulse_leak=0.02)
        populations = []
        for repeats in (1, 2, 4, 8):
            result = simulate_condition(
                model,
                DiagnosticCondition(
                    f"leaky_{repeats}", initial_q_level=1, move_repeats=repeats
                ),
            )
            q_numbers = np.arange(result.true_q_resonator.shape[0])[:, None]
            r_numbers = np.arange(result.true_q_resonator.shape[1])[None, :]
            populations.append(float(((q_numbers + r_numbers) * result.true_q_resonator).sum()))
        self.assertTrue(all(b > a for a, b in zip(populations, populations[1:])), populations)

    def test_unseeded_residual_photon_probability_is_a_mixture(self):
        model = make_model(residual_photons=0.02)
        result = simulate_condition(
            model,
            DiagnosticCondition("residual", initial_q_level=0, apply_move=False),
        )
        self.assertAlmostEqual(result.true_q_resonator[0, 0], 0.98, places=10)
        self.assertAlmostEqual(result.true_q_resonator[0, 1], 0.02, places=10)

    def test_readout_cycle_includes_transmon_t1_between_readouts(self):
        post = np.eye(4)
        post[1] = [0.0, 0.99, 0.01, 0.0]
        model = make_model(post=post, q_t1=(20.0, 10.0, 6.7))
        result = simulate_condition(
            model,
            DiagnosticCondition(
                "two_readouts_with_decay", initial_q_level=1, apply_move=False,
                n_readouts=2, readout_cycle_ns=1000.0,
            ),
        )
        expected = 0.01 * np.exp(-0.05 - 0.1)
        self.assertAlmostEqual(result.observation_probabilities[2, :].sum(), expected, delta=1e-8)

    def test_bus_decays_during_readout_before_terminal_probe(self):
        result = simulate_condition(
            make_model(),
            DiagnosticCondition(
                "bus_decay_in_ro", initial_q_level=0, initial_photons=1,
                apply_move=False, readout_cycle_ns=5400.0,
            ),
        )
        bus_probabilities = result.observation_probabilities.sum(axis=0)
        self.assertAlmostEqual(bus_probabilities[1], np.exp(-1.0), delta=1e-8)
        self.assertAlmostEqual(bus_probabilities[0], 1.0 - np.exp(-1.0), delta=1e-8)

    def test_bus_probe_can_be_marginalized_for_non_probe_conditions(self):
        model = make_model(residual_photons=0.05)
        condition = DiagnosticCondition(
            "transmon_only", initial_q_level=0, apply_move=False, probe_bus=False
        )
        result = simulate_condition(model, condition)
        self.assertAlmostEqual(result.observation_probabilities[:, 0].sum(), 1.0)
        np.testing.assert_allclose(result.observation_probabilities[:, 1:], 0.0, atol=1e-12)

    def test_direct_move_pulse_leakage_is_an_explicit_separate_channel(self):
        result = simulate_condition(
            make_model(pulse_leak=1.0),
            DiagnosticCondition("vacuum_move", initial_q_level=1, initial_photons=0),
        )
        self.assertGreater(result.true_q_resonator[2, :].sum(), 0.99)

    def test_post_readout_transition_changes_next_state_not_reported_label(self):
        post = np.eye(4)
        post[0] = [0.0, 0.0, 1.0, 0.0]
        result = simulate_condition(
            make_model(post=post),
            DiagnosticCondition("mist", initial_q_level=0, initial_photons=0, apply_move=False),
        )
        self.assertEqual(result.observation_probabilities.shape, (4, 4))
        self.assertAlmostEqual(result.observation_probabilities[0, 0], 1.0)

    def test_repeated_readouts_accumulate_post_mist(self):
        post = np.eye(4)
        post[0] = [0.9, 0.0, 0.1, 0.0]
        result = simulate_condition(
            make_model(post=post),
            DiagnosticCondition(
                "three_readouts", initial_q_level=0, initial_photons=0, apply_move=False, n_readouts=3
            ),
        )
        p_reported_f = result.observation_probabilities[2, :].sum()
        self.assertEqual(result.observation_probabilities.shape, (4, 4))
        self.assertAlmostEqual(p_reported_f, 1.0 - 0.9**2, places=12)

    def test_binary_readout_does_not_reveal_hidden_post_readout_state(self):
        binary_q = np.array(
            [[0.99, 0.01], [0.02, 0.98], [0.25, 0.75], [0.4, 0.6]], dtype=float
        )
        model = DiagnosticModel(
            move=MoveParameters(n_transmon=4, n_resonator=4),
            qubit_assignment=binary_q,
            probe_response=np.eye(4),
        )
        result = simulate_condition(
            model,
            DiagnosticCondition("binary", initial_q_level=2, initial_photons=1, apply_move=False),
        )
        self.assertEqual(result.observation_probabilities.shape, (2, 4))
        np.testing.assert_allclose(result.observation_probabilities[:, 1], binary_q[2])
        self.assertAlmostEqual(result.observation_probabilities.sum(), 1.0)

    def test_response_matrix_and_total_variation_are_well_formed(self):
        base = make_model()
        mist = make_model(post=np.array([[0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float))
        conditions = [
            DiagnosticCondition("readout", initial_q_level=0, apply_move=False, n_readouts=2)
        ]
        response = diagnostic_response_matrix({"base": base, "mist": mist}, conditions)
        self.assertEqual(response.probabilities.shape[0:2], (2, 1))
        np.testing.assert_allclose(response.probabilities.sum(axis=2), 1.0)
        tv = pairwise_total_variation(response.probabilities)
        self.assertAlmostEqual(tv[0, 1, 0], 1.0)

    def test_response_matrix_rejects_different_outcome_tensor_shapes(self):
        move = MoveParameters(n_transmon=4, n_resonator=4)
        binary_q = np.array([[1, 0], [0, 1], [0, 1], [0, 1]], dtype=float)
        binary_probe = np.array([[1, 0], [0, 1], [0, 1], [0, 1]], dtype=float)
        model_a = DiagnosticModel(move, binary_q, np.eye(4))
        model_b = DiagnosticModel(move, np.eye(4), binary_probe)
        with self.assertRaises(ValueError):
            diagnostic_response_matrix(
                {"a": model_a, "b": model_b}, [DiagnosticCondition("one")]
            )

    def test_chernoff_information_and_shot_bound_respect_identifiability(self):
        identical = np.array([0.25, 0.75])
        different = np.array([0.75, 0.25])
        self.assertEqual(chernoff_information(identical, identical), 0.0)
        self.assertEqual(joint_chernoff_information(identical[None, :], identical[None, :]), 0.0)
        self.assertGreater(chernoff_information(identical, different), 0.0)
        self.assertEqual(shots_per_condition_for_error(identical[None, :], identical[None, :]), np.inf)
        self.assertGreater(shots_per_condition_for_error(identical[None, :], different[None, :]), 0)


if __name__ == "__main__":
    unittest.main()
