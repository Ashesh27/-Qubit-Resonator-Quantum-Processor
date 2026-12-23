"""Shared-design mechanism comparison under explicitly assumed parameters.

The readout confusion matrix is a scenario input. The bus-probe matrix is
calculated from two sequential open-system MOVE pulses and a binary probe
assignment model. Neither response model is an IQM calibration.
"""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Any

import numpy as np

from .bus_probe import bus_probe_response_matrix
from .diagnostics import (
    DiagnosticCondition,
    DiagnosticModel,
    diagnostic_response_matrix,
    joint_chernoff_information,
    observation_probabilities_from_joint,
    pairwise_total_variation,
    shots_per_condition_for_error,
    simulate_condition,
)
from .move import MoveParameters


PARAMETER_NAMES = ("lambda_ro", "lambda_move", "p1_res", "lambda_bg", "c01_floor")
PARAMETER_UNITS = ("per readout", "per pulse", "probability", "per us", "probability")


def _scenario_model() -> DiagnosticModel:
    """Build one noisy scenario with a physics-derived two-qubit bus probe."""
    assignment = np.array(
        [
            [0.985, 0.010, 0.005],
            [0.010, 0.980, 0.010],
            [0.030, 0.070, 0.900],
            [0.050, 0.100, 0.850],
        ]
    )
    probe_assignment = np.array(
        [
            [0.990, 0.010],
            [0.020, 0.980],
            [0.080, 0.920],
            [0.140, 0.860],
        ]
    )
    move = MoveParameters(
        move_ns=80.0,
        alpha_q_mhz=-187.0,
        detuning_mhz=0.0,
        n_transmon=4,
        n_resonator=4,
    )
    probe_response = bus_probe_response_matrix(
        move=move,
        probe_assignment=probe_assignment,
        probe_transition_t1_us=(20.0, 10.0, 6.7),
        resonator_t1_us=5.4,
        resonator_frequency_ghz=4.22,
        probe_frequency_ghz=4.67,
        temperature_mk=43.0,
    )
    return DiagnosticModel(
        move=move,
        qubit_assignment=assignment,
        probe_response=probe_response,
        t1_res_us=5.4,
        resonator_frequency_ghz=4.22,
        temperature_mk=43.0,
        qubit_transition_t1_us=(20.0, 10.0, 6.7),
        qubit_frequency_ghz=4.67,
    )


def _readout_mist_model(base: DiagnosticModel, probability: float) -> DiagnosticModel:
    post = np.eye(base.move.n_transmon)
    post[1] = [0.0, 1.0 - probability, probability, 0.0]
    return replace(base, readout_post_transitions=post)


def _move_pulse_model(base: DiagnosticModel, probability: float) -> DiagnosticModel:
    return replace(base, pulse_e_to_f_probability=probability)


def _residual_photon_model(base: DiagnosticModel, probability: float) -> DiagnosticModel:
    return replace(base, residual_photon_probability=probability)


def _idle_leak_model(base: DiagnosticModel, rate_per_us: float) -> DiagnosticModel:
    return replace(base, idle_e_to_f_rate_per_us=rate_per_us)


def _false_positive_floor(model: DiagnosticModel, increment: float) -> DiagnosticModel:
    """Increase assignment-to-|2> floor for physical |0> and |1> rows."""
    assignment = model.qubit_assignment.copy()
    if increment < 0 or increment > min(assignment[0, 0], assignment[1, 1]):
        raise ValueError("false-positive floor increment is outside the probability range")
    assignment[0, 0] -= increment
    assignment[0, 2] += increment
    assignment[1, 1] -= increment
    assignment[1, 2] += increment
    return replace(model, qubit_assignment=assignment)


def _row2_confusion_shift(model: DiagnosticModel, epsilon: float) -> DiagnosticModel:
    """Shift |2> assignment toward |1> and bus n=2 response toward n=1."""
    assignment = model.qubit_assignment.copy()
    probe = model.probe_response.copy()
    if epsilon < 0 or epsilon > min(assignment[2, 2], 1.0):
        raise ValueError("row-2 confusion shift is outside the probability range")
    assignment[2, 2] -= epsilon
    assignment[2, 1] += epsilon
    probe[2] = (1.0 - epsilon) * probe[2] + epsilon * probe[1]
    return replace(model, qubit_assignment=assignment, probe_response=probe)


def _shared_conditions(base: DiagnosticModel) -> tuple[DiagnosticCondition, ...]:
    """Same controlled suite for every hypothesis, including cross-effects."""
    conditions: list[DiagnosticCondition] = []
    conditions.extend(
        DiagnosticCondition(
            f"readouts_{count}",
            initial_q_level=1,
            apply_move=False,
            n_readouts=count,
            readout_cycle_ns=1000.0,
            probe_bus=False,
        )
        for count in (1, 2, 4, 8)
    )
    conditions.extend(
        DiagnosticCondition(
            f"move_pulses_{count}",
            initial_q_level=1,
            apply_move=True,
            move_repeats=count,
            readout_cycle_ns=1000.0,
            probe_bus=False,
        )
        for count in (1, 2, 4, 8)
    )
    conditions.extend(
        DiagnosticCondition(
            f"seeded_{multiple:g}_T1", initial_q_level=0, initial_photons=1,
            wait_ns=multiple * base.t1_res_us * 1000.0, q_level_after_wait=1,
            apply_move=True, readout_cycle_ns=1000.0, probe_bus=True,
        )
        for multiple in (0.0, 0.5, 1.0, 2.0)
    )
    conditions.extend(
        DiagnosticCondition(
            f"unseeded_probe_{mode}",
            initial_q_level=0 if mode == "no_move" else 1,
            apply_move=mode == "after_move",
            readout_cycle_ns=1000.0,
            probe_bus=True,
        )
        for mode in ("no_move", "after_move")
    )
    conditions.extend(
        DiagnosticCondition(
            f"idle_{duration:g}_us", initial_q_level=1,
            wait_ns=duration * 1000.0, apply_move=False,
            readout_cycle_ns=1000.0, probe_bus=False,
        )
        for duration in (0.25, 0.5, 1.0, 2.0)
    )
    return tuple(conditions)


def _hypotheses(base: DiagnosticModel) -> dict[str, DiagnosticModel]:
    return {
        "baseline": base,
        "readout_induced": _readout_mist_model(base, 0.01),
        "move_pulse": _move_pulse_model(base, 0.01),
        "residual_photons": _residual_photon_model(base, 0.02),
        "idle_background": _idle_leak_model(base, 0.01),
    }


def _condition_probabilities(
    model: DiagnosticModel, conditions: tuple[DiagnosticCondition, ...]
) -> np.ndarray:
    return np.stack(
        [simulate_condition(model, condition).observation_probabilities.ravel() for condition in conditions]
    )


def _probabilities_from_latents(
    model: DiagnosticModel,
    latent_populations: np.ndarray,
    conditions: tuple[DiagnosticCondition, ...],
) -> np.ndarray:
    return np.stack(
        [
            observation_probabilities_from_joint(model, latent, condition.probe_bus).ravel()
            for latent, condition in zip(latent_populations, conditions)
        ]
    )


def _profile_c01_likelihoods(
    counts: np.ndarray,
    probabilities_at_zero: np.ndarray,
    probabilities_at_maximum: np.ndarray,
    maximum_floor: float = 0.05,
    iterations: int = 35,
) -> tuple[np.ndarray, np.ndarray]:
    """Profile a continuous c01 floor by bisection for each model and trial.

    Assignment probabilities are affine in the added floor, so each model's
    categorical log-likelihood is concave in the nuisance floor.
    """
    model_count = probabilities_at_zero.shape[0]
    slope = (probabilities_at_maximum - probabilities_at_zero) / maximum_floor
    lower = np.zeros((counts.shape[0], model_count), dtype=float)
    upper = np.full_like(lower, maximum_floor)
    tiny = np.finfo(float).tiny
    for _ in range(iterations):
        middle = 0.5 * (lower + upper)
        probabilities = probabilities_at_zero[None, ...] + middle[:, :, None, None] * slope[None, ...]
        derivative = np.sum(
            counts[:, None, ...] * slope[None, ...] / np.maximum(probabilities, tiny),
            axis=(2, 3),
        )
        lower = np.where(derivative > 0.0, middle, lower)
        upper = np.where(derivative <= 0.0, middle, upper)
    estimates = 0.5 * (lower + upper)
    fitted = probabilities_at_zero[None, ...] + estimates[:, :, None, None] * slope[None, ...]
    log_likelihoods = np.sum(counts[:, None, ...] * np.log(np.maximum(fitted, tiny)), axis=(2, 3))
    return log_likelihoods, estimates


def _pairwise_rows(response: np.ndarray, names: tuple[str, ...]) -> list[dict[str, Any]]:
    tv_by_condition = pairwise_total_variation(response)
    rows: list[dict[str, Any]] = []
    for i, name_i in enumerate(names):
        for j, name_j in enumerate(names):
            p, q = response[i], response[j]
            joint_information = joint_chernoff_information(p, q)
            shots = shots_per_condition_for_error(p, q, target_error=0.05)
            rows.append(
                {
                    "hypothesis_a": name_i,
                    "hypothesis_b": name_j,
                    "mean_condition_tv": float(tv_by_condition[i, j].mean()),
                    "max_condition_tv": float(tv_by_condition[i, j].max()),
                    "joint_chernoff_information": joint_information,
                    "shots_per_condition_for_95pct_pairwise_bound": shots,
                    "condition_count": response.shape[1],
                }
            )
    return rows


def _residual_scan_rows(base: DiagnosticModel) -> list[dict[str, Any]]:
    conditions = (
        DiagnosticCondition(
            "unseeded_probe", initial_q_level=0, apply_move=False,
            readout_cycle_ns=1000.0, probe_bus=True,
        ),
        DiagnosticCondition(
            "unseeded_after_move", initial_q_level=1, apply_move=True,
            readout_cycle_ns=1000.0, probe_bus=True,
        ),
    )
    p0 = _condition_probabilities(base, conditions)
    rows: list[dict[str, Any]] = []
    for p1 in (0.01, 0.02, 0.05):
        model = _residual_photon_model(base, p1)
        p1_rows = _condition_probabilities(model, conditions)
        shots = shots_per_condition_for_error(p0, p1_rows, target_error=0.05)
        for idx, condition in enumerate(conditions):
            probe_outcomes = p1_rows[idx].reshape(base.qubit_assignment.shape[1], 4).sum(axis=0)
            single_shots = shots_per_condition_for_error(
                p0[idx][None, :], p1_rows[idx][None, :], target_error=0.05
            )
            rows.append(
                {
                    "residual_p1": p1,
                    "condition": condition.name,
                    "total_variation_vs_empty": 0.5 * float(np.abs(p0[idx] - p1_rows[idx]).sum()),
                    "p_reported_11": float(probe_outcomes[3]),
                    "shots_for_95pct_single_condition": single_shots,
                    "shots_per_condition_for_95pct_two_condition_bound": shots,
                }
            )
    return rows


def _fisher_crlb_rows(
    base: DiagnosticModel,
    conditions: tuple[DiagnosticCondition, ...],
    shots_per_condition: int = 1000,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Finite-difference mixture FIM and local CRLB under the shared suite."""
    theta = np.array([0.01, 0.01, 0.02, 0.01, 0.005], dtype=float)
    steps = np.array([0.001, 0.001, 0.001, 0.001, 0.001], dtype=float)

    def model_at(values: np.ndarray) -> DiagnosticModel:
        ro, move, residual, background, c01 = values
        if not 0 <= ro <= 1 or not 0 <= move < 1 or not 0 <= residual <= 1 or background < 0:
            raise ValueError("Fisher trial parameter left its physical domain")
        result = _false_positive_floor(base, float(c01))
        return replace(
            result,
            readout_post_transitions=_readout_mist_model(result, float(ro)).readout_post_transitions,
            pulse_e_to_f_probability=float(move),
            residual_photon_probability=float(residual),
            idle_e_to_f_rate_per_us=float(background),
        )

    central = _condition_probabilities(model_at(theta), conditions)
    gradients = np.zeros((len(theta),) + central.shape, dtype=float)
    for parameter, step in enumerate(steps):
        plus, minus = theta.copy(), theta.copy()
        plus[parameter] += step
        minus[parameter] -= step
        p_plus = _condition_probabilities(model_at(plus), conditions)
        p_minus = _condition_probabilities(model_at(minus), conditions)
        gradients[parameter] = (p_plus - p_minus) / (2.0 * step)
    inverse_probability = np.divide(
        1.0, central, out=np.zeros_like(central), where=central > 0.0
    )
    fisher = np.einsum(
        "kco,lco,co->kl", gradients, gradients, inverse_probability, optimize=True
    )
    eigenvalues = np.linalg.eigvalsh(fisher)
    tolerance = max(float(eigenvalues.max()), 1.0) * 1e-10
    rank = int(np.count_nonzero(eigenvalues > tolerance))
    covariance = np.linalg.pinv(fisher * shots_per_condition, rcond=1e-12)
    sigma = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    condition_number = float(eigenvalues.max() / eigenvalues.min()) if eigenvalues.min() > 0 else math.inf
    crlb_rows = [
        {
            "parameter": name,
            "unit": unit,
            "nominal_value": float(value),
            "local_crlb_sigma": float(sigma[idx]),
            "shots_per_condition": shots_per_condition,
            "condition_count": len(conditions),
            "fisher_rank": rank,
            "fisher_condition_number": condition_number,
            "parameter_count": len(theta),
        }
        for idx, (name, unit, value) in enumerate(zip(PARAMETER_NAMES, PARAMETER_UNITS, theta))
    ]
    eigen_rows = [
        {"eigen_index": idx, "fisher_eigenvalue_per_shot": float(value), "fisher_rank": rank}
        for idx, value in enumerate(eigenvalues)
    ]
    return crlb_rows, eigen_rows


def run_scenario_trial(
    *,
    drift_shots_per_condition: int = 1000,
    repetitions: int = 500,
    seed: int = 240319,
) -> dict[str, Any]:
    """Run shared-suite pairwise, residual-photon, drift and local-FIM studies.

    The multiclass drift classifier is trained on nominal response matrices.
    Synthetic data receive an additive |0>,|1> -> reported-|2> floor shift and
    a separate |2>/bus-n=2 confusion shift. Outputs are conditional design
    calculations, not observed IQM performance.
    """
    if drift_shots_per_condition < 1 or repetitions < 1:
        raise ValueError("shot and repetition counts must be positive integers")
    base = _scenario_model()
    conditions = _shared_conditions(base)
    models = _hypotheses(base)
    names = tuple(models)
    response_object = diagnostic_response_matrix(models, conditions)
    response = response_object.probabilities
    latent = response_object.latent_populations
    pairwise = _pairwise_rows(response, names)
    residual_rows = _residual_scan_rows(base)
    crlb_rows, eigen_rows = _fisher_crlb_rows(base, conditions)

    probe_rows = [
        {"initial_bus_n": photons, **{f"p_{outcome:02b}": float(value) for outcome, value in enumerate(row)}}
        for photons, row in enumerate(base.probe_response)
    ]
    nominal_log_probs = np.log(np.maximum(response, np.finfo(float).tiny))
    high_floor_response = np.stack(
        [
            _probabilities_from_latents(
                _false_positive_floor(model, 0.05), latent[idx], conditions
            )
            for idx, model in enumerate(models.values())
        ]
    )
    drift_rows: list[dict[str, Any]] = []
    profile_rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(seed)
    for floor_shift in (0.0, 0.005, 0.01, 0.02, 0.03):
        for row2_shift in (0.0, 0.05, 0.10):
            actual_responses = np.stack(
                [
                    _probabilities_from_latents(
                        _row2_confusion_shift(_false_positive_floor(model, floor_shift), row2_shift),
                        latent[idx],
                        conditions,
                    )
                    for idx, model in enumerate(models.values())
                ]
            )
            correct = np.zeros(len(names), dtype=int)
            profiled_correct = np.zeros(len(names), dtype=int)
            profiled_floor_errors: list[np.ndarray] = []
            for true_index in range(len(names)):
                scores = np.zeros((repetitions, len(names)), dtype=float)
                counts_by_condition = np.zeros(
                    (repetitions, len(conditions), response.shape[2]), dtype=int
                )
                for condition_index in range(len(conditions)):
                    draws = rng.multinomial(
                        drift_shots_per_condition,
                        actual_responses[true_index, condition_index],
                        size=repetitions,
                    )
                    counts_by_condition[:, condition_index] = draws
                    scores += draws @ nominal_log_probs[:, condition_index, :].T
                predicted = np.argmax(scores, axis=1)
                correct[true_index] = np.count_nonzero(predicted == true_index)
                if row2_shift == 0.0:
                    profiled_scores, floor_estimates = _profile_c01_likelihoods(
                        counts_by_condition, response, high_floor_response
                    )
                    profiled_prediction = np.argmax(profiled_scores, axis=1)
                    profiled_correct[true_index] = np.count_nonzero(profiled_prediction == true_index)
                    profiled_floor_errors.append(
                        floor_estimates[np.arange(repetitions), profiled_prediction] - floor_shift
                    )
            if row2_shift == 0.0:
                profile_rows.append(
                    {
                        "false_positive_floor_shift": floor_shift,
                        "profile_floor_min": 0.0,
                        "profile_floor_max": 0.05,
                        "profile_method": "continuous concave-likelihood bisection",
                        "profile_iterations": 35,
                        "shots_per_condition": drift_shots_per_condition,
                        "repetitions_per_hypothesis": repetitions,
                        "fixed_macro_accuracy": float(correct.mean() / repetitions),
                        "profiled_macro_accuracy": float(profiled_correct.mean() / repetitions),
                        "fixed_baseline_accuracy": float(correct[0] / repetitions),
                        "profiled_baseline_accuracy": float(profiled_correct[0] / repetitions),
                        "fixed_readout_accuracy": float(correct[1] / repetitions),
                        "profiled_readout_accuracy": float(profiled_correct[1] / repetitions),
                        "fixed_move_accuracy": float(correct[2] / repetitions),
                        "profiled_move_accuracy": float(profiled_correct[2] / repetitions),
                        "fixed_residual_accuracy": float(correct[3] / repetitions),
                        "profiled_residual_accuracy": float(profiled_correct[3] / repetitions),
                        "fixed_background_accuracy": float(correct[4] / repetitions),
                        "profiled_background_accuracy": float(profiled_correct[4] / repetitions),
                        "profiled_floor_bias": float(np.concatenate(profiled_floor_errors).mean()),
                        "profiled_floor_rmse": float(
                            np.sqrt(np.mean(np.concatenate(profiled_floor_errors) ** 2))
                        ),
                    }
                )
            drift_rows.append(
                {
                    "false_positive_floor_shift": floor_shift,
                    "row2_probe_shift": row2_shift,
                    "shots_per_condition": drift_shots_per_condition,
                    "repetitions_per_hypothesis": repetitions,
                    "macro_accuracy": float(correct.mean() / repetitions),
                    "baseline_accuracy": float(correct[0] / repetitions),
                    "readout_accuracy": float(correct[1] / repetitions),
                    "move_accuracy": float(correct[2] / repetitions),
                    "residual_accuracy": float(correct[3] / repetitions),
                    "background_accuracy": float(correct[4] / repetitions),
                }
            )

    return {
        "hypothesis_names": names,
        "condition_names": response_object.condition_names,
        "pairwise": pairwise,
        "residual_scan": residual_rows,
        "drift": drift_rows,
        "profile_mle": profile_rows,
        "crlb": crlb_rows,
        "fisher_eigenvalues": eigen_rows,
        "bus_probe": probe_rows,
        "readout_condition_count": len(conditions),
    }
