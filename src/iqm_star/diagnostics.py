"""Small open-system model for MOVE, readout and resonator-probe diagnostics.

The model resolves one qutrit/qudit and the shared bus. A bus-probe response
matrix is supplied by a pulse-level probe model or an explicitly labeled
scenario. Direct |e> -> |f> MOVE leakage is a continuous Lindblad jump during
the square pulse. Readout cycles can include finite transmon T1/T21 decay.
"""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping, Sequence
from functools import lru_cache
import math

import numpy as np
import qutip as qt

from .channels import resonator_collapse_operators, transmon_collapse_operators
from .measurement import validate_assignment_matrix
from .move import MoveParameters, move_hamiltonian, move_propagator


@dataclass(frozen=True)
class DiagnosticCondition:
    """One controlled sequence condition for a diagnostic trial."""

    name: str
    initial_q_level: int = 1
    initial_photons: int = 0
    wait_ns: float = 0.0
    apply_move: bool = True
    n_readouts: int = 1
    move_repeats: int = 1
    readout_cycle_ns: float = 0.0
    probe_bus: bool = True
    q_level_after_wait: int | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("condition name must not be empty")
        if not isinstance(self.initial_q_level, int) or self.initial_q_level < 0:
            raise ValueError("initial_q_level must be a non-negative integer")
        if not isinstance(self.initial_photons, int) or self.initial_photons < 0:
            raise ValueError("initial_photons must be a non-negative integer")
        if not math.isfinite(self.wait_ns) or self.wait_ns < 0:
            raise ValueError("wait_ns must be finite and non-negative")
        if not isinstance(self.n_readouts, int) or self.n_readouts < 1:
            raise ValueError("n_readouts must be a positive integer")
        if not isinstance(self.move_repeats, int) or self.move_repeats < 1:
            raise ValueError("move_repeats must be a positive integer")
        if not math.isfinite(self.readout_cycle_ns) or self.readout_cycle_ns < 0:
            raise ValueError("readout_cycle_ns must be finite and non-negative")
        if not isinstance(self.probe_bus, bool):
            raise ValueError("probe_bus must be a boolean")
        if self.q_level_after_wait is not None and (
            not isinstance(self.q_level_after_wait, int) or self.q_level_after_wait < 0
        ):
            raise ValueError("q_level_after_wait must be a non-negative integer or None")


@dataclass(frozen=True)
class DiagnosticModel:
    """Model and observation matrices for one mechanism hypothesis.

    ``qubit_assignment`` maps final physical transmon levels to reported
    outcomes. ``probe_response`` maps bus Fock number to probe outcomes and
    must be calibrated or explicitly marked as a scenario by its caller.
    ``readout_pre_transitions`` occur before assignment; ``readout_post_transitions``
    affect the physical state after the current label is recorded. The MOVE
    leakage probability is defined so a stationary |e> would leak by that
    amount during one pulse. ``residual_photon_probability`` mixes |0> and |1>
    for an otherwise unseeded vacuum start.
    """

    move: MoveParameters
    qubit_assignment: np.ndarray
    probe_response: np.ndarray
    t1_res_us: float = 5.4
    resonator_frequency_ghz: float = 4.22
    temperature_mk: float = 0.0
    readout_pre_transitions: np.ndarray | None = None
    readout_post_transitions: np.ndarray | None = None
    pulse_e_to_f_probability: float = 0.0
    idle_e_to_f_rate_per_us: float = 0.0
    residual_photon_probability: float = 0.0
    qubit_transition_t1_us: tuple[float, ...] | None = None
    qubit_frequency_ghz: float | None = None
    qubit_t2_01_us: float | None = None
    qubit_gamma_phi_01_per_us: float | None = None

    def __post_init__(self) -> None:
        assignment = validate_assignment_matrix(self.qubit_assignment).copy()
        probe = validate_assignment_matrix(self.probe_response).copy()
        if assignment.shape[0] != self.move.n_transmon:
            raise ValueError("qubit_assignment rows must match move.n_transmon")
        if probe.shape[0] != self.move.n_resonator:
            raise ValueError("probe_response rows must match move.n_resonator")
        if not math.isfinite(self.t1_res_us) or self.t1_res_us <= 0:
            raise ValueError("t1_res_us must be finite and positive")
        if not math.isfinite(self.resonator_frequency_ghz) or self.resonator_frequency_ghz <= 0:
            raise ValueError("resonator_frequency_ghz must be finite and positive")
        if not math.isfinite(self.temperature_mk) or self.temperature_mk < 0:
            raise ValueError("temperature_mk must be finite and non-negative")
        if not math.isfinite(self.pulse_e_to_f_probability) or not (
            0.0 <= self.pulse_e_to_f_probability <= 1.0
        ):
            raise ValueError("pulse_e_to_f_probability must be in [0, 1]")
        if not math.isfinite(self.idle_e_to_f_rate_per_us) or self.idle_e_to_f_rate_per_us < 0:
            raise ValueError("idle_e_to_f_rate_per_us must be finite and non-negative")
        if self.idle_e_to_f_rate_per_us > 0 and self.move.n_transmon < 3:
            raise ValueError("idle e-to-f leakage requires at least three transmon levels")
        if not math.isfinite(self.residual_photon_probability) or not (
            0.0 <= self.residual_photon_probability <= 1.0
        ):
            raise ValueError("residual_photon_probability must be in [0, 1]")
        if self.qubit_transition_t1_us is not None:
            q_t1 = tuple(float(t1) for t1 in self.qubit_transition_t1_us)
            if len(q_t1) != self.move.n_transmon - 1 or any(
                not math.isfinite(t1) or t1 <= 0 for t1 in q_t1
            ):
                raise ValueError("qubit_transition_t1_us must give a positive T1 for every adjacent pair")
            object.__setattr__(self, "qubit_transition_t1_us", q_t1)
        elif self.qubit_t2_01_us is not None or self.qubit_gamma_phi_01_per_us is not None:
            raise ValueError("qubit T2/dephasing requires qubit_transition_t1_us")
        if self.qubit_frequency_ghz is not None and (
            not math.isfinite(self.qubit_frequency_ghz) or self.qubit_frequency_ghz <= 0
        ):
            raise ValueError("qubit_frequency_ghz must be finite and positive")
        pre = self._transition_or_identity(self.readout_pre_transitions, assignment.shape[0])
        post = self._transition_or_identity(self.readout_post_transitions, assignment.shape[0])
        object.__setattr__(self, "qubit_assignment", assignment)
        object.__setattr__(self, "probe_response", probe)
        object.__setattr__(self, "readout_pre_transitions", pre)
        object.__setattr__(self, "readout_post_transitions", post)

    @staticmethod
    def _transition_or_identity(matrix: np.ndarray | None, n_levels: int) -> np.ndarray:
        if matrix is None:
            return np.eye(n_levels)
        value = np.asarray(matrix, dtype=float)
        if value.shape != (n_levels, n_levels):
            raise ValueError("readout transition matrices must be square and match qubit levels")
        # Reuse measurement.py's row-stochastic check through a one-outcome
        # assignment would be invalid; validate the physical matrix directly.
        if not np.all(np.isfinite(value)) or np.any(value < 0) or np.any(value > 1):
            raise ValueError("readout transition matrices must contain probabilities")
        if not np.allclose(value.sum(axis=1), 1.0, rtol=0.0, atol=1e-12):
            raise ValueError("readout transition matrix rows must sum to one")
        return value.copy()


@dataclass(frozen=True)
class DiagnosticResult:
    """Latent qutrit-bus populations and measurable readout/probe outcomes."""

    true_q_resonator: np.ndarray
    post_readout_q_resonator: np.ndarray
    observation_probabilities: np.ndarray


@dataclass(frozen=True)
class DiagnosticResponseMatrix:
    """Predicted observation distributions indexed by hypothesis and condition."""

    hypothesis_names: tuple[str, ...]
    condition_names: tuple[str, ...]
    probabilities: np.ndarray
    latent_populations: np.ndarray
    observation_shape: tuple[int, int]


def _evolve_move_pulse(rho: qt.Qobj, model: DiagnosticModel) -> qt.Qobj:
    """Evolve one MOVE pulse with relaxation and pulse-induced e-to-f loss."""
    params = model.move
    qdim, rdim = params.n_transmon, params.n_resonator
    e_to_f = qt.basis(qdim, 2) * qt.basis(qdim, 1).dag()
    probability = model.pulse_e_to_f_probability
    if probability == 1.0:
        # Singular-rate endpoint: the e->f jump occurs at pulse entry.
        identity_q = qt.qeye(qdim)
        e_projector = qt.basis(qdim, 1) * qt.basis(qdim, 1).dag()
        k0_q = identity_q - e_projector
        k1_q = e_to_f
        k0 = qt.tensor(k0_q, qt.qeye(rdim))
        k1 = qt.tensor(k1_q, qt.qeye(rdim))
        rho = k0 * rho * k0.dag() + k1 * rho * k1.dag()

    c_ops = [
        qt.tensor(qt.qeye(qdim), c_op)
        for c_op in resonator_collapse_operators(
            rdim,
            model.t1_res_us,
            model.resonator_frequency_ghz,
            model.temperature_mk,
        )
    ]
    c_ops.extend(qt.tensor(c_op, qt.qeye(rdim)) for c_op in _qubit_collapse_operators(model))
    if 0.0 < probability < 1.0:
        rate_per_us = -math.log1p(-probability) / params.duration_us
        c_ops.append(math.sqrt(rate_per_us) * qt.tensor(e_to_f, qt.qeye(rdim)))
    if not c_ops:
        unitary = move_propagator(params)
        return unitary * rho * unitary.dag()
    solved = qt.mesolve(
        move_hamiltonian(params),
        rho,
        [0.0, params.duration_us],
        c_ops=c_ops,
        options={"atol": 1e-11, "rtol": 1e-9},
    )
    return solved.states[-1]


def _qubit_collapse_operators(model: DiagnosticModel) -> list[qt.Qobj]:
    qdim = model.move.n_transmon
    c_ops: list[qt.Qobj] = []
    if model.qubit_transition_t1_us is not None:
        q_frequency = model.qubit_frequency_ghz
        if q_frequency is None:
            q_frequency = model.resonator_frequency_ghz + model.move.detuning_mhz * 1e-3
        c_ops.extend(
            transmon_collapse_operators(
                qdim,
                model.qubit_transition_t1_us,
                q_frequency,
                model.temperature_mk,
                alpha_q_mhz=model.move.alpha_q_mhz,
                t2_01_us=model.qubit_t2_01_us,
                gamma_phi_01_per_us=model.qubit_gamma_phi_01_per_us,
            )
        )
    if model.idle_e_to_f_rate_per_us > 0:
        e_to_f = qt.basis(qdim, 2) * qt.basis(qdim, 1).dag()
        c_ops.append(math.sqrt(model.idle_e_to_f_rate_per_us) * e_to_f)
    return c_ops


@lru_cache(maxsize=128)
def _cached_qubit_population_transition_matrix(
    qdim: int,
    transition_t1_us: tuple[float, ...] | None,
    q_frequency_ghz: float | None,
    temperature_mk: float,
    alpha_q_mhz: float,
    t2_01_us: float | None,
    gamma_phi_01_per_us: float | None,
    idle_e_to_f_rate_per_us: float,
    duration_ns: float,
) -> np.ndarray:
    """Cached population propagator; dynamics do not depend on assignment matrices."""
    if duration_ns == 0.0:
        return np.eye(qdim)
    c_ops: list[qt.Qobj] = []
    if transition_t1_us is not None:
        if q_frequency_ghz is None:
            raise ValueError("q_frequency_ghz is required when T1 values are supplied")
        c_ops.extend(
            transmon_collapse_operators(
                qdim,
                transition_t1_us,
                q_frequency_ghz,
                temperature_mk,
                alpha_q_mhz=alpha_q_mhz,
                t2_01_us=t2_01_us,
                gamma_phi_01_per_us=gamma_phi_01_per_us,
            )
        )
    if idle_e_to_f_rate_per_us > 0:
        e_to_f = qt.basis(qdim, 2) * qt.basis(qdim, 1).dag()
        c_ops.append(math.sqrt(idle_e_to_f_rate_per_us) * e_to_f)
    if not c_ops:
        return np.eye(qdim)
    h0 = 0 * qt.qeye(qdim)
    duration_us = duration_ns * 1e-3
    transition = np.zeros((qdim, qdim), dtype=float)
    for initial_level in range(qdim):
        rho0 = qt.ket2dm(qt.basis(qdim, initial_level))
        solved = qt.mesolve(
            h0,
            rho0,
            [0.0, duration_us],
            c_ops=c_ops,
            options={"atol": 1e-11, "rtol": 1e-9},
        )
        transition[initial_level] = np.maximum(np.real(np.diag(solved.states[-1].full())), 0.0)
    transition /= transition.sum(axis=1, keepdims=True)
    return transition


def _qubit_population_transition_matrix(model: DiagnosticModel, duration_ns: float) -> np.ndarray:
    q_frequency = model.qubit_frequency_ghz
    if q_frequency is None and model.qubit_transition_t1_us is not None:
        q_frequency = model.resonator_frequency_ghz + model.move.detuning_mhz * 1e-3
    return _cached_qubit_population_transition_matrix(
        model.move.n_transmon,
        model.qubit_transition_t1_us,
        q_frequency,
        model.temperature_mk,
        model.move.alpha_q_mhz,
        model.qubit_t2_01_us,
        model.qubit_gamma_phi_01_per_us,
        model.idle_e_to_f_rate_per_us,
        duration_ns,
    )


@lru_cache(maxsize=128)
def _cached_resonator_population_transition_matrix(
    rdim: int,
    t1_res_us: float,
    resonator_frequency_ghz: float,
    temperature_mk: float,
    duration_ns: float,
) -> np.ndarray:
    """Cached Fock-population propagator for the readout ringdown window."""
    if duration_ns == 0.0:
        return np.eye(rdim)
    c_ops = resonator_collapse_operators(
        rdim,
        t1_res_us,
        resonator_frequency_ghz,
        temperature_mk,
    )
    h0 = 0 * qt.qeye(rdim)
    duration_us = duration_ns * 1e-3
    transition = np.zeros((rdim, rdim), dtype=float)
    for initial_level in range(rdim):
        rho0 = qt.ket2dm(qt.basis(rdim, initial_level))
        solved = qt.mesolve(
            h0,
            rho0,
            [0.0, duration_us],
            c_ops=c_ops,
            options={"atol": 1e-11, "rtol": 1e-9},
        )
        transition[initial_level] = np.maximum(np.real(np.diag(solved.states[-1].full())), 0.0)
    transition /= transition.sum(axis=1, keepdims=True)
    return transition


def _resonator_population_transition_matrix(model: DiagnosticModel, duration_ns: float) -> np.ndarray:
    """Return exact resonator Fock-population transitions during readout."""
    return _cached_resonator_population_transition_matrix(
        model.move.n_resonator,
        model.t1_res_us,
        model.resonator_frequency_ghz,
        model.temperature_mk,
        duration_ns,
    )


def _wait_on_bus(rho: qt.Qobj, model: DiagnosticModel, wait_ns: float) -> qt.Qobj:
    if wait_ns == 0.0:
        return rho
    qdim, rdim = model.move.n_transmon, model.move.n_resonator
    resonator_ops = resonator_collapse_operators(
        rdim,
        model.t1_res_us,
        model.resonator_frequency_ghz,
        model.temperature_mk,
    )
    c_ops = [qt.tensor(qt.qeye(qdim), c_op) for c_op in resonator_ops]
    c_ops.extend(qt.tensor(c_op, qt.qeye(rdim)) for c_op in _qubit_collapse_operators(model))
    h0 = 0 * qt.tensor(qt.qeye(qdim), qt.qeye(rdim))
    solved = qt.mesolve(
        h0,
        rho,
        [0.0, wait_ns * 1e-3],
        c_ops=c_ops,
        options={"atol": 1e-12, "rtol": 1e-10},
    )
    return solved.states[-1]


def simulate_condition(model: DiagnosticModel, condition: DiagnosticCondition) -> DiagnosticResult:
    """Simulate one prepared state, optional wait/MOVE, repeated RO and bus probe.

    The probe is represented by its supplied calibrated/scenario response
    matrix. Its backaction is not simulated at this stage. The observable
    tensor contains only the final reported transmon label and bus-probe
    outcome; the true post-readout state is never exposed as an observation.
    """
    params = model.move
    qdim, rdim = params.n_transmon, params.n_resonator
    if condition.initial_q_level >= qdim or condition.initial_photons >= rdim:
        raise ValueError("initial state exceeds the configured transmon/resonator cutoff")
    qket = qt.basis(qdim, condition.initial_q_level)
    if condition.initial_photons == 0 and model.residual_photon_probability > 0:
        p1 = model.residual_photon_probability
        bus_rho = (1.0 - p1) * qt.ket2dm(qt.basis(rdim, 0))
        bus_rho += p1 * qt.ket2dm(qt.basis(rdim, 1))
        rho = qt.tensor(qt.ket2dm(qket), bus_rho)
    else:
        psi0 = qt.tensor(qket, qt.basis(rdim, condition.initial_photons))
        rho = qt.ket2dm(psi0)
    rho = _wait_on_bus(rho, model, condition.wait_ns)
    if condition.q_level_after_wait is not None:
        if condition.q_level_after_wait >= qdim:
            raise ValueError("q_level_after_wait exceeds the configured transmon cutoff")
        bus_state = rho.ptrace(1)
        qket = qt.basis(qdim, condition.q_level_after_wait)
        rho = qt.tensor(qt.ket2dm(qket), bus_state)
    if condition.apply_move:
        for _ in range(condition.move_repeats):
            rho = _evolve_move_pulse(rho, model)

    true_joint = np.real(np.diag(rho.full())).reshape(qdim, rdim)
    true_joint = np.maximum(true_joint, 0.0)
    true_joint /= true_joint.sum()

    pre = model.readout_pre_transitions
    post = model.readout_post_transitions
    readout_decay = _qubit_population_transition_matrix(model, condition.readout_cycle_ns)
    bus_decay = _resonator_population_transition_matrix(model, condition.readout_cycle_ns)
    final_joint = true_joint
    for readout_index in range(condition.n_readouts):
        # One RO window precedes each assignment; MIST acts after all but the
        # last reported label and can then affect the following cycle.
        final_joint = readout_decay.T @ final_joint @ bus_decay
        final_joint = pre.T @ final_joint
        if readout_index < condition.n_readouts - 1:
            final_joint = post.T @ final_joint
    final_joint = np.maximum(final_joint, 0.0)
    final_joint /= final_joint.sum()
    observations = observation_probabilities_from_joint(model, final_joint, condition.probe_bus)
    return DiagnosticResult(true_joint, final_joint, observations)


def observation_probabilities_from_joint(
    model: DiagnosticModel, joint_populations: np.ndarray, probe_bus: bool = True
) -> np.ndarray:
    """Map latent post-readout populations to reported transmon/probe outcomes."""
    joint = np.asarray(joint_populations, dtype=float)
    qdim, rdim = model.move.n_transmon, model.move.n_resonator
    if joint.shape != (qdim, rdim) or not np.all(np.isfinite(joint)) or np.any(joint < 0):
        raise ValueError("joint_populations must be a finite non-negative q-by-resonator matrix")
    if not np.isclose(joint.sum(), 1.0, rtol=0.0, atol=1e-10):
        raise ValueError("joint_populations must sum to one")
    n_outcomes = model.qubit_assignment.shape[1]
    n_probe_outcomes = model.probe_response.shape[1]
    observations = np.zeros((n_outcomes, n_probe_outcomes), dtype=float)
    for photons in range(rdim):
        reported_q = joint[:, photons] @ model.qubit_assignment
        if probe_bus:
            observations += reported_q[:, None] * model.probe_response[photons][None, :]
        else:
            observations[:, 0] += reported_q
    observations /= observations.sum()
    return observations


def diagnostic_response_matrix(
    models: Mapping[str, DiagnosticModel], conditions: Sequence[DiagnosticCondition]
) -> DiagnosticResponseMatrix:
    """Build normalized per-hypothesis distributions for all conditions."""
    if not models or not conditions:
        raise ValueError("provide at least one mechanism model and one condition")
    hypothesis_names = tuple(models.keys())
    condition_names = tuple(condition.name for condition in conditions)
    if len(set(hypothesis_names)) != len(hypothesis_names):
        raise ValueError("hypothesis names must be unique")
    if len(set(condition_names)) != len(condition_names):
        raise ValueError("condition names must be unique")
    rows: list[list[np.ndarray]] = []
    latent_rows: list[list[np.ndarray]] = []
    observation_shape: tuple[int, int] | None = None
    for model in models.values():
        model_rows = []
        model_latent_rows = []
        for condition in conditions:
            result = simulate_condition(model, condition)
            observations = result.observation_probabilities
            model_latent_rows.append(result.post_readout_q_resonator)
            if observation_shape is None:
                observation_shape = observations.shape
            elif observations.shape != observation_shape:
                raise ValueError("all models must use matching observation tensor dimensions")
            model_rows.append(observations.ravel())
        rows.append(model_rows)
        latent_rows.append(model_latent_rows)
    return DiagnosticResponseMatrix(
        hypothesis_names,
        condition_names,
        np.asarray(rows, dtype=float),
        np.asarray(latent_rows, dtype=float),
        observation_shape,
    )


def pairwise_total_variation(probabilities: np.ndarray) -> np.ndarray:
    """Return TV distance for every hypothesis pair and condition.

    ``probabilities`` has shape ``(hypotheses, conditions, outcomes)`` and each
    hypothesis-condition distribution must be normalized.
    """
    values = np.asarray(probabilities, dtype=float)
    if values.ndim != 3 or values.shape[0] < 1 or values.shape[1] < 1 or values.shape[2] < 1:
        raise ValueError("probabilities must have shape (hypotheses, conditions, outcomes)")
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError("probabilities must be finite and non-negative")
    if not np.allclose(values.sum(axis=2), 1.0, rtol=0.0, atol=1e-10):
        raise ValueError("each hypothesis-condition distribution must sum to one")
    return 0.5 * np.abs(values[:, None, :, :] - values[None, :, :, :]).sum(axis=3)


def chernoff_information(probability_a: np.ndarray, probability_b: np.ndarray) -> float:
    """Return the Chernoff information for two categorical distributions."""
    p = np.asarray(probability_a, dtype=float)
    q = np.asarray(probability_b, dtype=float)
    if p.ndim != 1 or q.shape != p.shape or p.size < 1:
        raise ValueError("probability vectors must be one-dimensional and have equal shape")
    if not np.all(np.isfinite(p)) or not np.all(np.isfinite(q)) or np.any(p < 0) or np.any(q < 0):
        raise ValueError("probability vectors must be finite and non-negative")
    if not np.isclose(p.sum(), 1.0, rtol=0.0, atol=1e-10) or not np.isclose(
        q.sum(), 1.0, rtol=0.0, atol=1e-10
    ):
        raise ValueError("probability vectors must each sum to one")
    return joint_chernoff_information(p[None, :], q[None, :])


def joint_chernoff_information(probability_a: np.ndarray, probability_b: np.ndarray) -> float:
    """Return Chernoff information for matched independent conditions.

    Inputs have shape ``(conditions, outcomes)``. One common exponent is used
    for the product likelihood across conditions.
    """
    p = np.asarray(probability_a, dtype=float)
    q = np.asarray(probability_b, dtype=float)
    if p.ndim != 2 or q.shape != p.shape or p.shape[0] < 1 or p.shape[1] < 1:
        raise ValueError("probability arrays must have shape (conditions, outcomes)")
    if not np.all(np.isfinite(p)) or not np.all(np.isfinite(q)) or np.any(p < 0) or np.any(q < 0):
        raise ValueError("probabilities must be finite and non-negative")
    if not np.allclose(p.sum(axis=1), 1.0, rtol=0.0, atol=1e-10) or not np.allclose(
        q.sum(axis=1), 1.0, rtol=0.0, atol=1e-10
    ):
        raise ValueError("each condition's probability vector must sum to one")
    if np.allclose(p, q, rtol=0.0, atol=1e-13):
        return 0.0
    return _product_chernoff_information(p, q)


def _product_chernoff_information(probability_a: np.ndarray, probability_b: np.ndarray) -> float:
    """Chernoff information for independent, possibly different conditions."""
    # The Chernoff coefficient is convex in its exponent. A dense fixed grid
    # is stable around zero-probability bins and reproducible across scipy versions.
    # The same exponent is shared across conditions for their joint likelihood.
    exponents = np.linspace(0.001, 0.999, 999)
    condition_coefficients = np.sum(
        np.power(probability_a[None, :, :], exponents[:, None, None])
        * np.power(probability_b[None, :, :], 1.0 - exponents[:, None, None]),
        axis=2,
    )
    with np.errstate(divide="ignore"):
        log_joint_coefficients = np.log(condition_coefficients).sum(axis=1)
    minimum_log = float(np.min(log_joint_coefficients))
    if minimum_log == -math.inf:
        return math.inf
    if minimum_log >= -1e-12:
        return 0.0
    return -minimum_log


def shots_per_condition_for_error(
    probability_a: np.ndarray,
    probability_b: np.ndarray,
    target_error: float = 0.05,
) -> int | float:
    """Conservative equal-shot binary test bound across matched conditions.

    Each input has shape ``(conditions, outcomes)``. The bound uses
    ``P(error) <= 0.5 * exp(-n * C_joint)`` for ``n`` independent shots per
    condition and the joint Chernoff information ``C_joint``. Returns
    ``math.inf`` when the distributions are identical in every condition.
    """
    p = np.asarray(probability_a, dtype=float)
    q = np.asarray(probability_b, dtype=float)
    if p.ndim != 2 or q.shape != p.shape or p.shape[0] < 1 or p.shape[1] < 1:
        raise ValueError("probability arrays must have shape (conditions, outcomes)")
    if not math.isfinite(target_error) or not 0.0 < target_error < 0.5:
        raise ValueError("target_error must be finite and between 0 and 0.5")
    information = joint_chernoff_information(p, q)
    if information == 0.0:
        return math.inf
    if math.isinf(information):
        return 1
    return max(1, math.ceil(math.log(0.5 / target_error) / information))
