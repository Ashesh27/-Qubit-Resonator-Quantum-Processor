"""Two-transmon resonator probe using sequential open-system MOVE pulses."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import qutip as qt

from .channels import resonator_collapse_operators, thermal_populations, transmon_collapse_operators
from .measurement import validate_assignment_matrix
from .move import MoveParameters


def _embedded_move_hamiltonian(
    move: MoveParameters, target: int, qdim: int, rdim: int
) -> qt.Qobj:
    identity_q, identity_r = qt.qeye(qdim), qt.qeye(rdim)
    if target == 0:
        b = qt.tensor(qt.destroy(qdim), identity_r, identity_q)
    else:
        b = qt.tensor(identity_q, identity_r, qt.destroy(qdim))
    a = qt.tensor(identity_q, qt.destroy(rdim), identity_q)
    number_q = b.dag() * b
    return (
        2.0 * math.pi * move.detuning_mhz * number_q
        + math.pi * move.alpha_q_mhz * (b.dag() * b.dag() * b * b)
        + 2.0 * math.pi * move.coupling_mhz * (b * a.dag() + b.dag() * a)
    )


def bus_probe_response_matrix(
    *,
    move: MoveParameters,
    probe_assignment: np.ndarray,
    resonator_t1_us: float,
    resonator_frequency_ghz: float,
    temperature_mk: float,
    probe_transition_t1_us: Sequence[float] | None = None,
    probe_frequency_ghz: float | None = None,
) -> np.ndarray:
    """Calculate P(y_A y_B | n) for two sequential MOVE probes.

    Probe order is Q_A then Q_B. Each starts in |0>, interacts with the same
    resonator for one square MOVE duration, and is finally measured with the
    same assignment matrix. Output columns are ordered ``00, 01, 10, 11``.
    Thermal resonator and transmon relaxation act during both pulses. The
    probe measurement backaction on the bus is intentionally outside this
    response calculation; this matrix describes one terminal two-probe shot.
    """
    assignment = validate_assignment_matrix(probe_assignment)
    qdim, rdim = move.n_transmon, move.n_resonator
    if assignment.shape != (qdim, 2):
        raise ValueError("probe_assignment must have one row per transmon level and two outcomes")
    if probe_transition_t1_us is not None:
        probe_t1 = tuple(float(value) for value in probe_transition_t1_us)
        if len(probe_t1) != qdim - 1 or any(not math.isfinite(value) or value <= 0 for value in probe_t1):
            raise ValueError("probe_transition_t1_us must contain one positive T1 per adjacent level")
    else:
        probe_t1 = None
    if not math.isfinite(resonator_t1_us) or resonator_t1_us <= 0:
        raise ValueError("resonator_t1_us must be finite and positive")
    if not math.isfinite(resonator_frequency_ghz) or resonator_frequency_ghz <= 0:
        raise ValueError("resonator_frequency_ghz must be finite and positive")
    if not math.isfinite(temperature_mk) or temperature_mk < 0:
        raise ValueError("temperature_mk must be finite and non-negative")
    if probe_frequency_ghz is None:
        probe_frequency_ghz = resonator_frequency_ghz + move.detuning_mhz * 1e-3
    if not math.isfinite(probe_frequency_ghz) or probe_frequency_ghz <= 0:
        raise ValueError("probe_frequency_ghz must be finite and positive")

    identity_q, identity_r = qt.qeye(qdim), qt.qeye(rdim)
    h_a = _embedded_move_hamiltonian(move, 0, qdim, rdim)
    h_b = _embedded_move_hamiltonian(move, 1, qdim, rdim)
    c_ops: list[qt.Qobj] = []
    for c_op in resonator_collapse_operators(
        rdim, resonator_t1_us, resonator_frequency_ghz, temperature_mk
    ):
        c_ops.append(qt.tensor(identity_q, c_op, identity_q))
    if probe_t1 is not None:
        q_ops = transmon_collapse_operators(
            qdim,
            probe_t1,
            probe_frequency_ghz,
            temperature_mk,
            alpha_q_mhz=move.alpha_q_mhz,
        )
        c_ops.extend(qt.tensor(c_op, identity_r, identity_q) for c_op in q_ops)
        c_ops.extend(qt.tensor(identity_q, identity_r, c_op) for c_op in q_ops)

    response = np.zeros((rdim, 4), dtype=float)
    pulse_times = [0.0, move.duration_us]
    probe_populations = thermal_populations(
        qdim, probe_frequency_ghz, temperature_mk, alpha_q_mhz=move.alpha_q_mhz
    )
    probe_rho = qt.Qobj(np.diag(probe_populations), dims=[[qdim], [qdim]])
    for photons in range(rdim):
        bus_rho = qt.ket2dm(qt.basis(rdim, photons))
        rho = qt.tensor(probe_rho, bus_rho, probe_rho)
        for hamiltonian in (h_a, h_b):
            solved = qt.mesolve(
                hamiltonian,
                rho,
                pulse_times,
                c_ops=c_ops,
                options={"atol": 1e-11, "rtol": 1e-9},
            )
            rho = solved.states[-1]
        q_pair = rho.ptrace([0, 2])
        physical = np.maximum(np.real(np.diag(q_pair.full())).reshape(qdim, qdim), 0.0)
        reported = np.einsum("ij,ia,jb->ab", physical, assignment, assignment, optimize=True)
        row = reported.reshape(4)
        response[photons] = row / row.sum()
    return response
