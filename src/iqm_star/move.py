"""Square-pulse Jaynes--Cummings model for the star's MOVE operation.

Subsystem order is ``(transmon, resonator)``. Frequencies and durations in
``MoveParameters`` are in MHz and ns; the Hamiltonian passed to QuTiP is in
rad/us, with hbar = 1. The rotating-wave model conserves total excitation.

This module models coherent, photon-conditioned JC transfer. It does not add
direct pulse-induced |e> -> |f> leakage: that process changes excitation by
one and is unreachable from |e,0> in this Hamiltonian. Any such process must
be a separately specified phenomenological channel or come from a richer
Hamiltonian supported by measured pulse parameters. The square pulse, RWA,
nominal parameters, and absence of dissipation are modeling assumptions; the
default values reproduce the NB01 benchmark and are not calibrated hardware
parameters.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import qutip as qt


@dataclass(frozen=True)
class MoveParameters:
    """Parameters for a constant-amplitude MOVE pulse.

    ``alpha_q_mhz`` and the pulse parameters use the NB01 nominal values.
    ``g`` is calibrated as in NB01: g_MHz = angle_scale / (4 t_us), so an
    ideal |e,0> <-> |g,1> swap has unit transfer at zero detuning.
    ``n_transmon`` and ``n_resonator`` are Hilbert-space dimensions.
    """

    move_ns: float = 80.0
    alpha_q_mhz: float = -187.0
    detuning_mhz: float = 0.0
    angle_scale: float = 1.0
    n_transmon: int = 3
    n_resonator: int = 4

    def __post_init__(self) -> None:
        for name in ("move_ns", "alpha_q_mhz", "detuning_mhz", "angle_scale"):
            value = getattr(self, name)
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if self.move_ns <= 0:
            raise ValueError("move_ns must be positive")
        if self.angle_scale < 0:
            raise ValueError("angle_scale must be non-negative")
        if self.n_transmon < 3:
            raise ValueError("n_transmon must be at least 3 to include |f>")
        if self.n_resonator < 3:
            raise ValueError("n_resonator must be at least 3 to include |2>")

    @property
    def duration_us(self) -> float:
        return self.move_ns * 1e-3

    @property
    def coupling_mhz(self) -> float:
        return self.angle_scale / (4.0 * self.duration_us)


def _number_operators(params: MoveParameters) -> tuple[qt.Qobj, qt.Qobj]:
    transmon = qt.tensor(qt.num(params.n_transmon), qt.qeye(params.n_resonator))
    resonator = qt.tensor(qt.qeye(params.n_transmon), qt.num(params.n_resonator))
    return transmon, resonator


def excitation_number_operator(params: MoveParameters) -> qt.Qobj:
    """Return n_transmon + n_resonator in the module's subsystem ordering."""
    transmon_n, resonator_n = _number_operators(params)
    return transmon_n + resonator_n


def move_hamiltonian(params: MoveParameters) -> qt.Qobj:
    """Return the rotating-frame, RWA JC Hamiltonian in rad/us."""
    b = qt.tensor(qt.destroy(params.n_transmon), qt.qeye(params.n_resonator))
    a = qt.tensor(qt.qeye(params.n_transmon), qt.destroy(params.n_resonator))
    n_q = b.dag() * b
    return (
        2.0 * math.pi * params.detuning_mhz * n_q
        + math.pi * params.alpha_q_mhz * (b.dag() * b.dag() * b * b)
        + 2.0 * math.pi * params.coupling_mhz * (b * a.dag() + b.dag() * a)
    )


def move_propagator(params: MoveParameters) -> qt.Qobj:
    """Return the square-pulse unitary ``exp(-i H t)`` for MOVE."""
    return (-1j * move_hamiltonian(params) * params.duration_us).expm()


def evolve_move(initial: tuple[int, int], params: MoveParameters) -> qt.Qobj:
    """Evolve basis state ``|q, n>`` through the square MOVE pulse.

    Returns a normalized ket. Levels outside the configured truncation raise
    ``ValueError`` rather than silently changing the requested initial state.
    """
    q_level, r_level = initial
    if not (0 <= q_level < params.n_transmon):
        raise ValueError(f"transmon level {q_level} is outside the configured truncation")
    if not (0 <= r_level < params.n_resonator):
        raise ValueError(f"resonator level {r_level} is outside the configured truncation")
    psi0 = qt.tensor(qt.basis(params.n_transmon, q_level), qt.basis(params.n_resonator, r_level))
    return move_propagator(params) * psi0


def transition_probabilities(
    initial: tuple[int, int], params: MoveParameters
) -> dict[tuple[int, int], float]:
    """Return basis-state probabilities after MOVE, keyed by ``(q_level,n)``."""
    final = evolve_move(initial, params)
    probabilities: dict[tuple[int, int], float] = {}
    for q_level in range(params.n_transmon):
        for r_level in range(params.n_resonator):
            state = qt.tensor(
                qt.basis(params.n_transmon, q_level),
                qt.basis(params.n_resonator, r_level),
            )
            probabilities[(q_level, r_level)] = float(abs(state.overlap(final)) ** 2)
    return probabilities
