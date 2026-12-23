"""Two-state model for the photon-assisted CZ avoided crossing.

The supplementary analysis of arXiv:2503.10903 gives the generalized matrix
element g_(n e,(n-1) f) = sqrt(n) g_CZ. The function here uses that published
relative scaling. It does not claim a device prediction: the actual gate-point
coupling, effective detuning and time-dependent flux trajectory are not
specified numerically in the available paper text. Callers must supply those
scenario values explicitly. The calculator predicts exchange/leakage
population only; it does not calculate the conditional phase of the CZ gate.
"""

from __future__ import annotations

import math


def effective_cz_coupling_mhz(n_resonator_photons: int, g_cz_mhz: float) -> float:
    """Return sqrt(n) times the |e,1> <-> |f,0> coupling from the paper."""
    if not isinstance(n_resonator_photons, int) or n_resonator_photons < 1:
        raise ValueError("n_resonator_photons must be a positive integer")
    if not math.isfinite(g_cz_mhz) or g_cz_mhz < 0:
        raise ValueError("g_cz_mhz must be finite and non-negative")
    return math.sqrt(n_resonator_photons) * g_cz_mhz


def cz_exchange_probability(
    n_resonator_photons: int,
    g_cz_mhz: float,
    effective_detuning_mhz: float,
    duration_ns: float,
) -> float:
    """Return |e,n> -> |f,n-1> probability for a constant-pulse scenario.

    ``effective_detuning_mhz`` is (Delta_tilde - alpha_q)/(2*pi), the detuning
    used in the paper's two-state expression. Frequencies are cyclic MHz and
    duration is ns. This is a scenario calculator; it omits pulse shaping,
    additional leakage states, spectators and coupler population.

    The same exchange probability applies in reverse from ``|f,n-1>`` to
    ``|e,n>`` for this closed two-state model.
    """
    g_n_mhz = effective_cz_coupling_mhz(n_resonator_photons, g_cz_mhz)
    if not math.isfinite(effective_detuning_mhz):
        raise ValueError("effective_detuning_mhz must be finite")
    if not math.isfinite(duration_ns) or duration_ns < 0:
        raise ValueError("duration_ns must be finite and non-negative")
    if duration_ns == 0 or g_n_mhz == 0:
        return 0.0
    omega_mhz = math.sqrt(effective_detuning_mhz**2 + 4.0 * g_n_mhz**2)
    contrast = 4.0 * g_n_mhz**2 / omega_mhz**2
    phase = math.pi * omega_mhz * duration_ns * 1e-3
    return min(1.0, max(0.0, contrast * math.sin(phase) ** 2))
