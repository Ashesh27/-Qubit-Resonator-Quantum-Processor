"""Thermal relaxation and pure-dephasing collapse operators.

Times are in microseconds, frequencies in GHz, and temperature in mK. The
transmon T1 inputs are measured adjacent-level population equilibration times;
T21 must be supplied explicitly because the paper does not report it. The
resonator T1 is the excess-photon decay time (kappa = 1/T1). A supplied T2 is
interpreted at that same bath temperature. During temperature sweeps, use an
explicit ``gamma_phi_01_per_us`` if pure dephasing, rather than total T2, is
the quantity intended to remain fixed.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import qutip as qt


_H = 6.62607015e-34
_K_B = 1.380649e-23


def _validate_bath(frequency_ghz: float, temperature_mk: float) -> None:
    if not math.isfinite(frequency_ghz) or frequency_ghz <= 0:
        raise ValueError("frequency_ghz must be finite and positive")
    if not math.isfinite(temperature_mk) or temperature_mk < 0:
        raise ValueError("temperature_mk must be finite and non-negative")


def _boltzmann_ratio(frequency_ghz: float, temperature_mk: float) -> float:
    _validate_bath(frequency_ghz, temperature_mk)
    if temperature_mk == 0:
        return 0.0
    x = _H * frequency_ghz * 1e9 / (_K_B * temperature_mk * 1e-3)
    return 0.0 if x > 700.0 else math.exp(-x)


def thermal_occupation(frequency_ghz: float, temperature_mk: float) -> float:
    """Return Bose occupation nbar at a mode frequency and bath temperature."""
    _validate_bath(frequency_ghz, temperature_mk)
    if temperature_mk == 0:
        return 0.0
    x = _H * frequency_ghz * 1e9 / (_K_B * temperature_mk * 1e-3)
    return 0.0 if x > 700.0 else 1.0 / math.expm1(x)


def thermal_populations(
    n_levels: int,
    frequency_ghz: float,
    temperature_mk: float,
    alpha_q_mhz: float = 0.0,
) -> np.ndarray:
    """Boltzmann populations for a truncated weakly anharmonic ladder."""
    _validate_bath(frequency_ghz, temperature_mk)
    if n_levels < 1:
        raise ValueError("n_levels must be positive")
    if not math.isfinite(alpha_q_mhz):
        raise ValueError("alpha_q_mhz must be finite")
    transitions_ghz = frequency_ghz + alpha_q_mhz * 1e-3 * np.arange(n_levels - 1)
    if np.any(transitions_ghz <= 0):
        raise ValueError("all adjacent transition frequencies must be positive")
    if temperature_mk == 0:
        p = np.zeros(n_levels, dtype=float)
        p[0] = 1.0
        return p
    energies_ghz = np.concatenate(([0.0], np.cumsum(transitions_ghz)))
    exponent = _H * energies_ghz * 1e9 / (_K_B * temperature_mk * 1e-3)
    weights = np.exp(-exponent)
    return weights / weights.sum()


def _transition_rates(
    t1_us: float, frequency_ghz: float, temperature_mk: float
) -> tuple[float, float]:
    """Return (down, up) rates with sum 1/T1 and detailed-balance ratio."""
    if not math.isfinite(t1_us) or t1_us <= 0:
        raise ValueError("each T1 must be finite and positive")
    ratio = _boltzmann_ratio(frequency_ghz, temperature_mk)
    total = 1.0 / t1_us
    return total / (1.0 + ratio), total * ratio / (1.0 + ratio)


def _pure_dephasing_rate(t2_us: float, outgoing_rate_sum: float) -> float:
    if not math.isfinite(t2_us) or t2_us <= 0:
        raise ValueError("T2 must be finite and positive")
    rate = 1.0 / t2_us - 0.5 * outgoing_rate_sum
    # Published T1/T2 values are rounded. Permit a 0.2% negative residual,
    # then set pure dephasing to zero; larger contradictions are rejected.
    tolerance = 2e-3 * max(1.0 / t2_us, 0.5 * outgoing_rate_sum)
    if rate < -tolerance:
        raise ValueError("T2 is longer than the relaxation-only coherence limit")
    return max(0.0, rate)


def _resolve_pure_dephasing_rate(
    t2_01_us: float | None, gamma_phi_01_per_us: float | None, outgoing_rate_sum: float
) -> float | None:
    if t2_01_us is not None and gamma_phi_01_per_us is not None:
        raise ValueError("pass either t2_01_us or gamma_phi_01_per_us, not both")
    if gamma_phi_01_per_us is not None:
        if not math.isfinite(gamma_phi_01_per_us) or gamma_phi_01_per_us < 0:
            raise ValueError("gamma_phi_01_per_us must be finite and non-negative")
        return gamma_phi_01_per_us
    if t2_01_us is not None:
        return _pure_dephasing_rate(t2_01_us, outgoing_rate_sum)
    return None


def transmon_collapse_operators(
    n_levels: int,
    transition_t1_us: Sequence[float],
    frequency_ghz: float,
    temperature_mk: float,
    *,
    alpha_q_mhz: float = 0.0,
    t2_01_us: float | None = None,
    gamma_phi_01_per_us: float | None = None,
) -> list[qt.Qobj]:
    """Build adjacent-level thermal jumps and optional 0-1 pure dephasing.

    ``transition_t1_us[k-1]`` is the measured population equilibration time
    for ``|k> <-> |k-1>``. At nonzero temperature, rates sum to 1/T1 and obey
    detailed balance. The number-operator dephasing model gives a pure
    0-1-coherence rate; higher coherences scale with squared level separation.
    """
    _validate_bath(frequency_ghz, temperature_mk)
    if n_levels < 2:
        raise ValueError("n_levels must be at least 2")
    if not math.isfinite(alpha_q_mhz):
        raise ValueError("alpha_q_mhz must be finite")
    if len(transition_t1_us) != n_levels - 1:
        raise ValueError("transition_t1_us must contain one T1 for every adjacent pair")
    transition_freqs = frequency_ghz + alpha_q_mhz * 1e-3 * np.arange(n_levels - 1)
    if np.any(transition_freqs <= 0):
        raise ValueError("all adjacent transition frequencies must be positive")

    c_ops: list[qt.Qobj] = []
    rates: list[tuple[float, float]] = []
    for level, (t1_us, f_ghz) in enumerate(zip(transition_t1_us, transition_freqs), start=1):
        down, up = _transition_rates(float(t1_us), float(f_ghz), temperature_mk)
        rates.append((down, up))
        down_op = qt.basis(n_levels, level - 1) * qt.basis(n_levels, level).dag()
        up_op = down_op.dag()
        if down > 0:
            c_ops.append(math.sqrt(down) * down_op)
        if up > 0:
            c_ops.append(math.sqrt(up) * up_op)

    gamma_phi = None
    if t2_01_us is not None or gamma_phi_01_per_us is not None:
        # |0>-|1> loses coherence through 0<->1 jumps and through thermal
        # excitation from |1> to |2>, when that level is represented.
        outgoing_01 = sum(rates[0]) + (rates[1][1] if n_levels > 2 else 0.0)
        gamma_phi = _resolve_pure_dephasing_rate(t2_01_us, gamma_phi_01_per_us, outgoing_01)
    if gamma_phi is not None and gamma_phi > 0:
        c_ops.append(math.sqrt(2.0 * gamma_phi) * qt.num(n_levels))
    return c_ops


def resonator_collapse_operators(
    n_levels: int,
    t1_us: float,
    frequency_ghz: float,
    temperature_mk: float,
    *,
    t2_01_us: float | None = None,
    gamma_phi_01_per_us: float | None = None,
) -> list[qt.Qobj]:
    """Build a thermal bosonic bath and optional number-noise dephasing."""
    _validate_bath(frequency_ghz, temperature_mk)
    if n_levels < 2:
        raise ValueError("n_levels must be at least 2")
    if not math.isfinite(t1_us) or t1_us <= 0:
        raise ValueError("t1_us must be finite and positive")
    nbar = thermal_occupation(frequency_ghz, temperature_mk)
    kappa = 1.0 / t1_us
    a = qt.destroy(n_levels)
    c_ops: list[qt.Qobj] = [math.sqrt(kappa * (nbar + 1.0)) * a]
    if nbar > 0:
        c_ops.append(math.sqrt(kappa * nbar) * a.dag())
    if n_levels == 2:
        outgoing_01 = kappa * (2.0 * nbar + 1.0)
    else:
        # |0> -> |1> has rate kappa*nbar. From |1>, downward decay has
        # kappa*(nbar+1) and |1> -> |2> has 2*kappa*nbar.
        outgoing_01 = kappa * (4.0 * nbar + 1.0)
    gamma_phi = _resolve_pure_dephasing_rate(t2_01_us, gamma_phi_01_per_us, outgoing_01)
    if gamma_phi is not None and gamma_phi > 0:
        c_ops.append(math.sqrt(2.0 * gamma_phi) * qt.num(n_levels))
    return c_ops
