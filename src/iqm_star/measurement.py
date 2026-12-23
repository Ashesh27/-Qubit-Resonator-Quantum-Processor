"""Classical assignment confusion and readout-induced state changes.

The assignment matrix can be rectangular. Its rows are true physical levels;
its columns are reported outcomes. Physical transition matrices are square.
In a readout event, ``transitions`` happen before assignment and optional
``post_transitions`` happen after the reported outcome has been recorded.
"""

from __future__ import annotations

from collections.abc import Mapping
import math

import numpy as np
from scipy.linalg import expm


def _stochastic_matrix(matrix: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(matrix, dtype=float)
    if array.ndim != 2 or array.shape[0] != array.shape[1] or array.shape[0] < 2:
        raise ValueError(f"{name} must be a square matrix with at least two states")
    if not np.all(np.isfinite(array)) or np.any(array < 0.0) or np.any(array > 1.0):
        raise ValueError(f"{name} entries must be finite probabilities")
    if not np.allclose(array.sum(axis=1), 1.0, rtol=0.0, atol=1e-12):
        raise ValueError(f"each row of {name} must sum to one")
    return array


def validate_assignment_matrix(confusion: np.ndarray) -> np.ndarray:
    """Validate P(reported outcome | true physical level), including 3x2 readout."""
    array = np.asarray(confusion, dtype=float)
    if array.ndim != 2 or array.shape[0] < 2 or array.shape[1] < 2:
        raise ValueError("confusion must have at least two true levels and two outcomes")
    if not np.all(np.isfinite(array)) or np.any(array < 0.0) or np.any(array > 1.0):
        raise ValueError("confusion entries must be finite probabilities")
    if not np.allclose(array.sum(axis=1), 1.0, rtol=0.0, atol=1e-12):
        raise ValueError("each true-level row of confusion must sum to one")
    return array


def assignment_from_diagonal(
    fidelities: np.ndarray, off_diagonal_weights: np.ndarray
) -> np.ndarray:
    """Build a square assignment matrix from fidelities and explicit error splits.

    Each row of ``off_diagonal_weights`` specifies how that state's remaining
    assignment error is split among the other reported labels. The weights in
    the diagonal positions must be zero and each row must sum to one.
    """
    diagonal = np.asarray(fidelities, dtype=float)
    weights = np.asarray(off_diagonal_weights, dtype=float)
    if diagonal.ndim != 1 or diagonal.size < 2:
        raise ValueError("fidelities must be a one-dimensional vector of length >= 2")
    n = diagonal.size
    if weights.shape != (n, n):
        raise ValueError("off_diagonal_weights must have shape (n_levels, n_levels)")
    if not np.all(np.isfinite(diagonal)) or np.any((diagonal < 0) | (diagonal > 1)):
        raise ValueError("fidelities must be finite probabilities")
    if not np.all(np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError("off-diagonal weights must be finite and non-negative")
    if np.any(np.diag(weights) != 0.0) or not np.allclose(weights.sum(axis=1), 1.0):
        raise ValueError("off-diagonal weights need zero diagonal and rows summing to one")
    result = (1.0 - diagonal[:, None]) * weights
    np.fill_diagonal(result, diagonal)
    return validate_assignment_matrix(result)


def readout_transition_matrix(
    n_levels: int,
    transition_rates_per_us: Mapping[tuple[int, int], float],
    duration_ns: float,
) -> np.ndarray:
    """Exponentiate a continuous-time readout transition-rate model.

    A mapping entry ``(i, j): rate`` means physical transitions from level i
    to level j at ``rate`` per microsecond during the readout. The returned
    matrix is P(post-readout level | pre-readout level).
    """
    if n_levels < 2:
        raise ValueError("n_levels must be at least 2")
    if not math.isfinite(duration_ns) or duration_ns < 0:
        raise ValueError("duration_ns must be finite and non-negative")
    generator = np.zeros((n_levels, n_levels), dtype=float)
    for (source, target), rate in transition_rates_per_us.items():
        if not (0 <= source < n_levels and 0 <= target < n_levels) or source == target:
            raise ValueError("transition keys must be distinct valid level indices")
        if not math.isfinite(rate) or rate < 0:
            raise ValueError("transition rates must be finite and non-negative")
        generator[source, target] += rate
    np.fill_diagonal(generator, -generator.sum(axis=1))
    matrix = expm(generator * (duration_ns * 1e-3))
    matrix[matrix < 0.0] = 0.0
    matrix /= matrix.sum(axis=1, keepdims=True)
    return matrix


def _physical_transition_or_identity(
    transitions: np.ndarray | None, n_levels: int, name: str
) -> np.ndarray:
    if transitions is None:
        return np.eye(n_levels)
    physical = _stochastic_matrix(transitions, name)
    if physical.shape != (n_levels, n_levels):
        raise ValueError(f"{name} must have shape ({n_levels}, {n_levels})")
    return physical


def readout_joint_probabilities(
    confusion: np.ndarray,
    pre_transitions: np.ndarray | None = None,
    post_transitions: np.ndarray | None = None,
) -> np.ndarray:
    """Return P(reported label, final physical state | initial physical state).

    The result has shape ``(n_initial_levels, n_outcomes, n_final_levels)``.
    ``pre_transitions`` act before assignment; ``post_transitions`` act after the
    label is recorded. This preserves post-readout MIST for the next cycle.
    """
    assignment = validate_assignment_matrix(confusion)
    n_levels = assignment.shape[0]
    pre = _physical_transition_or_identity(pre_transitions, n_levels, "pre_transitions")
    post = _physical_transition_or_identity(post_transitions, n_levels, "post_transitions")
    return np.einsum("ij,jy,jk->iyk", pre, assignment, post, optimize=True)


def readout_probabilities(
    confusion: np.ndarray,
    pre_transitions: np.ndarray | None = None,
    post_transitions: np.ndarray | None = None,
) -> np.ndarray:
    """Return P(reported outcome | initial level), marginalizing final state."""
    return readout_joint_probabilities(confusion, pre_transitions, post_transitions).sum(axis=2)


def _sample_rows(
    matrix: np.ndarray, row_indices: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Vectorized categorical draws from one selected matrix row per shot."""
    cdf = np.cumsum(matrix, axis=1)
    cdf[:, -1] = 1.0
    uniforms = rng.random(row_indices.size)
    return (uniforms[:, None] >= cdf[row_indices]).sum(axis=1)


def sample_readout(
    true_levels: np.ndarray,
    confusion: np.ndarray,
    rng: np.random.Generator,
    pre_transitions: np.ndarray | None = None,
    post_transitions: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample (final physical levels, reported outcomes) for many shots.

    ``pre_transitions`` are sampled before assignment and ``post_transitions``
    after it. CDF sampling is vectorized over shots for large Monte Carlo runs.
    """
    assignment = validate_assignment_matrix(confusion)
    n_levels = assignment.shape[0]
    pre = _physical_transition_or_identity(pre_transitions, n_levels, "pre_transitions")
    post = _physical_transition_or_identity(post_transitions, n_levels, "post_transitions")
    raw_levels = np.asarray(true_levels)
    if raw_levels.ndim != 1 or not np.issubdtype(raw_levels.dtype, np.number):
        raise ValueError("true_levels must be a one-dimensional numeric array")
    if not np.all(np.isfinite(raw_levels)) or np.any(raw_levels != np.floor(raw_levels)):
        raise ValueError("true_levels must contain finite integer levels")
    levels = raw_levels.astype(int)
    if np.any((levels < 0) | (levels >= n_levels)):
        raise ValueError("true_levels contain an out-of-range level")
    pre_levels = _sample_rows(pre, levels, rng)
    reported = _sample_rows(assignment, pre_levels, rng)
    final_levels = _sample_rows(post, pre_levels, rng)
    return final_levels, reported
