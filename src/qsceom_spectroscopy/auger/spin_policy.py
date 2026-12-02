"""Solver-independent spin classification and purification policies.

The functions in this module operate only on NumPy arrays.  In particular,
they do not know how a qSCEOM matrix was measured or which reference-state
solver produced it.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

_DIP_MULTIPLICITIES = (1, 3, 5, 7, 9)
_MULTIPLICITY_LABELS = {
    1: "Singlet",
    2: "Doublet",
    3: "Triplet",
    4: "Quartet",
    5: "Quintet",
    6: "Sextet",
    7: "Septet",
    8: "Octet",
    9: "Nonet",
    10: "Decet",
}


def _target_s2(multiplicity: int) -> float:
    spin = 0.5 * (float(multiplicity) - 1.0)
    return float(spin * (spin + 1.0))


def _as_finite_vector(values: Iterable[float] | np.ndarray, *, name: str) -> np.ndarray:
    vector = np.asarray(values, dtype=float)
    if vector.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must contain only finite values")
    return vector


def _as_hermitian_matrix(
    values: np.ndarray,
    *,
    name: str,
    tolerance: float = 1.0e-10,
) -> np.ndarray:
    matrix = np.asarray(values, dtype=complex)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"{name} must be a square matrix")
    if matrix.shape[0] == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} must contain only finite values")

    antihermitian_error = float(np.max(np.abs(matrix - matrix.conjugate().T)))
    scale = max(1.0, float(np.max(np.abs(matrix))))
    if antihermitian_error > tolerance * scale:
        raise ValueError(f"{name} must be Hermitian; maximum residual is {antihermitian_error:.3e}")

    # Remove round-off-level anti-Hermitian noise before diagonalization.
    return 0.5 * (matrix + matrix.conjugate().T)


def _nearest_spin_target(
    value: float,
    allowed_multiplicities: tuple[int, ...],
) -> tuple[int, float]:
    if not allowed_multiplicities or any(
        multiplicity <= 0 for multiplicity in allowed_multiplicities
    ):
        raise ValueError("allowed_multiplicities must contain positive integers")

    multiplicity = min(
        allowed_multiplicities,
        key=lambda candidate: abs(value - _target_s2(candidate)),
    )
    return multiplicity, _target_s2(multiplicity)


def nearest_spin_target(value: float) -> tuple[int, float]:
    """Return the nearest DIP spin multiplicity and its ideal ``S(S+1)``.

    DIP states have odd multiplicities.  The supported targets are singlet
    through nonet: ``S^2 = 0, 2, 6, 12, 20``.
    """

    s2_value = float(value)
    if not np.isfinite(s2_value):
        raise ValueError("S^2 value must be finite")

    return _nearest_spin_target(s2_value, _DIP_MULTIPLICITIES)


def spin_labels_from_s2(
    values: Iterable[float] | np.ndarray,
    *,
    allowed_multiplicities: tuple[int, ...] = _DIP_MULTIPLICITIES,
) -> tuple[tuple[str, ...], tuple[int, ...]]:
    """Classify ``S^2`` values using their nearest allowed spin targets."""

    s2_values = _as_finite_vector(values, name="S^2 values")
    multiplicities = tuple(
        _nearest_spin_target(float(value), allowed_multiplicities)[0] for value in s2_values
    )
    labels = tuple(
        _MULTIPLICITY_LABELS.get(multiplicity, f"{multiplicity}-plet")
        for multiplicity in multiplicities
    )
    return labels, multiplicities


def spin_expectations(s2_matrix: np.ndarray, eigenvectors: np.ndarray) -> np.ndarray:
    """Evaluate ``<psi_n|S^2|psi_n>`` for eigenvectors stored by column."""

    s2_hermitian = _as_hermitian_matrix(s2_matrix, name="s2_matrix")
    vectors = np.asarray(eigenvectors, dtype=complex)
    if vectors.ndim != 2:
        raise ValueError("eigenvectors must be a two-dimensional matrix")
    if vectors.shape[0] != s2_hermitian.shape[0]:
        raise ValueError("eigenvectors and s2_matrix have incompatible dimensions")
    if not np.all(np.isfinite(vectors)):
        raise ValueError("eigenvectors must contain only finite values")

    return np.asarray(
        [float(np.real(vector.conjugate().T @ s2_hermitian @ vector)) for vector in vectors.T],
        dtype=float,
    )


def _fix_vector_phase(vector: np.ndarray) -> np.ndarray:
    normalized = np.asarray(vector, dtype=complex).copy()
    norm = float(np.linalg.norm(normalized))
    if norm < 1.0e-12:
        raise ValueError("spin purification produced a zero-norm eigenvector")
    normalized /= norm

    dominant = int(np.argmax(np.abs(normalized)))
    normalized *= np.exp(-1j * np.angle(normalized[dominant]))
    return normalized


def purify_spin_sectors(
    hamiltonian_matrix: np.ndarray,
    s2_matrix: np.ndarray,
    *,
    allowed_multiplicities: tuple[int, ...] = _DIP_MULTIPLICITIES,
) -> tuple[np.ndarray, np.ndarray]:
    """Diagonalize a Hamiltonian independently in approximate spin sectors.

    The eigenspaces of ``s2_matrix`` are assigned to their nearest odd
    multiplicity.  The Hamiltonian is projected into each resulting sector,
    diagonalized there, and all states are returned in ascending energy order.
    Returned eigenvectors are normalized and have a deterministic phase: their
    largest-magnitude component is positive real.
    """

    hamiltonian = _as_hermitian_matrix(
        hamiltonian_matrix,
        name="hamiltonian_matrix",
    )
    s2_hermitian = _as_hermitian_matrix(s2_matrix, name="s2_matrix")
    if hamiltonian.shape != s2_hermitian.shape:
        raise ValueError("hamiltonian_matrix and s2_matrix must have the same shape")

    s2_eigenvalues, s2_eigenvectors = np.linalg.eigh(s2_hermitian)
    sector_indices: dict[int, list[int]] = {}
    for index, s2_value in enumerate(s2_eigenvalues):
        multiplicity, _ = _nearest_spin_target(
            float(s2_value),
            allowed_multiplicities,
        )
        sector_indices.setdefault(multiplicity, []).append(index)

    energies: list[float] = []
    eigenvectors: list[np.ndarray] = []
    for multiplicity in sorted(sector_indices):
        sector_basis = s2_eigenvectors[:, sector_indices[multiplicity]]
        sector_hamiltonian = sector_basis.conjugate().T @ hamiltonian @ sector_basis
        sector_hamiltonian = 0.5 * (sector_hamiltonian + sector_hamiltonian.conjugate().T)
        sector_energies, sector_vectors = np.linalg.eigh(sector_hamiltonian)
        full_vectors = sector_basis @ sector_vectors

        for index, energy in enumerate(sector_energies):
            energies.append(float(np.real(energy)))
            eigenvectors.append(_fix_vector_phase(full_vectors[:, index]))

    state_count = hamiltonian.shape[0]
    if len(eigenvectors) != state_count:
        raise RuntimeError(
            "spin purification did not preserve the state count: "
            f"expected {state_count}, got {len(eigenvectors)}"
        )

    energy_array = np.asarray(energies, dtype=float)
    order = np.argsort(energy_array, kind="stable")
    return energy_array[order], np.column_stack(eigenvectors)[:, order]


def spin_contamination(values: Iterable[float] | np.ndarray) -> dict[str, float]:
    """Summarize absolute deviations from the nearest ideal ``S^2`` values."""

    s2_values = _as_finite_vector(values, name="S^2 values")
    if s2_values.size == 0:
        return {
            "mean_abs_error": 0.0,
            "max_abs_error": 0.0,
            "count_gt_0p1": 0.0,
        }

    target_values = np.asarray(
        [nearest_spin_target(value)[1] for value in s2_values],
        dtype=float,
    )
    absolute_errors = np.abs(s2_values - target_values)
    return {
        "mean_abs_error": float(np.mean(absolute_errors)),
        "max_abs_error": float(np.max(absolute_errors)),
        "count_gt_0p1": float(np.count_nonzero(absolute_errors > 0.1)),
    }


__all__ = [
    "nearest_spin_target",
    "purify_spin_sectors",
    "spin_contamination",
    "spin_expectations",
    "spin_labels_from_s2",
]
