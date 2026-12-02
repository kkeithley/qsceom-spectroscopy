"""Exact particle-number and spin-projection diagnostics for statevectors.

The helpers assume the interleaved spin-orbital ordering used by the
spectroscopy workflows: even qubit indices are alpha spin orbitals and odd
indices are beta spin orbitals. CUDA-Q statevectors use little-endian basis
indices, so qubit ``q`` is represented by bit ``q`` of the basis-state index.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SectorQuantumNumbers:
    """Computational-basis quantum numbers for an interleaved spin register."""

    particle_number: np.ndarray
    two_ms: np.ndarray


@dataclass(frozen=True)
class SectorStateDiagnostics:
    """Target-sector diagnostics for one or more statevector columns."""

    norm: np.ndarray
    particle_number_expectation: np.ndarray
    particle_number_variance: np.ndarray
    ms_expectation: np.ndarray
    ms_variance: np.ndarray
    particle_number_probability: np.ndarray
    ms_probability: np.ndarray
    joint_probability: np.ndarray


def _as_state_matrix(states: np.ndarray) -> np.ndarray:
    matrix = np.asarray(states, dtype=complex)
    if matrix.ndim == 1:
        matrix = matrix[:, np.newaxis]
    if matrix.ndim != 2:
        raise ValueError("states must be a statevector or a matrix of statevector columns")
    if matrix.shape[0] <= 0 or matrix.shape[0] & (matrix.shape[0] - 1):
        raise ValueError("statevector dimension must be a positive power of two")
    return matrix


def interleaved_sector_quantum_numbers(qubit_count: int) -> SectorQuantumNumbers:
    """Return particle number and ``2 M_S`` for every computational basis index."""

    if qubit_count <= 0:
        raise ValueError("qubit_count must be positive")
    dimension = 1 << int(qubit_count)
    indices = np.arange(dimension, dtype=np.uint64)
    n_alpha = np.zeros(dimension, dtype=np.int16)
    n_beta = np.zeros(dimension, dtype=np.int16)
    for qubit in range(0, int(qubit_count), 2):
        n_alpha += ((indices >> np.uint64(qubit)) & np.uint64(1)).astype(np.int16)
    for qubit in range(1, int(qubit_count), 2):
        n_beta += ((indices >> np.uint64(qubit)) & np.uint64(1)).astype(np.int16)
    return SectorQuantumNumbers(
        particle_number=n_alpha + n_beta,
        two_ms=n_alpha - n_beta,
    )


def sector_mask(
    qubit_count: int,
    *,
    target_particle_number: int,
    target_two_ms: int,
) -> np.ndarray:
    """Return the exact ``(N, 2 M_S)`` projector as a Boolean diagonal mask."""

    quantum_numbers = interleaved_sector_quantum_numbers(qubit_count)
    return (quantum_numbers.particle_number == int(target_particle_number)) & (
        quantum_numbers.two_ms == int(target_two_ms)
    )


def diagnose_state_sectors(
    states: np.ndarray,
    *,
    qubit_count: int,
    target_particle_number: int,
    target_two_ms: int,
) -> SectorStateDiagnostics:
    """Diagnose exact ``N`` and ``M_S`` sectors for statevector columns."""

    matrix = _as_state_matrix(states)
    expected_dimension = 1 << int(qubit_count)
    if matrix.shape[0] != expected_dimension:
        raise ValueError(
            f"statevector dimension {matrix.shape[0]} does not match qubit_count={qubit_count}"
        )

    probabilities = np.abs(matrix) ** 2
    norm = np.sum(probabilities, axis=0)
    if np.any(norm <= 0.0):
        raise ValueError("statevector columns must have nonzero norm")
    normalized_probabilities = probabilities / norm[np.newaxis, :]

    quantum_numbers = interleaved_sector_quantum_numbers(qubit_count)
    particle_number = quantum_numbers.particle_number.astype(float)
    ms = 0.5 * quantum_numbers.two_ms.astype(float)
    particle_number_expectation = particle_number @ normalized_probabilities
    ms_expectation = ms @ normalized_probabilities
    particle_number_variance = (
        (particle_number[:, np.newaxis] - particle_number_expectation[np.newaxis, :]) ** 2
        * normalized_probabilities
    ).sum(axis=0)
    ms_variance = (
        (ms[:, np.newaxis] - ms_expectation[np.newaxis, :]) ** 2
        * normalized_probabilities
    ).sum(axis=0)

    particle_number_mask = quantum_numbers.particle_number == int(target_particle_number)
    ms_mask = quantum_numbers.two_ms == int(target_two_ms)
    joint_mask = particle_number_mask & ms_mask
    return SectorStateDiagnostics(
        norm=np.asarray(norm, dtype=float),
        particle_number_expectation=np.asarray(particle_number_expectation, dtype=float),
        particle_number_variance=np.asarray(particle_number_variance, dtype=float),
        ms_expectation=np.asarray(ms_expectation, dtype=float),
        ms_variance=np.asarray(ms_variance, dtype=float),
        particle_number_probability=np.asarray(
            normalized_probabilities[particle_number_mask].sum(axis=0), dtype=float
        ),
        ms_probability=np.asarray(normalized_probabilities[ms_mask].sum(axis=0), dtype=float),
        joint_probability=np.asarray(
            normalized_probabilities[joint_mask].sum(axis=0), dtype=float
        ),
    )


def project_state_columns(
    states: np.ndarray,
    mask: np.ndarray,
    *,
    minimum_probability: float = 1.0e-14,
) -> tuple[np.ndarray, np.ndarray]:
    """Project and normalize statevector columns, returning raw sector weights."""

    matrix = _as_state_matrix(states)
    projector_mask = np.asarray(mask, dtype=bool)
    if projector_mask.ndim != 1 or projector_mask.shape[0] != matrix.shape[0]:
        raise ValueError("mask must be one-dimensional and match the statevector dimension")
    weights = np.sum(np.abs(matrix[projector_mask]) ** 2, axis=0)
    if np.any(weights <= float(minimum_probability)):
        bad_columns = np.flatnonzero(weights <= float(minimum_probability)).tolist()
        raise ValueError(f"requested sector has negligible weight in columns {bad_columns}")
    projected = np.zeros_like(matrix)
    projected[projector_mask] = matrix[projector_mask] / np.sqrt(weights)[np.newaxis, :]
    return projected, np.asarray(weights, dtype=float)


__all__ = [
    "SectorQuantumNumbers",
    "SectorStateDiagnostics",
    "diagnose_state_sectors",
    "interleaved_sector_quantum_numbers",
    "project_state_columns",
    "sector_mask",
]
