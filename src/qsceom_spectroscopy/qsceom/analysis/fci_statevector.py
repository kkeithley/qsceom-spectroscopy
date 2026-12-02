"""Conversions between PySCF spin-separated CI arrays and JW statevectors."""

from __future__ import annotations

import numpy as np


def _interleaving_sign(alpha_string: int, beta_string: int, orbital_count: int) -> int:
    """Return the alpha-first to interleaved-spin fermionic reordering sign."""

    inversions = 0
    for beta_orbital in range(int(orbital_count)):
        if not ((int(beta_string) >> beta_orbital) & 1):
            continue
        for alpha_orbital in range(beta_orbital + 1, int(orbital_count)):
            inversions += (int(alpha_string) >> alpha_orbital) & 1
    return -1 if inversions % 2 else 1


def pyscf_ci_to_interleaved_jw_statevector(
    ci_vector: np.ndarray,
    orbital_count: int,
    electron_counts: tuple[int, int],
) -> np.ndarray:
    """Convert a PySCF direct-spin CI vector to an interleaved JW statevector.

    PySCF CI arrays use alpha determinant strings on rows and beta determinant
    strings on columns, with all alpha creation operators preceding all beta
    creation operators. The spectroscopy quantum workflows use the interleaved
    mode order ``alpha_0, beta_0, alpha_1, beta_1, ...``. The determinant-wise
    fermionic permutation sign is applied explicitly.
    """

    from pyscf.fci import cistring

    norb = int(orbital_count)
    nalpha, nbeta = (int(value) for value in electron_counts)
    alpha_strings = np.asarray(cistring.make_strings(range(norb), nalpha), dtype=np.int64)
    beta_strings = np.asarray(cistring.make_strings(range(norb), nbeta), dtype=np.int64)
    coefficients = np.asarray(ci_vector, dtype=complex).reshape(
        len(alpha_strings), len(beta_strings)
    )
    statevector = np.zeros(1 << (2 * norb), dtype=complex)

    for alpha_address, alpha_string in enumerate(alpha_strings):
        alpha_occupied = [
            orbital for orbital in range(norb) if (int(alpha_string) >> orbital) & 1
        ]
        for beta_address, beta_string in enumerate(beta_strings):
            coefficient = coefficients[alpha_address, beta_address]
            if coefficient == 0.0:
                continue
            beta_occupied = [
                orbital for orbital in range(norb) if (int(beta_string) >> orbital) & 1
            ]
            basis_index = 0
            for orbital in alpha_occupied:
                basis_index |= 1 << (2 * orbital)
            for orbital in beta_occupied:
                basis_index |= 1 << (2 * orbital + 1)
            statevector[basis_index] = (
                _interleaving_sign(int(alpha_string), int(beta_string), norb) * coefficient
            )

    return statevector


def determinant_irrep_weights(
    ci_vector: np.ndarray,
    orbital_count: int,
    electron_counts: tuple[int, int],
    spatial_irrep_ids: tuple[int, ...],
) -> dict[int, float]:
    """Return CI norm resolved by Abelian determinant irrep (XOR convention)."""

    from pyscf.fci import cistring

    norb = int(orbital_count)
    if len(spatial_irrep_ids) != norb:
        raise ValueError("spatial_irrep_ids length must match orbital_count")
    nalpha, nbeta = (int(value) for value in electron_counts)
    alpha_strings = np.asarray(cistring.make_strings(range(norb), nalpha), dtype=np.int64)
    beta_strings = np.asarray(cistring.make_strings(range(norb), nbeta), dtype=np.int64)
    coefficients = np.asarray(ci_vector, dtype=complex).reshape(
        len(alpha_strings), len(beta_strings)
    )
    weights: dict[int, float] = {}
    for alpha_address, alpha_string in enumerate(alpha_strings):
        for beta_address, beta_string in enumerate(beta_strings):
            probability = float(abs(coefficients[alpha_address, beta_address]) ** 2)
            if probability == 0.0:
                continue
            irrep_id = 0
            for orbital, orbital_irrep_id in enumerate(spatial_irrep_ids):
                if (int(alpha_string) >> orbital) & 1:
                    irrep_id ^= int(orbital_irrep_id)
                if (int(beta_string) >> orbital) & 1:
                    irrep_id ^= int(orbital_irrep_id)
            weights[irrep_id] = weights.get(irrep_id, 0.0) + probability
    return weights


__all__ = [
    "determinant_irrep_weights",
    "pyscf_ci_to_interleaved_jw_statevector",
]
