"""Shared qSCEOM matrix builders parameterized by a reference unitary."""

from __future__ import annotations

import math
from collections.abc import Sequence

import cudaq
import numpy as np
from tqdm import tqdm

from qsceom_spectroscopy.qsceom.reference_unitary import ReferenceUnitary
from qsceom_spectroscopy.types import Excitation


def assemble_m_matrix(
    mii_values: Sequence[float],
    m_plus: dict[tuple[int, int], float],
    m_plus_i: dict[tuple[int, int], float],
) -> list[list[complex]]:
    """Assemble the complex Hermitian M matrix from measured components."""

    n_exc = len(mii_values)
    matrix: list[list[complex]] = [[0.0 for _ in range(n_exc)] for _ in range(n_exc)]
    for i in range(n_exc):
        matrix[i][i] = mii_values[i]

    for (i, j), val_plus in m_plus.items():
        re_ij = val_plus - 0.5 * (mii_values[i] + mii_values[j])
        val_plus_i = m_plus_i[(i, j)]
        im_ij = -val_plus_i + 0.5 * (mii_values[i] + mii_values[j])
        matrix[i][j] = re_ij + 1j * im_ij
        matrix[j][i] = re_ij - 1j * im_ij

    return matrix


def _uses_statevector(unitary: ReferenceUnitary) -> bool:
    return str(getattr(unitary, "matrix_backend", "observe")) == "statevector"


def transform_cross_blocks_to_eigenbasis(
    operator_blocks: np.ndarray,
    row_eigenvectors: np.ndarray,
    column_eigenvectors: np.ndarray,
) -> np.ndarray:
    """Transform ``<row_I|T_k|column_J>`` blocks to eigenstate bases."""

    blocks = np.asarray(operator_blocks, dtype=complex)
    row_vectors = np.asarray(row_eigenvectors, dtype=complex)
    column_vectors = np.asarray(column_eigenvectors, dtype=complex)

    if blocks.ndim != 3:
        raise ValueError("operator_blocks must have shape (operator, row, column)")
    if row_vectors.ndim != 2 or column_vectors.ndim != 2:
        raise ValueError("eigenvector arrays must be two-dimensional")
    if blocks.shape[1] != row_vectors.shape[0]:
        raise ValueError(
            "operator block row dimension does not match row eigenvectors: "
            f"{blocks.shape[1]} != {row_vectors.shape[0]}"
        )
    if blocks.shape[2] != column_vectors.shape[0]:
        raise ValueError(
            "operator block column dimension does not match column eigenvectors: "
            f"{blocks.shape[2]} != {column_vectors.shape[0]}"
        )

    return np.einsum(
        "If,Jn,kIJ->fnk",
        row_vectors.conjugate(),
        column_vectors,
        blocks,
        optimize=True,
    )


def _components_from_matrix(matrix: np.ndarray):
    diagonal = np.real(np.diag(matrix)).astype(float).tolist()
    m_plus: dict[tuple[int, int], float] = {}
    m_plus_i: dict[tuple[int, int], float] = {}
    for i in range(matrix.shape[0]):
        for j in range(i + 1, matrix.shape[1]):
            diag_avg = 0.5 * (diagonal[i] + diagonal[j])
            m_plus[(i, j)] = float(np.real(matrix[i, j]) + diag_avg)
            m_plus_i[(i, j)] = float(diag_avg - np.imag(matrix[i, j]))
    return diagonal, m_plus, m_plus_i


def _make_progress_bar(total: int, desc: str, enabled: bool):
    if not enabled or total <= 0:
        return None
    return tqdm(total=total, desc=desc)


def compute_diagonal_expectations_with_unitary(
    op: cudaq.SpinOperator,
    unitary: ReferenceUnitary,
    excitations: Sequence[Excitation],
) -> list[float]:
    """Return diagonal expectations ``<psi_I|op|psi_I>`` for all excitations."""

    return [unitary.observe_excitation(op, exc) for exc in excitations]


def compute_m_components_with_unitary(
    spin_ham: cudaq.SpinOperator,
    unitary: ReferenceUnitary,
    excitations: Sequence[Excitation],
    *,
    phase_ij: float = math.pi / 2,
    progress: bool = False,
):
    """Measure the ingredients needed to assemble the qSCEOM M matrix."""

    mii_values = [0.0 for _ in range(len(excitations))]
    bar_mii = _make_progress_bar(len(excitations), "M_II", progress)
    for idx, exc in enumerate(excitations):
        mii_values[idx] = unitary.observe_excitation(spin_ham, exc)
        if bar_mii is not None:
            bar_mii.update(1)
    if bar_mii is not None:
        bar_mii.close()

    pair_indices = [(i, j) for i in range(len(excitations)) for j in range(i + 1, len(excitations))]
    m_plus: dict[tuple[int, int], float] = {}
    m_plus_i: dict[tuple[int, int], float] = {}

    bar_pairs = _make_progress_bar(len(pair_indices), "M pairs", progress)
    for i, j in pair_indices:
        exc_i = excitations[i]
        exc_j = excitations[j]
        m_plus[(i, j)] = unitary.observe_superposition(
            spin_ham,
            exc_i,
            exc_j,
            phase=0.0,
        )
        m_plus_i[(i, j)] = unitary.observe_superposition(
            spin_ham,
            exc_i,
            exc_j,
            phase=phase_ij,
        )
        if bar_pairs is not None:
            bar_pairs.update(1)
    if bar_pairs is not None:
        bar_pairs.close()

    return mii_values, m_plus, m_plus_i


def compute_m_matrix_with_unitary(
    spin_ham: cudaq.SpinOperator,
    unitary: ReferenceUnitary,
    excitations: Sequence[Excitation],
    *,
    phase_ij: float = math.pi / 2,
    progress: bool = False,
):
    """Compute the qSCEOM M matrix for an arbitrary reference unitary."""

    if _uses_statevector(unitary):
        from qsceom_spectroscopy.qsceom.statevector_matrix import compute_operator_matrix

        matrix = compute_operator_matrix(spin_ham, unitary, excitations, excitations)
        matrix = 0.5 * (matrix + matrix.conjugate().T)
        mii_values, m_plus, m_plus_i = _components_from_matrix(matrix)
        return matrix.tolist(), mii_values, m_plus, m_plus_i

    mii_values, m_plus, m_plus_i = compute_m_components_with_unitary(
        spin_ham,
        unitary,
        excitations,
        phase_ij=phase_ij,
        progress=progress,
    )
    matrix = assemble_m_matrix(mii_values, m_plus, m_plus_i)
    return matrix, mii_values, m_plus, m_plus_i


def compute_hermitian_operator_matrices_with_unitary(
    operators: Sequence[cudaq.SpinOperator],
    unitary: ReferenceUnitary,
    excitations: Sequence[Excitation],
    *,
    phase_ij: float = math.pi / 2,
) -> list[np.ndarray]:
    """Compute several Hermitian matrices while reusing every prepared state."""

    if not operators:
        return []
    if _uses_statevector(unitary):
        from qsceom_spectroscopy.qsceom.statevector_matrix import compute_operator_matrices

        return [
            0.5 * (matrix + matrix.conjugate().T)
            for matrix in compute_operator_matrices(
                operators,
                unitary,
                excitations,
                excitations,
            )
        ]

    n_operators = len(operators)
    n_excitations = len(excitations)
    diagonals = np.zeros((n_operators, n_excitations), dtype=float)
    for excitation_index, excitation in enumerate(excitations):
        diagonals[:, excitation_index] = unitary.observe_excitation_many(
            operators,
            excitation,
        )

    matrices = [np.diag(diagonals[index].astype(complex)) for index in range(n_operators)]
    for i in range(n_excitations):
        for j in range(i + 1, n_excitations):
            obs_0 = unitary.observe_superposition_many(
                operators,
                excitations[i],
                excitations[j],
                phase=0.0,
            )
            obs_pi2 = unitary.observe_superposition_many(
                operators,
                excitations[i],
                excitations[j],
                phase=phase_ij,
            )
            for operator_index in range(n_operators):
                diag_avg = 0.5 * (diagonals[operator_index, i] + diagonals[operator_index, j])
                off_diagonal = (
                    obs_0[operator_index] - diag_avg - 1j * (obs_pi2[operator_index] - diag_avg)
                )
                matrices[operator_index][i, j] = off_diagonal
                matrices[operator_index][j, i] = off_diagonal.conjugate()
    return matrices


def compute_nonhermitian_cross_blocks_with_unitary(
    operators: Sequence[tuple[cudaq.SpinOperator, cudaq.SpinOperator]],
    unitary: ReferenceUnitary,
    excitations_row: Sequence[Excitation],
    excitations_col: Sequence[Excitation],
    *,
    phase_ij: float = math.pi / 2,
) -> np.ndarray:
    """Compute several non-Hermitian cross blocks with shared state preparation."""

    if not operators:
        return np.zeros((0, len(excitations_row), len(excitations_col)), dtype=complex)
    flat_operators = [operator for pair in operators for operator in pair]

    if _uses_statevector(unitary):
        from qsceom_spectroscopy.qsceom.statevector_matrix import compute_operator_matrices

        component_matrices = compute_operator_matrices(
            flat_operators,
            unitary,
            excitations_row,
            excitations_col,
        )
        return np.asarray(
            [
                0.5 * (component_matrices[2 * index] + 1j * component_matrices[2 * index + 1])
                for index in range(len(operators))
            ],
            dtype=complex,
        )

    n_components = len(flat_operators)
    n_row = len(excitations_row)
    n_col = len(excitations_col)
    diag_row = np.zeros((n_components, n_row), dtype=float)
    diag_col = np.zeros((n_components, n_col), dtype=float)
    for row_index, excitation in enumerate(excitations_row):
        diag_row[:, row_index] = unitary.observe_excitation_many(
            flat_operators,
            excitation,
        )
    for col_index, excitation in enumerate(excitations_col):
        diag_col[:, col_index] = unitary.observe_excitation_many(
            flat_operators,
            excitation,
        )

    component_blocks = np.zeros((n_components, n_row, n_col), dtype=complex)
    for row_index, exc_i in enumerate(excitations_row):
        for col_index, exc_j in enumerate(excitations_col):
            obs_0 = unitary.observe_superposition_many(
                flat_operators,
                exc_i,
                exc_j,
                phase=0.0,
            )
            obs_pi2 = unitary.observe_superposition_many(
                flat_operators,
                exc_i,
                exc_j,
                phase=phase_ij,
            )
            for component_index in range(n_components):
                diag_avg = 0.5 * (
                    diag_row[component_index, row_index] + diag_col[component_index, col_index]
                )
                component_blocks[component_index, row_index, col_index] = (
                    obs_0[component_index] - diag_avg - 1j * (obs_pi2[component_index] - diag_avg)
                )

    return np.asarray(
        [
            0.5 * (component_blocks[2 * index] + 1j * component_blocks[2 * index + 1])
            for index in range(len(operators))
        ],
        dtype=complex,
    )


def compute_reference_transition_vector_hermitian_with_unitary(
    op: cudaq.SpinOperator,
    unitary: ReferenceUnitary,
    excitations: Sequence[Excitation],
    *,
    phase_ij: float = math.pi / 2,
):
    """Compute ``<psi_0|op|psi_I>`` for Hermitian ``op``."""

    if len(excitations) == 0:
        return [], 0.0, []

    if _uses_statevector(unitary):
        from qsceom_spectroscopy.qsceom.statevector_matrix import compute_operator_matrix

        reference_excitation: Excitation = ((), ())
        transition = compute_operator_matrix(
            op,
            unitary,
            [reference_excitation],
            excitations,
        )[0]
        diag_ref = float(
            np.real(
                compute_operator_matrix(
                    op,
                    unitary,
                    [reference_excitation],
                    [reference_excitation],
                )[0, 0]
            )
        )
        diagonal = np.real(
            np.diag(compute_operator_matrix(op, unitary, excitations, excitations))
        ).tolist()
        return transition.tolist(), diag_ref, diagonal

    diag_ref = unitary.observe_reference(op)
    diag_exc = compute_diagonal_expectations_with_unitary(op, unitary, excitations)

    ref_excitation: Excitation = ((), ())
    out = [0j for _ in range(len(excitations))]
    for idx, exc in enumerate(excitations):
        obs_0 = unitary.observe_superposition(op, exc, ref_excitation, phase=0.0)
        obs_pi2 = unitary.observe_superposition(op, exc, ref_excitation, phase=phase_ij)
        diag_avg = 0.5 * (diag_exc[idx] + diag_ref)
        d0 = obs_0 - diag_avg
        dpi2 = obs_pi2 - diag_avg
        o_i0 = d0 + 1j * (-(dpi2))
        out[idx] = o_i0.conjugate()

    return out, diag_ref, diag_exc


def compute_reference_transition_vector_nonhermitian_with_unitary(
    op_re: cudaq.SpinOperator,
    op_im: cudaq.SpinOperator,
    unitary: ReferenceUnitary,
    excitations: Sequence[Excitation],
    *,
    phase_ij: float = math.pi / 2,
):
    """Compute ``<psi_0|T|psi_I>`` from the Hermitian parts of ``T``."""

    v_re, diag0_re, diag_re = compute_reference_transition_vector_hermitian_with_unitary(
        op_re,
        unitary,
        excitations,
        phase_ij=phase_ij,
    )
    v_im, diag0_im, diag_im = compute_reference_transition_vector_hermitian_with_unitary(
        op_im,
        unitary,
        excitations,
        phase_ij=phase_ij,
    )

    v = [0.5 * (a + 1j * b) for a, b in zip(v_re, v_im)]
    diag0 = 0.5 * (diag0_re + 1j * diag0_im)
    diag = [0.5 * (a + 1j * b) for a, b in zip(diag_re, diag_im)]
    return v, diag0, diag


__all__ = [
    "assemble_m_matrix",
    "transform_cross_blocks_to_eigenbasis",
    "compute_diagonal_expectations_with_unitary",
    "compute_m_components_with_unitary",
    "compute_m_matrix_with_unitary",
    "compute_hermitian_operator_matrices_with_unitary",
    "compute_nonhermitian_cross_blocks_with_unitary",
    "compute_reference_transition_vector_hermitian_with_unitary",
    "compute_reference_transition_vector_nonhermitian_with_unitary",
]
