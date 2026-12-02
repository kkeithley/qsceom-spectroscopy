"""Statevector-backed qSCEOM matrix construction for exact simulators."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np
from scipy.sparse import csr_array

from qsceom_spectroscopy.types import Excitation

_MAX_SPARSE_OPERATOR_CACHE_ENTRIES = 32
_MAX_STATEVECTOR_MATRIX_BYTES = 2 * 1024**3
_SPARSE_OPERATOR_CACHE: OrderedDict[tuple[int, str], csr_array] = OrderedDict()


class _SparseSpinOperator(Protocol):
    """Structural interface used from CUDA-Q spin operators."""

    def copy(self) -> _SparseSpinOperator: ...

    def canonicalize(self, degrees: set[int]) -> Any: ...

    def to_sparse_matrix(self) -> tuple[Any, Any, Any]: ...


class _StatevectorUnitary(Protocol):
    """Minimal unitary interface required for exact statevector matrices."""

    qubit_count: int

    def reference_statevector(self) -> np.ndarray: ...

    def excitation_statevector(self, excitation: Excitation) -> np.ndarray: ...


def _sparse_operator_matrix(
    operator: _SparseSpinOperator,
    qubit_count: int,
) -> csr_array:
    dumps = getattr(operator, "dumps", None)
    serialized = dumps() if callable(dumps) else str(operator)
    key = (int(qubit_count), serialized)
    cached = _SPARSE_OPERATOR_CACHE.get(key)
    if cached is not None:
        _SPARSE_OPERATOR_CACHE.move_to_end(key)
        return cached

    padded = operator.copy()
    padded.canonicalize(set(range(int(qubit_count))))
    values, rows, columns = padded.to_sparse_matrix()
    dimension = 1 << int(qubit_count)
    matrix = csr_array(
        (
            np.asarray(values, dtype=complex),
            (np.asarray(rows, dtype=np.int64), np.asarray(columns, dtype=np.int64)),
        ),
        shape=(dimension, dimension),
        dtype=complex,
    )
    _SPARSE_OPERATOR_CACHE[key] = matrix
    while len(_SPARSE_OPERATOR_CACHE) > _MAX_SPARSE_OPERATOR_CACHE_ENTRIES:
        _SPARSE_OPERATOR_CACHE.popitem(last=False)
    return matrix


def _statevector_for_excitation(
    unitary: _StatevectorUnitary,
    excitation: Excitation,
) -> np.ndarray:
    if excitation == ((), ()):
        statevector = unitary.reference_statevector()
    else:
        statevector = unitary.excitation_statevector(excitation)
    expected_dimension = 1 << int(unitary.qubit_count)
    if statevector.size != expected_dimension:
        raise ValueError(
            f"Statevector has size {statevector.size}, expected {expected_dimension} "
            f"for {unitary.qubit_count} qubits"
        )
    return statevector


def build_statevector_matrix(
    unitary: _StatevectorUnitary,
    excitations: Sequence[Excitation],
) -> np.ndarray:
    """Return cached q-sc-EOM basis statevectors as matrix columns."""

    if not excitations:
        return np.empty((1 << int(unitary.qubit_count), 0), dtype=complex)
    required_bytes = (
        (1 << int(unitary.qubit_count))
        * len(excitations)
        * np.dtype(complex).itemsize
    )
    if required_bytes > _MAX_STATEVECTOR_MATRIX_BYTES:
        raise MemoryError(
            "statevector excitation matrix would require "
            f"{required_bytes / 1024**3:.2f} GiB; use matrix_backend=observe or "
            "reduce the excitation space"
        )
    return np.column_stack(
        [_statevector_for_excitation(unitary, excitation) for excitation in excitations]
    )


def compute_operator_matrix(
    operator: _SparseSpinOperator,
    unitary: _StatevectorUnitary,
    excitations_row: Sequence[Excitation],
    excitations_col: Sequence[Excitation],
) -> np.ndarray:
    """Return ``<psi_I|operator|psi_J>`` from cached exact statevectors."""

    row_states = build_statevector_matrix(unitary, excitations_row)
    col_states = build_statevector_matrix(unitary, excitations_col)
    sparse_operator = _sparse_operator_matrix(operator, int(unitary.qubit_count))
    return row_states.conjugate().T @ (sparse_operator @ col_states)


def compute_operator_matrices(
    operators: Sequence[_SparseSpinOperator],
    unitary: _StatevectorUnitary,
    excitations_row: Sequence[Excitation],
    excitations_col: Sequence[Excitation],
) -> list[np.ndarray]:
    """Compute several operator matrices while sharing cached basis states."""

    row_states = build_statevector_matrix(unitary, excitations_row)
    col_states = build_statevector_matrix(unitary, excitations_col)
    row_adjoint = row_states.conjugate().T
    return [
        row_adjoint @ (_sparse_operator_matrix(operator, int(unitary.qubit_count)) @ col_states)
        for operator in operators
    ]


def clear_sparse_operator_cache() -> None:
    """Clear cached sparse matrices, primarily for long-lived test processes."""

    _SPARSE_OPERATOR_CACHE.clear()


__all__ = [
    "build_statevector_matrix",
    "clear_sparse_operator_cache",
    "compute_operator_matrix",
    "compute_operator_matrices",
]
