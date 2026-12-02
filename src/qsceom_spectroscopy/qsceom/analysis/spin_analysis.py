"""Spin operators measured by q-sc-EOM workflows."""

from __future__ import annotations


def build_s2_operator(spatial_orbital_count: int):
    """Return the CUDA-Q and OpenFermion representations of ``S^2``."""

    import cudaq
    from openfermion import QubitOperator, s_squared_operator
    from openfermion.transforms import jordan_wigner

    qubit_operator = jordan_wigner(s_squared_operator(spatial_orbital_count))
    real_qubit_operator = QubitOperator()
    for term, coefficient in qubit_operator.terms.items():
        real_qubit_operator += QubitOperator(term, coefficient.real)

    return cudaq.SpinOperator(real_qubit_operator), real_qubit_operator


__all__ = ["build_s2_operator"]
