"""DIP occupation operators."""

from __future__ import annotations

import cudaq
import openfermion
from openfermion.ops import QubitOperator
from openfermion.transforms import jordan_wigner


def build_spatial_number_operator(spatial_orbital: int) -> cudaq.SpinOperator:
    """Build number operator n_p = n_{p,α} + n_{p,β} as cudaq SpinOperator."""
    p_alpha = 2 * spatial_orbital
    p_beta = 2 * spatial_orbital + 1

    n_op = openfermion.FermionOperator(((p_alpha, 1), (p_alpha, 0)), 1.0)
    n_op += openfermion.FermionOperator(((p_beta, 1), (p_beta, 0)), 1.0)

    n_qubit = jordan_wigner(n_op)

    # Ensure real coefficients (Hermitian)
    n_qubit_real = QubitOperator()
    for term, coeff in n_qubit.terms.items():
        n_qubit_real += QubitOperator(term, coeff.real)

    return cudaq.SpinOperator(n_qubit_real)
