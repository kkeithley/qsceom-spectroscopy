"""One-body transition RDM utilities.

This module provides reusable helpers to compute one-body transition reduced
density matrices (1-RDMs) of the form:

  gamma_{pq} = <Psi_0| c_p^† c_q |Psi_n>

where |Psi_0> is the reference state (U|HF>) and |Psi_n> are qSCEOM eigenstates
expanded in the qSCEOM basis.

Implementation notes
--------------------
CUDA-Q observe expects Hermitian SpinOperators with real coefficients.
The fermionic operator T = c_p^† c_q is generally non-Hermitian, so we measure
its Hermitian parts:

  T_re = T + T^†
  T_im = -i (T - T^†)

Then reconstruct:

  <ref|T|Psi_n> = 1/2 * ( <ref|T_re|Psi_n> + i <ref|T_im|Psi_n> )

The <ref|T_{re/im}|Psi_n> are obtained via the (I+G_I) superposition trick
implemented by ``compute_reference_transition_vector_nonhermitian``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from qsceom_spectroscopy.qsceom.generic_matrix import (
    compute_reference_transition_vector_nonhermitian_with_unitary,
)
from qsceom_spectroscopy.qsceom.reference_unitary import ReferenceUnitary


def real_qubit_operator(qubit_op: Any, *, atol: float = 1e-12):
    """Drop tiny imaginary parts in a QubitOperator and return a real-coefficient copy."""

    import numpy as np
    from openfermion.ops import QubitOperator

    real_op = QubitOperator()
    for term, coeff in qubit_op.terms.items():
        if abs(np.imag(coeff)) > atol:
            raise ValueError(
                f"QubitOperator has non-negligible imaginary coefficient {coeff} for term {term}"
            )
        real_op += QubitOperator(term, float(np.real(coeff)))
    return real_op


def cpdagger_cq_spin_operators(
    p: int,
    q: int,
    *,
    atol: float = 1e-12,
):
    """Return (T_re_spin, T_im_spin) SpinOperators for T=c_p^† c_q.

    Both returned operators are Hermitian and suitable for cudaq.observe.
    """

    import cudaq
    import openfermion
    from openfermion.transforms import jordan_wigner

    t_ferm = openfermion.FermionOperator(f"{p}^ {q}")
    t_dag = openfermion.hermitian_conjugated(t_ferm)

    t_re_qubit = jordan_wigner(t_ferm + t_dag)  # 2*Re(T)
    t_im_qubit = jordan_wigner((-1j) * (t_ferm - t_dag))  # 2*Im(T)

    t_re_spin = cudaq.SpinOperator(real_qubit_operator(t_re_qubit, atol=atol))
    t_im_spin = cudaq.SpinOperator(real_qubit_operator(t_im_qubit, atol=atol))
    return t_re_spin, t_im_spin


def compute_reference_transition_1rdm_nonhermitian_with_unitary(
    evecs: Any,
    unitary: ReferenceUnitary,
    excitations: Sequence[Any],
    *,
    spin_orbitals: Sequence[int],
    phase_ij: float = 3.141592653589793 / 2,
    atol: float = 1e-12,
):
    """Compute gamma^{(n)}_{pq} = <Psi_0| c_p^† c_q |Psi_n> for any reference unitary.

    Returns
    -------
    gamma_ref_to_state:
        Complex ndarray with shape (n_states, n_orb, n_orb), where
        gamma_ref_to_state[n, ip, iq] corresponds to p=spin_orbitals[ip],
        q=spin_orbitals[iq].
    """

    import numpy as np

    from .transition_rdm import project_reference_transition_to_eigenstates

    evecs_arr = np.asarray(evecs)
    if evecs_arr.ndim != 2:
        raise ValueError(f"evecs must be 2D, got ndim={evecs_arr.ndim}")

    spin_orb_list = list(spin_orbitals)
    n_orb = len(spin_orb_list)
    n_states = int(evecs_arr.shape[1])

    gamma_ref_to_state = np.zeros((n_states, n_orb, n_orb), dtype=complex)

    for ip, p in enumerate(spin_orb_list):
        for iq, q in enumerate(spin_orb_list):
            t_re_spin, t_im_spin = cpdagger_cq_spin_operators(p, q, atol=atol)

            v_ref_to_basis, _, _ = compute_reference_transition_vector_nonhermitian_with_unitary(
                t_re_spin,
                t_im_spin,
                unitary,
                excitations,
                phase_ij=phase_ij,
            )
            t_ref_to_eigs = project_reference_transition_to_eigenstates(evecs_arr, v_ref_to_basis)
            gamma_ref_to_state[:, ip, iq] = t_ref_to_eigs

    return gamma_ref_to_state


__all__ = [
    "real_qubit_operator",
    "cpdagger_cq_spin_operators",
    "compute_reference_transition_1rdm_nonhermitian_with_unitary",
]
