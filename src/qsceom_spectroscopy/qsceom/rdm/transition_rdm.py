"""Transition reduced density matrix utilities.

This module projects reference-to-basis transition vectors into the q-sc-EOM
eigenstate basis.
"""

from __future__ import annotations

from typing import Any


def project_reference_transition_to_eigenstates(evecs: Any, ref_to_basis: Any):
    """Project <psi_0|O|psi_I> onto eigenstates |Psi_n>.

    Let A_I^(n) be the expansion coefficients of eigenstates in the qSCEOM basis
    (columns of ``evecs``), i.e. |Psi_n> = Σ_I A_I^(n) |psi_I>.

    Given a row vector v_I = <psi_0|O|psi_I>, this returns
      t_n = <psi_0|O|Psi_n> = Σ_I v_I * A_I^(n)

    Parameters
    ----------
    evecs:
        2D array-like (n_basis, n_states), columns are eigenvectors.
    ref_to_basis:
        1D array-like (n_basis,), with v_I = <psi_0|O|psi_I>.
    """

    import numpy as np

    evecs_arr = np.asarray(evecs)
    v = np.asarray(ref_to_basis)

    if evecs_arr.ndim != 2:
        raise ValueError(f"evecs must be 2D, got ndim={evecs_arr.ndim}")
    if v.ndim != 1:
        raise ValueError(f"ref_to_basis must be 1D, got ndim={v.ndim}")
    if v.shape[0] != evecs_arr.shape[0]:
        raise ValueError(
            f"shape mismatch: len(ref_to_basis)={v.shape[0]} vs evecs.shape[0]={evecs_arr.shape[0]}"
        )

    return v @ evecs_arr


__all__ = ["project_reference_transition_to_eigenstates"]
