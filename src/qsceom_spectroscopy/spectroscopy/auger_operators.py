"""Auger operator construction helpers."""

from __future__ import annotations

from collections.abc import Sequence

import cudaq
import numpy as np
import openfermion
from openfermion.ops import QubitOperator
from openfermion.transforms import jordan_wigner


def real_qubit_operator(op: QubitOperator) -> QubitOperator:
    """Extract real part of QubitOperator coefficients."""
    real_op = QubitOperator()
    for term, coeff in op.terms.items():
        real_op += QubitOperator(term, float(np.real(coeff)))
    return real_op


def is_alpha_then_beta(r: int, s: int) -> bool:
    """Check if r is α and s is β (interleaved ordering)."""
    return (r % 2 == 0) and (s % 2 == 1)


def get_T_rs_irrep(
    core_idx: int,
    r: int,
    s: int,
    orbsym_ids: Sequence[int],
    irrep_id_to_name: dict[int, str],
) -> str:
    """Compute point group symmetry of T_rs = a†_core a_r a_s."""
    core_mo = core_idx // 2
    r_mo = r // 2
    s_mo = s // 2
    irrep_id = orbsym_ids[core_mo] ^ orbsym_ids[r_mo] ^ orbsym_ids[s_mo]
    return irrep_id_to_name[irrep_id]


def _build_aab_operator_specs(
    core_idx: int,
    valence_orbitals: list[int],
    *,
    spin_filter: bool,
) -> list[tuple[int, int, openfermion.FermionOperator]]:
    """Build historical alpha-core / alpha-beta Auger operators."""
    operator_specs: list[tuple[int, int, openfermion.FermionOperator]] = []
    for r in valence_orbitals:
        for s in valence_orbitals:
            if r == s:
                continue
            if spin_filter and not is_alpha_then_beta(r, s):
                continue

            T_ferm = openfermion.FermionOperator(f"{core_idx}^ {r} {s}")
            operator_specs.append((r, s, T_ferm))
    return operator_specs


def _build_sda_operator_specs(
    core_idx: int,
    valence_orbitals: list[int],
) -> list[tuple[int, int, openfermion.FermionOperator]]:
    """Build spin-adapted singlet decay operators."""
    valence_set = set(valence_orbitals)
    core_beta = core_idx + 1
    alpha_valence = [orb for orb in valence_orbitals if orb % 2 == 0]
    operator_specs: list[tuple[int, int, openfermion.FermionOperator]] = []

    for p_alpha in alpha_valence:
        p_beta = p_alpha + 1
        if p_beta not in valence_set:
            continue
        for q_alpha in alpha_valence:
            q_beta_dummy = q_alpha + 1
            if q_beta_dummy not in valence_set:
                continue

            T_ferm = openfermion.FermionOperator()
            if p_alpha != q_alpha:
                T_ferm += openfermion.FermionOperator(f"{core_idx}^ {p_alpha} {q_alpha}")
            T_ferm += openfermion.FermionOperator(f"{core_beta}^ {p_beta} {q_alpha}")
            operator_specs.append((p_alpha, q_beta_dummy, T_ferm))

    return operator_specs


def _build_k2v_operator_specs(
    core_idx: int,
    valence_orbitals: list[int],
) -> list[tuple[int, int, openfermion.FermionOperator]]:
    """Build spin-adapted doublet decay operators."""
    valence_set = set(valence_orbitals)
    core_beta = core_idx + 1
    alpha_valence = [orb for orb in valence_orbitals if orb % 2 == 0]
    operator_specs: list[tuple[int, int, openfermion.FermionOperator]] = []

    for p_alpha in alpha_valence:
        p_beta = p_alpha + 1
        if p_beta not in valence_set:
            continue
        for q_alpha in alpha_valence:
            q_beta_dummy = q_alpha + 1
            if q_beta_dummy not in valence_set:
                continue

            T_ferm = openfermion.FermionOperator(f"{core_idx}^ {p_alpha} {q_beta_dummy}")
            T_ferm += openfermion.FermionOperator(f"{core_beta}^ {p_beta} {q_beta_dummy}")
            operator_specs.append((p_alpha, q_beta_dummy, T_ferm))

    return operator_specs


def build_auger_operators_by_irrep(
    core_idx: int,
    valence_orbitals: list[int],
    orbsym_ids: Sequence[int],
    irrep_id_to_name: dict[int, str],
    target_irreps: list[str],
    *,
    spin_filter: bool = True,
    channel: str = "aab",
) -> tuple[dict[str, list[tuple]], dict[str, dict[tuple[int, int], int]]]:
    """Build Auger operators T_rs = a†_core a_r a_s by symmetry.

    Parameters
    ----------
    channel
        ``"aab"`` keeps the historical alpha-core / alpha-beta operator
        ``a^†_{c,alpha} a_{r,alpha} a_{s,beta}``.
        ``"sda"`` builds the spin-adapted singlet channel
        ``AAA + BBA = a^†_{c,alpha} a_{p,alpha} a_{q,alpha}
        + a^†_{c,beta} a_{p,beta} a_{q,alpha}``
        and stores it in the same alpha-beta keyed index map used by the FCI path.
        ``"k2v"`` builds the spin-adapted doublet channel
        ``AAB + BBB = a^†_{c,alpha} a_{p,alpha} a_{q,beta}
        + a^†_{c,beta} a_{p,beta} a_{q,beta}``
        and stores it in the same alpha-beta keyed index map.
    """
    auger_ops_by_irrep = {irrep: [] for irrep in target_irreps}
    index_map_by_irrep = {irrep: {} for irrep in target_irreps}

    channel_norm = str(channel).strip().lower()
    if channel_norm not in {"aab", "sda", "k2v"}:
        raise ValueError(f"Unsupported Auger operator channel: {channel}")

    if channel_norm == "aab":
        operator_specs = _build_aab_operator_specs(
            core_idx,
            valence_orbitals,
            spin_filter=spin_filter,
        )
    elif channel_norm == "sda":
        operator_specs = _build_sda_operator_specs(core_idx, valence_orbitals)
    else:
        operator_specs = _build_k2v_operator_specs(core_idx, valence_orbitals)

    for r, s, T_ferm in operator_specs:
        T_irrep = get_T_rs_irrep(core_idx, r, s, orbsym_ids, irrep_id_to_name)
        if T_irrep not in target_irreps:
            continue

        idx = len(auger_ops_by_irrep[T_irrep])
        index_map_by_irrep[T_irrep][(r, s)] = idx

        T_dag = openfermion.hermitian_conjugated(T_ferm)

        T_re_ferm = T_ferm + T_dag
        T_im_ferm = (-1j) * (T_ferm - T_dag)

        T_re_qubit = jordan_wigner(T_re_ferm)
        T_im_qubit = jordan_wigner(T_im_ferm)

        T_re_spin = cudaq.SpinOperator(real_qubit_operator(T_re_qubit))
        T_im_spin = cudaq.SpinOperator(real_qubit_operator(T_im_qubit))
        auger_ops_by_irrep[T_irrep].append((T_re_spin, T_im_spin))

    return auger_ops_by_irrep, index_map_by_irrep


__all__ = [
    "real_qubit_operator",
    "is_alpha_then_beta",
    "get_T_rs_irrep",
    "build_auger_operators_by_irrep",
]
