"""Offline Pauli-grouping analysis kept separate from circuit transpilation."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any

from openfermion import FermionOperator, hermitian_conjugated, jordan_wigner
from qiskit.quantum_info import SparsePauliOp

N_QUBITS_EOM = 14
N_IP = 10
N_DIP = {"A1": 30, "A2": 26, "B1": 28, "B2": 28}
N_CSR = {"A1": 14, "A2": 4, "B1": 6, "B2": 12}
MATRIX_OPERATOR_EVALUATIONS = 3244
TRANSITION_OPERATOR_EVALUATIONS = 43896


def _qiskit_pauli_label(term: tuple[tuple[int, str], ...]) -> str:
    symbols = ["I"] * N_QUBITS_EOM
    for qubit, symbol in term:
        symbols[N_QUBITS_EOM - 1 - int(qubit)] = str(symbol)
    return "".join(symbols)


def _qwc_group_count(paulis: set[str]) -> int:
    return len(SparsePauliOp(sorted(paulis)).group_commuting(qubit_wise=True)) if paulis else 0


def _build_pauli_sets(
    full_fermion: FermionOperator,
    spatial_irrep_ids: Sequence[int],
) -> tuple[set[str], dict[str, set[str]], dict[str, int]]:
    expected_irreps = ("A1", "A1", "B2", "A1", "B1", "A1", "B2")
    irrep_names = {0: "A1", 1: "A2", 2: "B1", 3: "B2"}
    labels = tuple(irrep_names[int(value)] for value in spatial_irrep_ids)
    if labels != expected_irreps:
        raise RuntimeError(f"unexpected H2O orbital irreps: {labels}")

    full_qubit = jordan_wigner(full_fermion)
    full_qubit.compress()
    hamiltonian_paulis = {_qiskit_pauli_label(term) for term in full_qubit.terms if term}

    orbital_irrep_ids = tuple(int(value) for value in spatial_irrep_ids)
    transition_paulis = {irrep: set() for irrep in N_DIP}
    counted_components = Counter()
    for p_alpha in range(2, N_QUBITS_EOM, 2):
        p_beta = p_alpha + 1
        for q_alpha in range(2, N_QUBITS_EOM, 2):
            operator = FermionOperator()
            if p_alpha != q_alpha:
                operator += FermionOperator(f"0^ {p_alpha} {q_alpha}")
            operator += FermionOperator(f"1^ {p_beta} {q_alpha}")

            irrep_id = (
                orbital_irrep_ids[0]
                ^ orbital_irrep_ids[p_alpha // 2]
                ^ orbital_irrep_ids[q_alpha // 2]
            )
            irrep = irrep_names[irrep_id]
            counted_components[irrep] += 1
            adjoint = hermitian_conjugated(operator)
            for hermitian_operator in (operator + adjoint, (-1.0j) * (operator - adjoint)):
                qubit_operator = jordan_wigner(hermitian_operator)
                qubit_operator.compress()
                transition_paulis[irrep].update(
                    _qiskit_pauli_label(term) for term in qubit_operator.terms if term
                )

    counted = {irrep: int(counted_components[irrep]) for irrep in N_DIP}
    if counted != N_CSR:
        raise RuntimeError(f"unexpected symmetry-resolved Auger components: {counted}")
    return hamiltonian_paulis, transition_paulis, counted


def _measurement_rows(
    hamiltonian_paulis: set[str],
    transition_paulis: dict[str, set[str]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    hamiltonian_groups = _qwc_group_count(hamiltonian_paulis)
    detail = [
        {
            "stage": "ip_dip_hamiltonian",
            "irrep": "all",
            "prepared_state_instances": MATRIX_OPERATOR_EVALUATIONS,
            "unique_nonidentity_pauli_strings": len(hamiltonian_paulis),
            "qwc_groups": hamiltonian_groups,
            "pauli_string_state_pairs": MATRIX_OPERATOR_EVALUATIONS * len(hamiltonian_paulis),
            "qwc_measurement_settings": MATRIX_OPERATOR_EVALUATIONS * hamiltonian_groups,
        }
    ]

    all_transition_paulis = set().union(*transition_paulis.values())
    detail.append(
        {
            "stage": "transition_rdm_ip_diagonals",
            "irrep": "all",
            "prepared_state_instances": N_IP,
            "unique_nonidentity_pauli_strings": len(all_transition_paulis),
            "qwc_groups": _qwc_group_count(all_transition_paulis),
            "pauli_string_state_pairs": N_IP * len(all_transition_paulis),
            "qwc_measurement_settings": N_IP * _qwc_group_count(all_transition_paulis),
        }
    )
    for irrep in N_DIP:
        prepared_states = N_DIP[irrep] + 2 * N_IP * N_DIP[irrep]
        paulis = transition_paulis[irrep]
        groups = _qwc_group_count(paulis)
        detail.append(
            {
                "stage": "transition_rdm_dip_and_cross",
                "irrep": irrep,
                "prepared_state_instances": prepared_states,
                "unique_nonidentity_pauli_strings": len(paulis),
                "qwc_groups": groups,
                "pauli_string_state_pairs": prepared_states * len(paulis),
                "qwc_measurement_settings": prepared_states * groups,
            }
        )

    transition_detail = detail[1:]
    transition_pairs = sum(int(row["pauli_string_state_pairs"]) for row in transition_detail)
    transition_settings = sum(int(row["qwc_measurement_settings"]) for row in transition_detail)
    summary = [
        {
            "metric": "operator_level_expectations",
            "ip_dip_hamiltonian": MATRIX_OPERATOR_EVALUATIONS,
            "transition_rdm": TRANSITION_OPERATOR_EVALUATIONS,
            "total": MATRIX_OPERATOR_EVALUATIONS + TRANSITION_OPERATOR_EVALUATIONS,
        },
        {
            "metric": "nonidentity_pauli_string_state_pairs",
            "ip_dip_hamiltonian": detail[0]["pauli_string_state_pairs"],
            "transition_rdm": transition_pairs,
            "total": int(detail[0]["pauli_string_state_pairs"]) + transition_pairs,
        },
        {
            "metric": "qwc_measurement_settings",
            "ip_dip_hamiltonian": detail[0]["qwc_measurement_settings"],
            "transition_rdm": transition_settings,
            "total": int(detail[0]["qwc_measurement_settings"]) + transition_settings,
        },
    ]
    return detail, summary


def build_measurement_metrics(
    *,
    full_fermion: FermionOperator,
    spatial_irrep_ids: Sequence[int],
) -> dict[str, Any]:
    """Return all measurement-grouping values used by the public artifacts."""

    hamiltonian_paulis, transition_paulis, components = _build_pauli_sets(
        full_fermion,
        spatial_irrep_ids,
    )
    detail, summary = _measurement_rows(hamiltonian_paulis, transition_paulis)
    return {
        "hamiltonian_nonidentity_pauli_strings": len(hamiltonian_paulis),
        "hamiltonian_qwc_groups": _qwc_group_count(hamiltonian_paulis),
        "auger_components_by_irrep": components,
        "auger_unique_pauli_strings_by_irrep": {
            irrep: len(paulis) for irrep, paulis in transition_paulis.items()
        },
        "auger_qwc_groups_by_irrep": {
            irrep: _qwc_group_count(paulis) for irrep, paulis in transition_paulis.items()
        },
        "detail": detail,
        "summary": summary,
    }


__all__ = ["build_measurement_metrics"]
