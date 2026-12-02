"""Utility helpers for Pauli-string based CUDA-Q circuit construction."""

from __future__ import annotations


def qubit_operator_to_pauli_dict(qubit_op, n_qubits: int) -> dict[str, float]:
    """Convert OpenFermion QubitOperator to dictionary with PAULI string format."""
    hamiltonian_dict = {}

    for term, coeff in qubit_op.terms.items():
        pauli_list = ["I"] * n_qubits
        for qubit, pauli in term:
            pauli_list[qubit] = pauli
        pauli_str = "".join(pauli_list)

        if isinstance(coeff, complex):
            coeff = coeff.real if abs(coeff.imag) < 1e-10 else coeff

        hamiltonian_dict[pauli_str] = float(coeff)

    return hamiltonian_dict


def build_cudaq_hamiltonian(ham_dict: dict[str, float], constant_energy: float = 0.0):
    """Convert Hamiltonian dictionary to cudaq.SpinOperator."""
    from cudaq import spin

    n_qubits = len(list(ham_dict.keys())[0])
    identity_key = "I" * n_qubits

    hamiltonian = None

    if abs(constant_energy) > 1e-10:
        hamiltonian = constant_energy * spin.i(0)

    for pauli_str, coeff in ham_dict.items():
        if pauli_str == identity_key:
            continue

        term_op = coeff
        for qubit, pauli in enumerate(pauli_str):
            if pauli == "X":
                term_op = term_op * spin.x(qubit)
            elif pauli == "Y":
                term_op = term_op * spin.y(qubit)
            elif pauli == "Z":
                term_op = term_op * spin.z(qubit)

        if hamiltonian is None:
            hamiltonian = term_op
        else:
            hamiltonian = hamiltonian + term_op

    return hamiltonian


def extend_pauli_string_with_core(pauli_str: str, n_core_qubits: int = 2) -> str:
    """Extend Pauli string by adding identity operators for core qubits."""
    return "I" * n_core_qubits + pauli_str
