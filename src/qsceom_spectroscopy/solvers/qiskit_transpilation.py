"""Operator-level Qiskit construction and transpilation of reference circuits."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit.transpiler import CouplingMap

from qsceom_spectroscopy.qsceom.reference_unitary import (
    GQEReferenceUnitary,
    ReferenceUnitary,
    UCCSDReferenceUnitary,
)


@dataclass(frozen=True)
class TranspilationSettings:
    """Compiler choices that define the reported synthetic-target metrics."""

    basis_gates: tuple[str, ...]
    optimization_level: int
    seed: int
    layout_method: str = "sabre"
    routing_method: str = "sabre"


def qiskit_hamiltonian(
    fermion_hamiltonian: object,
    *,
    qubit_count: int,
) -> SparsePauliOp:
    """Convert an OpenFermion Hamiltonian to Qiskit's Pauli ordering."""

    from openfermion import jordan_wigner

    qubit_hamiltonian = jordan_wigner(fermion_hamiltonian)
    qubit_hamiltonian.compress()
    terms = []
    for term, coefficient in qubit_hamiltonian.terms.items():
        label = ["I"] * int(qubit_count)
        for qubit, pauli in term:
            label[int(qubit_count) - 1 - int(qubit)] = str(pauli)
        terms.append(("".join(label), complex(coefficient)))
    return SparsePauliOp.from_list(terms)


def qiskit_energy_expectation(
    circuit: QuantumCircuit,
    hamiltonian: SparsePauliOp,
    *,
    imaginary_tolerance: float = 1.0e-10,
) -> float:
    """Evaluate a Hermitian Hamiltonian on a Qiskit statevector."""

    state = Statevector.from_instruction(_basis_circuit(circuit))
    value = complex(state.expectation_value(hamiltonian))
    if abs(value.imag) > imaginary_tolerance:
        raise RuntimeError(f"Hamiltonian expectation has imaginary part {value.imag:.3e}")
    return float(value.real)


_DOUBLE_EXCITATION_BLOCKS = (
    ("X", "X", "X", "Y", 1.0),
    ("X", "X", "Y", "X", 1.0),
    ("X", "Y", "X", "X", -1.0),
    ("X", "Y", "Y", "Y", 1.0),
    ("Y", "X", "Y", "Y", 1.0),
    ("Y", "X", "X", "X", -1.0),
    ("Y", "Y", "X", "Y", -1.0),
    ("Y", "Y", "Y", "X", -1.0),
)


def _append_pauli_rotation(
    circuit: QuantumCircuit,
    pauli_by_qubit: dict[int, str],
    *,
    time: float,
) -> None:
    label = ["I"] * circuit.num_qubits
    for qubit, symbol in pauli_by_qubit.items():
        label[circuit.num_qubits - 1 - int(qubit)] = symbol
    operator = SparsePauliOp.from_list([("".join(label), 1.0)])
    circuit.append(PauliEvolutionGate(operator, time=float(time)), circuit.qubits)


def _build_uccsd_circuit(unitary: UCCSDReferenceUnitary) -> QuantumCircuit:
    """Expand UCCSD in the exact Clifford-frame Pauli order of CUDA-Q."""

    circuit = QuantumCircuit(int(unitary.qubit_count), name="VQE-UCCSD")
    for qubit in range(int(unitary.electron_count)):
        circuit.x(qubit)

    theta_index = 0
    for index in range(int(unitary.n_singles)):
        p_occ, q_virt = (int(v) for v in unitary.singles_flat[2 * index : 2 * index + 2])
        if p_occ >= q_virt:
            raise ValueError(
                f"CUDA-Q single_excitation requires p_occ < q_virt, got ({p_occ}, {q_virt})"
            )
        theta = float(unitary.theta_opt[theta_index])
        theta_index += 1

        parity = {qubit: "Z" for qubit in range(p_occ + 1, q_virt)}
        _append_pauli_rotation(
            circuit,
            {**parity, p_occ: "Y", q_virt: "X"},
            time=0.25 * theta,
        )
        _append_pauli_rotation(
            circuit,
            {**parity, p_occ: "X", q_virt: "Y"},
            time=-0.25 * theta,
        )

    for index in range(int(unitary.n_doubles)):
        p_occ, q_occ, r_virt, s_virt = (
            int(v) for v in unitary.doubles_flat[4 * index : 4 * index + 4]
        )
        theta = float(unitary.theta_opt[theta_index])
        theta_index += 1

        if (p_occ < q_occ) and (r_virt < s_virt):
            i_occ, j_occ, a_virt, b_virt = p_occ, q_occ, r_virt, s_virt
        elif (p_occ > q_occ) and (r_virt > s_virt):
            i_occ, j_occ, a_virt, b_virt = q_occ, p_occ, s_virt, r_virt
        elif (p_occ < q_occ) and (r_virt > s_virt):
            i_occ, j_occ, a_virt, b_virt = p_occ, q_occ, s_virt, r_virt
            theta *= -1.0
        elif (p_occ > q_occ) and (r_virt < s_virt):
            i_occ, j_occ, a_virt, b_virt = q_occ, p_occ, r_virt, s_virt
            theta *= -1.0
        else:
            raise ValueError(
                "CUDA-Q double_excitation_opt requires distinct occupied and virtual pairs"
            )
        if j_occ >= a_virt:
            raise ValueError(
                "CUDA-Q double_excitation_opt requires max(occupied) < min(virtual), "
                f"got ({i_occ}, {j_occ}, {a_virt}, {b_virt})"
            )

        parity = {
            **{qubit: "Z" for qubit in range(i_occ + 1, j_occ)},
            **{qubit: "Z" for qubit in range(a_virt + 1, b_virt)},
        }
        for pa, pb, pc, pd, sign in _DOUBLE_EXCITATION_BLOCKS:
            _append_pauli_rotation(
                circuit,
                {**parity, i_occ: pa, j_occ: pb, a_virt: pc, b_virt: pd},
                time=sign * 0.0625 * theta,
            )
    return circuit


def _build_gqe_circuit(unitary: GQEReferenceUnitary) -> QuantumCircuit:
    circuit = QuantumCircuit(int(unitary.qubit_count), name="GQE")
    for qubit in range(int(unitary.electron_count)):
        circuit.x(qubit)

    for pauli, angle in zip(unitary.pauli_strings, unitary.theta_opt, strict=True):
        operator = SparsePauliOp.from_list([(str(pauli)[::-1], 1.0)])
        # Canonical CUDA-Q layers are exp(+i theta P); Qiskit evolves exp(-i t P).
        qiskit_time = -float(angle)
        circuit.append(
            PauliEvolutionGate(operator, time=qiskit_time),
            circuit.qubits,
        )
    return circuit


def circuit_counts(circuit: QuantumCircuit) -> dict[str, int]:
    """Return the flat count schema used by the published CSV."""

    gates = Counter(instruction.operation.name for instruction in circuit.data)
    arities = Counter(len(instruction.qubits) for instruction in circuit.data)
    return {
        "depth": int(circuit.depth()),
        "one_qubit": int(arities[1]),
        "two_qubit": int(arities[2]),
        "total": int(circuit.size()),
        **{name: int(gates[name]) for name in ("cx", "h", "rx", "rz", "sx", "x")},
    }


def _statevector_error(reference: np.ndarray, candidate: np.ndarray) -> float:
    overlap = np.vdot(reference, candidate)
    if abs(overlap) == 0.0:
        return float("inf")
    aligned = candidate * overlap.conjugate() / abs(overlap)
    return float(np.max(np.abs(reference - aligned)))


def _basis_circuit(circuit: QuantumCircuit) -> QuantumCircuit:
    """Expand Pauli evolutions before statevector evaluation."""

    return transpile(
        circuit,
        basis_gates=["rz", "sx", "x", "cx"],
        optimization_level=0,
    )


def _permute_logical_to_physical(
    statevector: np.ndarray,
    logical_to_physical: list[int],
) -> np.ndarray:
    """Apply Qiskit's final logical-to-physical layout to a statevector."""

    permuted = np.zeros_like(statevector)
    for logical_index, amplitude in enumerate(statevector):
        physical_index = 0
        for logical_qubit, physical_qubit in enumerate(logical_to_physical):
            physical_index |= ((logical_index >> logical_qubit) & 1) << physical_qubit
        permuted[physical_index] = amplitude
    return permuted


def build_verified_qiskit_circuit(
    unitary: ReferenceUnitary,
    *,
    verify_statevector: bool = True,
    tolerance: float = 1.0e-10,
) -> tuple[QuantumCircuit, dict[str, int]]:
    """Build an operator-level circuit and compare it with the production state."""

    if isinstance(unitary, UCCSDReferenceUnitary):
        circuit = _build_uccsd_circuit(unitary)
    elif isinstance(unitary, GQEReferenceUnitary):
        circuit = _build_gqe_circuit(unitary)
    else:
        raise TypeError(f"unsupported reference unitary: {type(unitary).__name__}")

    if verify_statevector:
        reference = np.asarray(unitary.reference_statevector(), dtype=complex)
        candidate = np.asarray(Statevector.from_instruction(_basis_circuit(circuit)).data)
        error = _statevector_error(reference, candidate)
        if error > tolerance:
            raise RuntimeError(
                f"Qiskit reference state differs from CUDA-Q by {error:.3e} > {tolerance:.3e}"
            )
    return circuit, unitary.logical_resource_counts()


def transpiled_counts(
    circuit: QuantumCircuit,
    *,
    coupling_map: CouplingMap | None,
    settings: TranspilationSettings,
    verify_statevector: bool = True,
    tolerance: float = 1.0e-10,
) -> dict[str, int]:
    """Compile one verified circuit and return its resource counts."""

    compiled = transpile(
        circuit,
        basis_gates=list(settings.basis_gates),
        coupling_map=coupling_map,
        optimization_level=settings.optimization_level,
        seed_transpiler=settings.seed,
        layout_method=settings.layout_method,
        routing_method=settings.routing_method,
    )
    unexpected = set(compiled.count_ops()) - set(settings.basis_gates)
    if unexpected:
        raise RuntimeError(f"unexpected transpiled gates: {sorted(unexpected)}")
    if verify_statevector:
        reference = np.asarray(Statevector.from_instruction(_basis_circuit(circuit)).data)
        mapping = compiled.layout.final_index_layout() if compiled.layout is not None else None
        if mapping is not None:
            reference = _permute_logical_to_physical(reference, mapping)
        candidate = np.asarray(Statevector.from_instruction(compiled).data)
        error = _statevector_error(reference, candidate)
        if error > tolerance:
            raise RuntimeError(
                "transpiled statevector differs from its source circuit by "
                f"{error:.3e} > {tolerance:.3e}"
            )
    return circuit_counts(compiled)


__all__ = [
    "TranspilationSettings",
    "build_verified_qiskit_circuit",
    "circuit_counts",
    "qiskit_energy_expectation",
    "qiskit_hamiltonian",
    "transpiled_counts",
]
