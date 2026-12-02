#!/usr/bin/env python3
"""Reproduce the compiled reference-circuit metrics used by the manuscript."""

from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import cudaq
import numpy as np
from measurement_resources import build_measurement_metrics
from openfermion import __version__ as openfermion_version
from pyscf import __version__ as pyscf_version
from qiskit import QuantumCircuit
from qiskit import __version__ as qiskit_version
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit.transpiler import CouplingMap
from rustworkx import __version__ as rustworkx_version

from qsceom_spectroscopy import load_run_config
from qsceom_spectroscopy.flow import build_molecule_setup, build_orbital_space
from qsceom_spectroscopy.qsceom.reference_unitary import (
    GQEReferenceUnitary,
    ReferenceUnitary,
    UCCSDReferenceUnitary,
)
from qsceom_spectroscopy.solvers.gqe_checkpoint import checkpoint_ansatz, load_gqe_checkpoint
from qsceom_spectroscopy.solvers.qiskit_transpilation import (
    TranspilationSettings,
    build_verified_qiskit_circuit,
    qiskit_energy_expectation,
    qiskit_hamiltonian,
    transpiled_counts,
)
from qsceom_spectroscopy.solvers.quantum_hamiltonians import build_quantum_hamiltonians

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[2]

GQE_CHECKPOINT_PATH = PROJECT_ROOT / "examples/h2o-auger-gqe/input/artifacts/last.ckpt"
VQE_PARAMETERS_PATH = PROJECT_ROOT / "examples/h2o-auger-vqe/input/artifacts/vqe_parameters.json"
VQE_CONFIG_PATH = PROJECT_ROOT / "examples/h2o-auger-vqe/input/config.yaml"
VQE_COMPILATION_PATH = HERE / "vqe_compilation_sequence.json"

SETTINGS = TranspilationSettings(
    basis_gates=("rz", "sx", "x", "cx"),
    optimization_level=3,
    seed=2749185631,
)
TARGETS = {
    "all_to_all_12": "synthetic fully connected 12-qubit coupling map",
    "bidirectional_linear_12": (
        "synthetic bidirectional 12-qubit linear nearest-neighbour coupling map"
    ),
}


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"expected JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    rows = list(rows)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _reference_unitaries() -> dict[str, ReferenceUnitary]:
    vqe = _read_json(VQE_PARAMETERS_PATH)
    checkpoint = load_gqe_checkpoint(str(GQE_CHECKPOINT_PATH))
    ansatz = checkpoint_ansatz(checkpoint)
    gqe = checkpoint["training_inputs"]
    return {
        "VQE": UCCSDReferenceUnitary(
            theta_opt=[float(value) for value in vqe["theta_opt"]],
            singles_flat=[int(value) for value in vqe["singles_flat"]],
            doubles_flat=[int(value) for value in vqe["doubles_flat"]],
            n_singles=int(vqe["n_singles"]),
            n_doubles=int(vqe["n_doubles"]),
            electron_count=int(vqe["electron_count_frozen"]),
            qubit_count=int(vqe["qubit_count_frozen"]),
        ),
        "GQE": GQEReferenceUnitary(
            theta_opt=ansatz.angles,
            pauli_strings=ansatz.pauli_strings,
            electron_count=int(gqe["num_electrons"]),
            qubit_count=int(gqe["num_qubits"]),
        ),
    }


def _manuscript_vqe_circuit(unitary: ReferenceUnitary) -> QuantumCircuit:
    """Retain the exact ordered Pauli expansion used for the manuscript table."""

    data = _read_json(VQE_COMPILATION_PATH)
    circuit = QuantumCircuit(int(data["num_qubits"]), name="VQE-manuscript")
    for qubit in range(int(data["num_electrons"])):
        circuit.x(qubit)
    for rotation in data["rotations"]:
        operator = SparsePauliOp.from_list(
            [(rotation["pauli"][::-1], float(rotation["coefficient"]))]
        )
        circuit.append(
            PauliEvolutionGate(operator, time=float(rotation["time"])), circuit.qubits
        )
    reference = np.asarray(unitary.reference_statevector(), dtype=complex)
    candidate = np.asarray(Statevector.from_instruction(circuit.decompose()).data)
    overlap = np.vdot(reference, candidate)
    if abs(overlap) == 0 or np.max(
        np.abs(reference - candidate * overlap.conjugate() / abs(overlap))
    ) > 1.0e-10:
        raise RuntimeError("Manuscript VQE compilation sequence differs from CUDA-Q")
    return circuit


def _coupling_map(target: str, qubit_count: int) -> CouplingMap | None:
    if target == "all_to_all_12":
        # The manuscript's fully connected case has no layout/routing constraint.
        return None
    if target == "bidirectional_linear_12":
        return CouplingMap.from_line(qubit_count, bidirectional=True)
    raise ValueError(f"unknown transpilation target: {target}")


def _compiled_rows(
    unitaries: dict[str, ReferenceUnitary],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, int]], dict[str, Any]]:
    circuits = {}
    logical_metrics = {}
    for method, unitary in unitaries.items():
        circuits[method], logical_metrics[method.lower()] = build_verified_qiskit_circuit(
            unitary,
            verify_statevector=True,
        )
        if method == "VQE":
            circuits[method] = _manuscript_vqe_circuit(unitary)

    rows = []
    for target in TARGETS:
        for method, circuit in circuits.items():
            logical = logical_metrics[method.lower()]
            compiled = transpiled_counts(
                circuit,
                coupling_map=_coupling_map(target, circuit.num_qubits),
                settings=SETTINGS,
            )
            rows.append(
                {
                    "method": method,
                    "target": target,
                    "basis_gates": " ".join(SETTINGS.basis_gates),
                    "optimization_level": SETTINGS.optimization_level,
                    "seed_transpiler": SETTINGS.seed,
                    "layout_method": SETTINGS.layout_method,
                    "routing_method": SETTINGS.routing_method,
                    **{f"logical_{name}": value for name, value in logical.items()},
                    **{f"transpiled_{name}": value for name, value in compiled.items()},
                }
            )
    return rows, logical_metrics, circuits


def _molecular_context() -> tuple[Any, Any, Any]:
    config = load_run_config(str(VQE_CONFIG_PATH))
    molecule = build_molecule_setup(
        geometry=config.molecule.geometry,
        basis=config.molecule.basis,
        charge=config.molecule.charge,
        multiplicity=config.molecule.multiplicity,
        use_symmetry=config.orbital_space.use_symmetry,
        point_group=config.orbital_space.point_group,
        build_openfermion_molecule=True,
    )
    orbitals = build_orbital_space(
        full_spatial_orbital_count=molecule.full_spatial_orbital_count,
        electron_counts_full=molecule.electron_counts_full,
        mo_occupation_numbers=molecule.mo_occupation_numbers,
        spatial_irrep_labels_full=molecule.spatial_irrep_labels_full,
        frozen_core_spatial_orbitals=config.orbital_space.frozen_core_spatial_orbitals,
        core_hole_spatial_orbital=config.orbital_space.core_hole_spatial_orbital,
        restore_frozen_core_for_eom=config.orbital_space.restore_frozen_core_for_eom,
    )
    hamiltonians = build_quantum_hamiltonians(molecule, orbitals)
    return config, molecule, hamiltonians


def _vqe_energy_validation(
    unitary: ReferenceUnitary,
    qiskit_circuit: Any,
    *,
    config: Any,
    hamiltonians: Any,
) -> dict[str, Any]:
    """Check the saved VQE energy with equivalent CUDA-Q and Qiskit operators."""

    qiskit_operator = qiskit_hamiltonian(
        hamiltonians.reference_fermion,
        qubit_count=hamiltonians.reference_qubit_count,
    )

    saved = float(_read_json(VQE_PARAMETERS_PATH)["E_vqe"])
    cudaq_energy = float(unitary.observe_reference(hamiltonians.reference_spin))
    qiskit_energy = qiskit_energy_expectation(qiskit_circuit, qiskit_operator)
    tolerance = float(config.reference_state.verify_energy_tolerance_hartree)
    errors = {
        "cudaq_minus_saved_hartree": cudaq_energy - saved,
        "qiskit_minus_saved_hartree": qiskit_energy - saved,
        "qiskit_minus_cudaq_hartree": qiskit_energy - cudaq_energy,
    }
    if max(abs(error) for error in errors.values()) > tolerance:
        raise RuntimeError(f"VQE reference-energy validation failed: {errors}")
    stored_decimals = 10
    return {
        "energies_agree": True,
        "stored_decimal_places": stored_decimals,
        "saved_energy_hartree": round(saved, stored_decimals),
        "cudaq_energy_hartree": round(cudaq_energy, stored_decimals),
        "qiskit_energy_hartree": round(qiskit_energy, stored_decimals),
        "qiskit_pauli_term_count": int(qiskit_operator.size),
        "tolerance_hartree": tolerance,
    }


def _target_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    metrics = {}
    for target, description in TARGETS.items():
        circuits = {
            row["method"].lower(): {
                key.removeprefix("transpiled_"): value
                for key, value in row.items()
                if key.startswith("transpiled_")
            }
            for row in rows
            if row["target"] == target
        }
        vqe = circuits["vqe"]
        gqe = circuits["gqe"]
        metrics[target] = {
            "description": description,
            "target_type": "synthetic_reference",
            "circuits": circuits,
            "gqe_total_gate_reduction_percent": 100.0 * (1.0 - gqe["total"] / vqe["total"]),
            "gqe_cx_reduction_percent": 100.0 * (1.0 - gqe["cx"] / vqe["cx"]),
            "gqe_depth_reduction_percent": 100.0 * (1.0 - gqe["depth"] / vqe["depth"]),
        }
    return metrics


def _routing_sensitivity(targets: dict[str, Any]) -> dict[str, Any]:
    all_to_all = targets["all_to_all_12"]["circuits"]
    linear = targets["bidirectional_linear_12"]["circuits"]
    return {
        method: {
            **{
                f"linear_minus_all_to_all_{metric}": linear[method][metric]
                - all_to_all[method][metric]
                for metric in ("depth", "one_qubit", "two_qubit", "total", "cx")
            },
            **{
                f"linear_overhead_relative_to_all_to_all_{metric}_percent": 100.0
                * (linear[method][metric] / all_to_all[method][metric] - 1.0)
                for metric in ("depth", "one_qubit", "two_qubit", "total", "cx")
            },
        }
        for method in ("vqe", "gqe")
    }


def main() -> None:
    cudaq.set_target("qpp-cpu")
    unitaries = _reference_unitaries()
    rows, logical_metrics, circuits = _compiled_rows(unitaries)
    targets = _target_metrics(rows)
    config, molecule, hamiltonians = _molecular_context()
    measurement = build_measurement_metrics(
        full_fermion=hamiltonians.full_fermion,
        spatial_irrep_ids=molecule.spatial_irrep_ids_full,
    )
    vqe_energy = _vqe_energy_validation(
        unitaries["VQE"],
        circuits["VQE"],
        config=config,
        hamiltonians=hamiltonians,
    )

    _write_csv(HERE / "transpiled_gate_counts.csv", rows)
    _write_csv(HERE / "pauli_grouping_by_stage.csv", measurement["detail"])
    _write_csv(HERE / "pauli_measurement_counts.csv", measurement["summary"])

    summary = {
        "schema_version": 4,
        "qiskit_version": qiskit_version,
        "rustworkx_version": rustworkx_version,
        "openfermion_version": openfermion_version,
        "pyscf_version": pyscf_version,
        "input_sha256": {
            str(GQE_CHECKPOINT_PATH.relative_to(PROJECT_ROOT)): _sha256(GQE_CHECKPOINT_PATH),
            str(VQE_PARAMETERS_PATH.relative_to(PROJECT_ROOT)): _sha256(VQE_PARAMETERS_PATH),
            str(VQE_CONFIG_PATH.relative_to(PROJECT_ROOT)): _sha256(VQE_CONFIG_PATH),
            str(VQE_COMPILATION_PATH.relative_to(PROJECT_ROOT)): _sha256(VQE_COMPILATION_PATH),
        },
        "source_circuit_validation": {
            "authority": "production CUDA-Q reference kernels",
            "qiskit_construction": "operator-level PauliEvolutionGate",
            "vqe_pauli_order": "archived exact Clifford-frame expansion used for the manuscript",
            "reference_statevectors_match": True,
            "transpiled_statevectors_match": True,
            "statevector_max_abs_tolerance": 1.0e-10,
            "vqe_energy": vqe_energy,
        },
        "transpilation": {
            "basis_gates": list(SETTINGS.basis_gates),
            "optimization_level": SETTINGS.optimization_level,
            "seed_transpiler": SETTINGS.seed,
            "seed_optimization_performed": False,
            "layout_method": SETTINGS.layout_method,
            "routing_method": SETTINGS.routing_method,
            "metric_weighting": "unweighted unit count per basis operation",
            "rz_counted_as_gate": True,
            "gate_durations_assigned": False,
            "calibration_data_assigned": False,
            "error_rates_assigned": False,
            "logical_circuits": logical_metrics,
            "targets": targets,
            "routing_sensitivity": _routing_sensitivity(targets),
        },
        "measurement_grouping": {
            "analysis_mode": "offline_classical_resource_analysis",
            "used_for_reported_spectra": False,
            "reported_spectrum_expectation_mode": "noiseless_statevector",
            "mapping": "Jordan-Wigner",
            "identity_terms_measured": False,
            "grouping": "Qiskit SparsePauliOp.group_commuting(qubit_wise=True)",
            "minimum_group_count_guaranteed": False,
            "merge_policy": (
                "identical Pauli strings are consolidated across all observables "
                "evaluated on the same prepared state before QWC grouping"
            ),
            **measurement,
            "excluded": [
                "shot allocation and target statistical uncertainty",
                "observable variances and covariances",
                "measurement-basis gate counts",
                "q-sc-EOM excitation and superposition state-preparation overhead",
                "S^2 and orbital-number diagnostic matrices",
            ],
        },
    }
    (HERE / "hardware_aware_metrics.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote verified resource metrics under {HERE}")


if __name__ == "__main__":
    main()
