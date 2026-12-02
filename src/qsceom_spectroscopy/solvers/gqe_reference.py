"""GQE checkpoint reference provider for solver-independent q-sc-EOM."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from qsceom_spectroscopy.errors import InputValidationError
from qsceom_spectroscopy.flow.reference_state import PreparedReferenceState
from qsceom_spectroscopy.solvers.quantum_reference import (
    PreparedQuantumReference,
    configure_cudaq_target,
    resolve_matrix_backend,
)

if TYPE_CHECKING:
    from qsceom_spectroscopy.flow.molecule_setup import MoleculeSetup
    from qsceom_spectroscopy.flow.orbital_space import OrbitalSpace
    from qsceom_spectroscopy.run_config import RunConfig
    from qsceom_spectroscopy.solvers.quantum_hamiltonians import QuantumHamiltonians


def _verify_reference_hamiltonian(
    *,
    path: str,
    training_inputs: dict[str, Any],
    hamiltonians: QuantumHamiltonians,
    orbital_space: OrbitalSpace,
    tolerance: float,
) -> dict[str, object]:
    """Compare a saved training Hamiltonian with the generated reference space.

    Pauli coefficients, qubit/electron metadata, and the frozen-orbital mapping
    must agree within ``tolerance``.  The identity offset is also compared when
    it is present in the saved artifact.  A compact set of comparison
    diagnostics is returned for export with the workflow result.
    """

    from openfermion import freeze_orbitals, jordan_wigner

    from qsceom_spectroscopy.utils.pauli import qubit_operator_to_pauli_dict

    reference_terms: dict[str, complex] = {}
    for pauli, coefficient in training_inputs["hamiltonian"]:
        reference_terms[pauli] = reference_terms.get(pauli, 0j) + complex(coefficient)

    occupied_spin_orbitals = [
        2 * spatial_orbital + spin
        for spatial_orbital in orbital_space.frozen_core_spatial_orbitals
        for spin in (0, 1)
    ]
    generated_fermion = freeze_orbitals(
        hamiltonians.full_fermion,
        occupied=occupied_spin_orbitals,
    )
    generated_qubit = jordan_wigner(generated_fermion)
    generated_qubit.compress()
    generated_terms = {
        pauli: complex(coefficient)
        for pauli, coefficient in qubit_operator_to_pauli_dict(
            generated_qubit,
            hamiltonians.reference_qubit_count,
        ).items()
    }

    identity = "I" * hamiltonians.reference_qubit_count
    reference_has_identity = identity in reference_terms
    reference_constant = reference_terms.pop(identity, 0.0)
    generated_constant = generated_terms.pop(identity, 0.0)
    reference_keys = set(reference_terms)
    generated_keys = set(generated_terms)
    missing = sorted(reference_keys - generated_keys)
    unexpected = sorted(generated_keys - reference_keys)
    coefficient_errors = [
        abs(reference_terms[key] - generated_terms[key]) for key in reference_keys & generated_keys
    ]
    max_coefficient_error = max(coefficient_errors, default=0.0)
    constant_error = abs(reference_constant - generated_constant)
    passed = (
        not missing
        and not unexpected
        and max_coefficient_error <= tolerance
        and (not reference_has_identity or constant_error <= tolerance)
    )
    if not passed:
        raise InputValidationError(
            "Generated reference Hamiltonian does not match the GQE checkpoint: "
            f"missing={len(missing)}, unexpected={len(unexpected)}, "
            f"max coefficient error={max_coefficient_error:.3e}, "
            f"constant error={constant_error:.3e}"
        )
    return {
        "path": Path(path).name,
        "source": "gqe_checkpoint",
        "term_count": len(reference_terms),
        "max_coefficient_error": float(max_coefficient_error),
        "constant_error": float(constant_error),
        "reference_has_identity": reference_has_identity,
        "passed": True,
    }


class GQEReferenceProvider:
    """Load, validate, and embed an optimized GQE Pauli-rotation circuit."""

    solver_name = "gqe"
    display_name = "GQE"

    def __init__(self, checkpoint: dict[str, Any] | None = None):
        self.checkpoint = checkpoint

    def prepare(
        self,
        *,
        molecule_setup: MoleculeSetup,
        orbital_space: OrbitalSpace,
        hamiltonians: QuantumHamiltonians,
        config: RunConfig,
    ) -> PreparedQuantumReference:
        """Load, validate, and embed a trained GQE circuit for q-sc-EOM.

        Validate the checkpoint's orbital partition and embed its selected
        circuit in the full interleaved spin-orbital register.
        """

        from qsceom_spectroscopy.qsceom.reference_unitary import GQEReferenceUnitary
        from qsceom_spectroscopy.solvers.gqe_checkpoint import checkpoint_ansatz

        reference_config = config.reference_state
        checkpoint_path = reference_config.gqe_checkpoint_path
        if checkpoint_path is None or self.checkpoint is None:
            raise InputValidationError("GQE reference preparation requires a loaded GQE checkpoint")
        active_ansatz = checkpoint_ansatz(self.checkpoint)
        training_inputs = self.checkpoint["training_inputs"]
        circuit_electrons = training_inputs["num_electrons"]

        frozen = tuple(int(index) for index in orbital_space.frozen_core_spatial_orbitals)
        if frozen != tuple(range(len(frozen))):
            raise InputValidationError(
                "GQE requires frozen core orbitals to be a contiguous prefix"
            )

        print(f"\n[Reference] Preparing {self.display_name} circuit state...")
        configure_cudaq_target(reference_config)
        backend = resolve_matrix_backend(
            reference_config,
            qubit_count=hamiltonians.full_qubit_count,
        )
        if not active_ansatz.rotations:
            raise InputValidationError("GQE circuit must contain at least one rotation")
        if active_ansatz.n_qubits != hamiltonians.reference_qubit_count:
            raise InputValidationError(
                "GQE circuit qubit count does not match the reference space: "
                f"circuit={active_ansatz.n_qubits}, "
                f"reference={hamiltonians.reference_qubit_count}"
            )
        if int(circuit_electrons) != hamiltonians.reference_electron_count:
            raise InputValidationError(
                "GQE circuit electron count does not match the reference space"
            )
        if (
            tuple(training_inputs["active_spatial_orbitals"]) != orbital_space.reference_active_spatial_orbitals
            or tuple(training_inputs["frozen_occupied_spatial_orbitals"]) != frozen
        ):
            raise InputValidationError("GQE checkpoint orbital partition does not match the configured space")
        for index, pauli in enumerate(active_ansatz.pauli_strings):
            if len(pauli) != hamiltonians.reference_qubit_count:
                raise InputValidationError(
                    f"GQE rotation {index} has width {len(pauli)}, expected "
                    f"{hamiltonians.reference_qubit_count}"
                )

        full_ansatz = active_ansatz.extend_with_core_identities(2 * len(frozen))
        if full_ansatz.n_qubits != hamiltonians.full_qubit_count:
            raise InputValidationError(
                "Core-extended GQE circuit does not match the full molecular space"
            )
        print(f"  {self.display_name} rotations: {len(full_ansatz.rotations)}; q-sc-EOM matrix backend: {backend}")

        # Converted replay artifacts retain the original independent checks.
        hamiltonian_verification = None
        if active_ansatz.best_energy is not None:
            hamiltonian_verification = _verify_reference_hamiltonian(
                path=checkpoint_path,
                training_inputs=training_inputs,
                hamiltonians=hamiltonians,
                orbital_space=orbital_space,
                tolerance=reference_config.verify_energy_tolerance_hartree,
            )

        unitary = GQEReferenceUnitary(
            theta_opt=full_ansatz.angles,
            pauli_strings=full_ansatz.pauli_strings,
            electron_count=hamiltonians.full_electron_count,
            qubit_count=hamiltonians.full_qubit_count,
            matrix_backend=backend,
        )
        energy_hartree = float(unitary.observe_reference(hamiltonians.full_spin))
        training_energy = active_ansatz.best_energy
        energy_difference = None
        if training_energy is not None:
            energy_difference = abs(energy_hartree - float(training_energy))
            if energy_difference > reference_config.verify_energy_tolerance_hartree:
                raise InputValidationError(
                    "GQE circuit energy does not match its training metadata: "
                    f"computed={energy_hartree:.12f} Ha, "
                    f"metadata={float(training_energy):.12f} Ha, "
                    f"difference={energy_difference:.3e} Ha"
                )
        print(f"  Reference energy: {energy_hartree:.10f} Ha")

        state = PreparedReferenceState(
            solver_name=self.solver_name,
            reference_energy_hartree=energy_hartree,
            reference_active_spatial_orbital_count=len(
                orbital_space.reference_active_spatial_orbitals
            ),
            reference_active_electron_counts=(
                int(orbital_space.reference_active_electron_counts[0]),
                int(orbital_space.reference_active_electron_counts[1]),
            ),
            reference_rdm1_spatial=None,
            solver_state_payload=None,
        )
        orbital_checkpoint = {"path": str(Path(checkpoint_path).resolve()), "source": "gqe_checkpoint"}
        checkpoint_energy = self.checkpoint.get("best_energy")
        return PreparedQuantumReference(
            state=state,
            unitary=unitary,
            reference_irrep_label=reference_config.target_ground_state_irrep,
            diagnostics={
                "matrix_backend": backend,
                "orbital_checkpoint": orbital_checkpoint,
                "checkpoint_path": Path(checkpoint_path).name,
                "checkpoint_best_energy_fp32_hartree": (
                    float(checkpoint_energy) if checkpoint_energy is not None else None
                ),
                "rotation_count": len(full_ansatz.rotations),
                "training_energy_hartree": training_energy,
                "computed_energy_hartree": energy_hartree,
                "energy_difference_hartree": energy_difference,
                "hamiltonian_verification": hamiltonian_verification,
            },
        )


__all__ = ["GQEReferenceProvider"]
