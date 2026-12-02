"""Solver-independent q-sc-EOM engine for quantum XPS calculations."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from qsceom_spectroscopy.flow import (
    ChannelStateSet,
    EomStateSet,
    IrrepStateBlock,
    MoleculeSetup,
    OrbitalSpace,
    validate_eom_state_set,
)
from qsceom_spectroscopy.run_config import XpsEomConfig
from qsceom_spectroscopy.types import HARTREE_TO_EV, Excitation

if TYPE_CHECKING:
    from qsceom_spectroscopy.solvers.quantum_hamiltonians import QuantumHamiltonians
    from qsceom_spectroscopy.solvers.quantum_reference import PreparedQuantumReference


@dataclass(frozen=True)
class XpsElectronicResult:
    """Core-ionized states produced from one prepared quantum reference."""

    eom_states: EomStateSet


def _generate_core_ip_excitations(*args, **kwargs):
    from qsceom_spectroscopy.spectroscopy.auger_excitations import (
        generate_core_ip_excitations,
    )

    return generate_core_ip_excitations(*args, **kwargs)


def _classify_excitations(
    excitations: Sequence[Excitation],
    molecule_setup: MoleculeSetup,
) -> dict[str, list[Excitation]]:
    if not molecule_setup.use_symmetry:
        return {"A": list(excitations)}

    from qsceom_spectroscopy.chemistry.symmetry_utils import classify_excitations

    return classify_excitations(
        excitations,
        molecule_setup.spatial_irrep_labels_full,
        str(molecule_setup.point_group),
        spin_orbitals=True,
        ordering="interleaved",
    )


def _compute_hamiltonian_matrix(hamiltonian, unitary, excitations) -> np.ndarray:
    from qsceom_spectroscopy.qsceom.generic_matrix import (
        compute_m_matrix_with_unitary,
    )

    matrix, _, _, _ = compute_m_matrix_with_unitary(
        hamiltonian,
        unitary,
        excitations,
        phase_ij=math.pi / 2,
    )
    return np.asarray(matrix, dtype=complex)


def _validate_context(
    molecule_setup: MoleculeSetup,
    orbital_space: OrbitalSpace,
    hamiltonians: QuantumHamiltonians,
    reference: PreparedQuantumReference,
) -> None:
    spatial_orbital_count = int(molecule_setup.full_spatial_orbital_count)
    expected_qubits = 2 * spatial_orbital_count
    expected_electrons = sum(int(value) for value in molecule_setup.electron_counts_full)
    if molecule_setup.electron_counts_full[0] != molecule_setup.electron_counts_full[1]:
        raise ValueError("quantum XPS currently requires a closed-shell reference")
    if int(hamiltonians.full_qubit_count) != expected_qubits:
        raise ValueError("full Hamiltonian qubit count does not match MoleculeSetup")
    if int(hamiltonians.full_electron_count) != expected_electrons:
        raise ValueError("full Hamiltonian electron count does not match MoleculeSetup")
    if molecule_setup.use_symmetry:
        from qsceom_spectroscopy.chemistry.symmetry_utils import irrep_name_from_id

        expected_reference_irrep = irrep_name_from_id(
            str(molecule_setup.point_group or "C1"),
            0,
        )
        reference_irrep = getattr(reference, "reference_irrep_label", None)
        if reference_irrep != expected_reference_irrep:
            raise ValueError(
                "quantum XPS currently requires a totally symmetric reference: "
                f"expected {expected_reference_irrep!r}, got {reference_irrep!r}"
            )
    if tuple(orbital_space.eom_active_spatial_orbitals) != tuple(range(spatial_orbital_count)):
        raise ValueError("quantum XPS q-sc-EOM requires restore_frozen_core_for_eom=true")

    core_orbital = int(orbital_space.core_hole_spatial_orbital)
    if core_orbital not in orbital_space.frozen_core_spatial_orbitals:
        raise ValueError("XPS core_hole_spatial_orbital must be frozen in the reference")
    if 2 * core_orbital + 1 >= expected_electrons:
        raise ValueError("XPS core_hole_spatial_orbital must be doubly occupied")

    unitary_qubits = getattr(reference.unitary, "qubit_count", None)
    unitary_electrons = getattr(reference.unitary, "electron_count", None)
    if unitary_qubits is not None and int(unitary_qubits) != expected_qubits:
        raise ValueError("reference unitary and full Hamiltonian use different qubit spaces")
    if unitary_electrons is not None and int(unitary_electrons) != expected_electrons:
        raise ValueError("reference unitary and full Hamiltonian use different electron counts")


def _selected_irrep_blocks(
    buckets: dict[str, list[Excitation]],
    *,
    target_irreps: tuple[str, ...],
) -> tuple[tuple[str, tuple[Excitation, ...]], ...]:
    requested = set(target_irreps)
    selected = tuple(
        (irrep, tuple(excitations))
        for irrep, excitations in sorted(buckets.items())
        if excitations and (not requested or irrep in requested)
    )
    if not selected:
        available = sorted(irrep for irrep, excitations in buckets.items() if excitations)
        raise ValueError(
            "no core IP excitation blocks are available for requested irreps "
            f"{sorted(requested)!r}; available irreps: {available!r}"
        )
    return selected


def _solve_core_ip(
    *,
    molecule_setup: MoleculeSetup,
    orbital_space: OrbitalSpace,
    hamiltonians: QuantumHamiltonians,
    reference: PreparedQuantumReference,
    config: XpsEomConfig,
) -> EomStateSet:
    """Solve symmetry-resolved core-IP q-sc-EOM blocks for XPS.

    The 1h/2h1p operators use interleaved spin-orbital indices, and returned
    state energies are absolute electronic energies in Hartree.
    """

    electron_count = int(hamiltonians.full_electron_count)
    qubit_count = int(hamiltonians.full_qubit_count)
    frozen_spin_orbitals = {
        2 * int(spatial_orbital) + spin
        for spatial_orbital in orbital_space.frozen_core_spatial_orbitals
        for spin in (0, 1)
    }
    core_spin_orbitals = [
        2 * int(orbital_space.core_hole_spatial_orbital),
        2 * int(orbital_space.core_hole_spatial_orbital) + 1,
    ]
    occupied_valence = [
        spin_orbital
        for spin_orbital in range(electron_count)
        if spin_orbital not in frozen_spin_orbitals
    ]
    virtual_spin_orbitals = list(range(electron_count, qubit_count))
    one_hole, two_hole_one_particle = _generate_core_ip_excitations(
        core_spin_orbitals,
        occupied_valence,
        virtual_spin_orbitals,
        include_1h=True,
        include_2h1p=config.include_2h1p,
        mz_filter=0.5,
    )
    excitations = tuple(one_hole) + tuple(two_hole_one_particle)
    if not excitations:
        raise ValueError("XPS core IP excitation space is empty")

    buckets = _classify_excitations(excitations, molecule_setup)
    selected_buckets = _selected_irrep_blocks(
        buckets,
        target_irreps=config.target_irreps if molecule_setup.use_symmetry else (),
    )
    print(
        f"  Core IP excitations: {len(excitations)} "
        f"(1h={len(one_hole)}, 2h1p={len(two_hole_one_particle)})"
    )

    state_blocks: list[IrrepStateBlock] = []
    for irrep_label, irrep_excitations in selected_buckets:
        print(f"  [IP:{irrep_label}] {len(irrep_excitations)} excitations")
        matrix = _compute_hamiltonian_matrix(
            hamiltonians.full_spin,
            reference.unitary,
            irrep_excitations,
        )
        matrix = 0.5 * (matrix + matrix.conjugate().T)
        energies, eigenvectors = np.linalg.eigh(matrix)
        state_count = min(int(config.core_ionized_state_count), len(energies))
        energies = np.asarray(energies[:state_count], dtype=float)
        eigenvectors = np.asarray(eigenvectors[:, :state_count], dtype=complex)
        state_blocks.append(
            IrrepStateBlock(
                irrep_label=irrep_label,
                excitation_operators=irrep_excitations,
                state_energies_hartree=energies,
                eigenvectors=eigenvectors,
                spin_labels=tuple("Doublet" for _ in energies),
                spin_multiplicities=tuple(2 for _ in energies),
            )
        )
        if state_count:
            binding_energy_ev = (
                float(energies[0]) - float(reference.reference_energy_hartree)
            ) * HARTREE_TO_EV
            print(f"    Lowest IP: {binding_energy_ev:.2f} eV")

    eom_states = EomStateSet(
        channels=(
            ChannelStateSet(
                channel_label="core_ionized",
                electron_count_change=-1,
                active_spatial_orbitals=orbital_space.eom_active_spatial_orbitals,
                state_blocks=tuple(state_blocks),
            ),
        )
    )
    validate_eom_state_set(eom_states)
    return eom_states


class XpsQsceomEngine:
    """Run quantum XPS from a reference prepared by either VQE or GQE."""

    def run(
        self,
        *,
        molecule_setup: MoleculeSetup,
        orbital_space: OrbitalSpace,
        hamiltonians: QuantumHamiltonians,
        reference: PreparedQuantumReference,
        config: XpsEomConfig,
    ) -> XpsElectronicResult:
        """Solve the configured core-ionized IP q-sc-EOM state manifold."""

        _validate_context(molecule_setup, orbital_space, hamiltonians, reference)
        if config.core_ionized_state_count <= 0:
            raise ValueError("core_ionized_state_count must be positive")

        print("=" * 70)
        print("Common XPS q-sc-EOM pipeline")
        print(f"Reference solver: {reference.state.solver_name}")
        print("=" * 70)
        return XpsElectronicResult(
            eom_states=_solve_core_ip(
                molecule_setup=molecule_setup,
                orbital_space=orbital_space,
                hamiltonians=hamiltonians,
                reference=reference,
                config=config,
            )
        )


__all__ = ["XpsElectronicResult", "XpsQsceomEngine"]
