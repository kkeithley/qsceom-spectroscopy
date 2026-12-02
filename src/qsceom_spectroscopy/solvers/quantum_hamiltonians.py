"""Canonical quantum Hamiltonians shared by VQE, GQE, and q-sc-EOM."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import cudaq
    from openfermion import FermionOperator

    from qsceom_spectroscopy.flow.molecule_setup import MoleculeSetup
    from qsceom_spectroscopy.flow.orbital_space import OrbitalSpace


@dataclass(frozen=True)
class QuantumHamiltonians:
    """Full-space and reference-active Hamiltonians in one canonical MO basis."""

    full_fermion: FermionOperator
    full_spin: cudaq.SpinOperator
    reference_spin: cudaq.SpinOperator
    full_qubit_count: int
    reference_qubit_count: int
    full_electron_count: int
    reference_electron_count: int
    reference_fermion: FermionOperator | None = None

    def __post_init__(self) -> None:
        if self.full_qubit_count <= 0 or self.reference_qubit_count <= 0:
            raise ValueError("Hamiltonian qubit counts must be positive")
        if self.full_electron_count < 0 or self.reference_electron_count < 0:
            raise ValueError("Hamiltonian electron counts must be non-negative")
        if self.full_electron_count > self.full_qubit_count:
            raise ValueError("full_electron_count exceeds full_qubit_count")
        if self.reference_electron_count > self.reference_qubit_count:
            raise ValueError("reference_electron_count exceeds reference_qubit_count")


def _spin_hamiltonian(fermion_hamiltonian, *, qubit_count: int):
    from openfermion import jordan_wigner

    from qsceom_spectroscopy.utils.pauli import (
        build_cudaq_hamiltonian,
        qubit_operator_to_pauli_dict,
    )

    qubit_hamiltonian = jordan_wigner(fermion_hamiltonian)
    qubit_hamiltonian.compress()
    pauli_terms = qubit_operator_to_pauli_dict(qubit_hamiltonian, qubit_count)
    identity = pauli_terms.get("I" * qubit_count, 0.0)
    return build_cudaq_hamiltonian(pauli_terms, constant_energy=identity)


def build_quantum_hamiltonians(
    molecule_setup: MoleculeSetup,
    orbital_space: OrbitalSpace,
) -> QuantumHamiltonians:
    """Build both Hamiltonians from the SCF basis stored in ``MoleculeSetup``.

    The OpenFermion molecular object is attached to the already-computed PySCF
    mean field by :func:`build_molecule_setup`; it must never originate from a
    second SCF calculation.
    """

    from openfermion import get_fermion_operator

    openfermion_molecule = molecule_setup.openfermion_molecule
    if openfermion_molecule is None:
        raise ValueError(
            "MoleculeSetup has no canonical OpenFermion data; build it with "
            "build_openfermion_molecule=True"
        )

    canonical_orbitals = np.asarray(
        openfermion_molecule.canonical_orbitals,
        dtype=float,
    )
    shared_orbitals = np.asarray(molecule_setup.mo_coefficients, dtype=float)
    if canonical_orbitals.shape != shared_orbitals.shape or not np.allclose(
        canonical_orbitals,
        shared_orbitals,
        rtol=0.0,
        atol=1.0e-12,
    ):
        raise ValueError("OpenFermion and MoleculeSetup must use the same canonical MO basis")

    full_qubit_count = 2 * int(molecule_setup.full_spatial_orbital_count)
    reference_qubit_count = 2 * len(orbital_space.reference_active_spatial_orbitals)
    full_electron_count = int(sum(molecule_setup.electron_counts_full))
    reference_electron_count = int(sum(orbital_space.reference_active_electron_counts))

    full_molecular_hamiltonian = openfermion_molecule.get_molecular_hamiltonian()
    full_fermion = get_fermion_operator(full_molecular_hamiltonian)

    reference_molecular_hamiltonian = openfermion_molecule.get_molecular_hamiltonian(
        occupied_indices=list(orbital_space.frozen_core_spatial_orbitals),
        active_indices=list(orbital_space.reference_active_spatial_orbitals),
    )
    reference_fermion = get_fermion_operator(reference_molecular_hamiltonian)

    return QuantumHamiltonians(
        full_fermion=full_fermion,
        reference_fermion=reference_fermion,
        full_spin=_spin_hamiltonian(full_fermion, qubit_count=full_qubit_count),
        reference_spin=_spin_hamiltonian(
            reference_fermion,
            qubit_count=reference_qubit_count,
        ),
        full_qubit_count=full_qubit_count,
        reference_qubit_count=reference_qubit_count,
        full_electron_count=full_electron_count,
        reference_electron_count=reference_electron_count,
    )


__all__ = ["QuantumHamiltonians", "build_quantum_hamiltonians"]
