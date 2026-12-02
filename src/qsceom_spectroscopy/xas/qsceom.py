"""Solver-independent q-sc-EOM engine for quantum XAS calculations.

VQE and GQE differ only in how they prepare the reference unitary.  This
module consumes that common unitary boundary and implements the shared core
EE-EOM and reference-to-excited-state transition 1-RDM stages.
"""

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
    TransitionRdm1,
    TransitionRdm1Block,
    validate_eom_state_set,
    validate_transition_rdm1,
)
from qsceom_spectroscopy.run_config import XasEomConfig
from qsceom_spectroscopy.types import HARTREE_TO_EV, Excitation

if TYPE_CHECKING:
    from qsceom_spectroscopy.qsceom.reference_unitary import ReferenceUnitary
    from qsceom_spectroscopy.solvers.quantum_hamiltonians import QuantumHamiltonians
    from qsceom_spectroscopy.solvers.quantum_reference import PreparedQuantumReference


@dataclass(frozen=True)
class XasElectronicResult:
    """Solver-independent electronic data consumed by the XAS workflow."""

    eom_states: EomStateSet
    transition_rdm1: TransitionRdm1


@dataclass(frozen=True)
class _SolvedBlock:
    irrep_label: str
    excitations: tuple[Excitation, ...]
    energies_hartree: np.ndarray
    eigenvectors: np.ndarray


def _generate_core_ee_excitations(*args, **kwargs):
    from qsceom_spectroscopy.qsceom.excitation_generators import (
        generate_core_ee_excitations,
    )

    return generate_core_ee_excitations(*args, **kwargs)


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
        compute_hermitian_operator_matrices_with_unitary,
    )

    matrices = compute_hermitian_operator_matrices_with_unitary(
        [hamiltonian],
        unitary,
        excitations,
        phase_ij=math.pi / 2,
    )
    return np.asarray(matrices[0], dtype=complex)


def _compute_spin_transition_rdm1(
    eigenvectors: np.ndarray,
    unitary: ReferenceUnitary,
    excitations: Sequence[Excitation],
    spin_orbitals: Sequence[int],
) -> np.ndarray:
    from qsceom_spectroscopy.qsceom.rdm.one_body_transition_rdm import (
        compute_reference_transition_1rdm_nonhermitian_with_unitary,
    )

    return np.asarray(
        compute_reference_transition_1rdm_nonhermitian_with_unitary(
            eigenvectors,
            unitary,
            excitations,
            spin_orbitals=spin_orbitals,
            phase_ij=math.pi / 2,
        ),
        dtype=complex,
    )


def _validate_context(
    molecule_setup: MoleculeSetup,
    orbital_space: OrbitalSpace,
    hamiltonians: QuantumHamiltonians,
    reference: PreparedQuantumReference,
) -> None:
    spatial_orbital_count = int(molecule_setup.full_spatial_orbital_count)
    expected_qubits = 2 * spatial_orbital_count
    electron_counts = tuple(int(value) for value in molecule_setup.electron_counts_full)
    expected_electrons = sum(electron_counts)
    if electron_counts[0] != electron_counts[1]:
        raise ValueError("quantum XAS currently requires a closed-shell reference")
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
        if reference_irrep is None:
            raise ValueError("quantum XAS reference must declare its irrep")
        if str(reference_irrep) != expected_reference_irrep:
            raise ValueError(
                "quantum XAS currently requires a totally symmetric reference: "
                f"expected {expected_reference_irrep!r}, got {reference_irrep!r}"
            )
    if tuple(orbital_space.eom_active_spatial_orbitals) != tuple(range(spatial_orbital_count)):
        raise ValueError("quantum XAS q-sc-EOM requires restore_frozen_core_for_eom=true")

    core_orbital = int(orbital_space.core_hole_spatial_orbital)
    if core_orbital not in orbital_space.frozen_core_spatial_orbitals:
        raise ValueError("XAS core_hole_spatial_orbital must be frozen in the reference")
    if 2 * core_orbital + 1 >= expected_electrons:
        raise ValueError("XAS core_hole_spatial_orbital must be doubly occupied")

    unitary_qubits = getattr(reference.unitary, "qubit_count", None)
    unitary_electrons = getattr(reference.unitary, "electron_count", None)
    if unitary_qubits is not None and int(unitary_qubits) != expected_qubits:
        raise ValueError("reference unitary and full Hamiltonian use different qubit spaces")
    if unitary_electrons is not None and int(unitary_electrons) != expected_electrons:
        raise ValueError("reference unitary and full Hamiltonian use different electron counts")


def _selected_irrep_blocks(
    buckets: dict[str, list[Excitation]],
    *,
    requested_irreps: tuple[str, ...],
    use_symmetry: bool,
) -> tuple[tuple[str, tuple[Excitation, ...]], ...]:
    requested = set(requested_irreps)
    selected = tuple(
        (irrep, tuple(buckets[irrep]))
        for irrep in sorted(buckets)
        if buckets[irrep] and (not use_symmetry or irrep in requested)
    )
    if not selected:
        available = sorted(irrep for irrep, values in buckets.items() if values)
        raise ValueError(
            "no core EE excitation blocks are available for requested irreps "
            f"{sorted(requested)!r}; available irreps: {available!r}"
        )
    return selected


def _solve_core_ee_blocks(
    *,
    molecule_setup: MoleculeSetup,
    orbital_space: OrbitalSpace,
    hamiltonians: QuantumHamiltonians,
    reference: PreparedQuantumReference,
    options: XasEomConfig,
) -> tuple[_SolvedBlock, ...]:
    """Solve symmetry-resolved core-EE q-sc-EOM Hamiltonian blocks.

    Excitations use interleaved spin-orbital indices.  Each returned block holds
    the enabled singles/doubles basis, absolute energies in Hartree, and
    eigenvectors whose columns follow the energy order.
    """

    electron_count = int(hamiltonians.full_electron_count)
    qubit_count = int(hamiltonians.full_qubit_count)
    core_spatial_orbital = int(orbital_space.core_hole_spatial_orbital)
    core_spin_orbitals = [
        2 * core_spatial_orbital,
        2 * core_spatial_orbital + 1,
    ]
    frozen_spin_orbitals = {
        2 * int(spatial_orbital) + spin
        for spatial_orbital in orbital_space.frozen_core_spatial_orbitals
        for spin in (0, 1)
    }
    occupied_valence = [
        spin_orbital
        for spin_orbital in range(electron_count)
        if spin_orbital not in frozen_spin_orbitals
    ]
    virtual_spin_orbitals = list(range(electron_count, qubit_count))
    singles, doubles = _generate_core_ee_excitations(
        core=core_spin_orbitals,
        occupied=occupied_valence,
        virtual=virtual_spin_orbitals,
        include_singles=options.include_singles,
        include_doubles=options.include_doubles,
    )
    excitations = tuple(singles) + tuple(doubles)
    if not excitations:
        raise ValueError("XAS core EE excitation space is empty")

    buckets = _classify_excitations(excitations, molecule_setup)
    selected_buckets = _selected_irrep_blocks(
        buckets,
        requested_irreps=options.target_irreps,
        use_symmetry=bool(molecule_setup.use_symmetry),
    )

    print(
        f"  Core EE excitations: {len(excitations)} "
        f"(singles={len(singles)}, doubles={len(doubles)})"
    )
    solved: list[_SolvedBlock] = []
    for irrep_label, irrep_excitations in selected_buckets:
        print(f"  [EE:{irrep_label}] {len(irrep_excitations)} excitations")
        matrix = _compute_hamiltonian_matrix(
            hamiltonians.full_spin,
            reference.unitary,
            irrep_excitations,
        )
        matrix = 0.5 * (matrix + matrix.conjugate().T)
        energies, eigenvectors = np.linalg.eigh(matrix)
        state_count = min(int(options.state_count), len(energies))
        energies = np.asarray(energies[:state_count], dtype=float)
        eigenvectors = np.asarray(eigenvectors[:, :state_count], dtype=complex)
        solved.append(
            _SolvedBlock(
                irrep_label=irrep_label,
                excitations=irrep_excitations,
                energies_hartree=energies,
                eigenvectors=eigenvectors,
            )
        )
        if state_count:
            excitation_energy_ev = (
                float(energies[0]) - float(reference.reference_energy_hartree)
            ) * HARTREE_TO_EV
            print(f"    Lowest EE: {excitation_energy_ev:.2f} eV")

    return tuple(solved)


def _build_eom_states(
    orbital_space: OrbitalSpace,
    blocks: tuple[_SolvedBlock, ...],
) -> EomStateSet:
    state_blocks = tuple(
        IrrepStateBlock(
            irrep_label=block.irrep_label,
            excitation_operators=block.excitations,
            state_energies_hartree=block.energies_hartree,
            eigenvectors=block.eigenvectors,
            spin_labels=tuple("Unknown" for _ in block.energies_hartree),
            spin_multiplicities=tuple(None for _ in block.energies_hartree),
        )
        for block in blocks
    )
    eom_states = EomStateSet(
        channels=(
            ChannelStateSet(
                channel_label="core_excited",
                electron_count_change=0,
                active_spatial_orbitals=orbital_space.eom_active_spatial_orbitals,
                state_blocks=state_blocks,
            ),
        )
    )
    validate_eom_state_set(eom_states)
    return eom_states


def _compute_transition_rdm1(
    *,
    molecule_setup: MoleculeSetup,
    orbital_space: OrbitalSpace,
    reference: PreparedQuantumReference,
    blocks: tuple[_SolvedBlock, ...],
) -> TransitionRdm1:
    """Build spin-summed spatial transition 1-RDMs for core-excited states.

    Each block value array has shape ``(n_states, n_active, n_active)`` in
    ``orbital_space.eom_active_spatial_orbitals`` order.
    """

    spatial_orbital_count = int(molecule_setup.full_spatial_orbital_count)
    alpha_spin_orbitals = tuple(range(0, 2 * spatial_orbital_count, 2))
    beta_spin_orbitals = tuple(range(1, 2 * spatial_orbital_count, 2))

    transition_blocks: list[TransitionRdm1Block] = []
    for block in blocks:
        gamma_alpha = _compute_spin_transition_rdm1(
            block.eigenvectors,
            reference.unitary,
            block.excitations,
            alpha_spin_orbitals,
        )
        gamma_beta = _compute_spin_transition_rdm1(
            block.eigenvectors,
            reference.unitary,
            block.excitations,
            beta_spin_orbitals,
        )
        values = gamma_alpha + gamma_beta
        expected_shape = (
            len(block.energies_hartree),
            spatial_orbital_count,
            spatial_orbital_count,
        )
        if values.shape != expected_shape:
            raise ValueError(
                f"transition 1-RDM for {block.irrep_label!r} has shape "
                f"{values.shape}, expected {expected_shape}"
            )
        transition_blocks.append(
            TransitionRdm1Block(
                irrep_label=block.irrep_label,
                state_energies_hartree=block.energies_hartree,
                values=np.asarray(values, dtype=complex),
            )
        )

    transition_rdm1 = TransitionRdm1(
        source_label="reference_state",
        target_label="core_excited",
        active_spatial_orbitals=orbital_space.eom_active_spatial_orbitals,
        blocks=tuple(transition_blocks),
    )
    validate_transition_rdm1(transition_rdm1)
    return transition_rdm1


class XasQsceomEngine:
    """Run common quantum XAS stages for any prepared reference unitary."""

    def run(
        self,
        *,
        molecule_setup: MoleculeSetup,
        orbital_space: OrbitalSpace,
        hamiltonians: QuantumHamiltonians,
        reference: PreparedQuantumReference,
        config: XasEomConfig,
    ) -> XasElectronicResult:
        """Solve core-EE states and construct transition one-body RDMs.

        All energies remain absolute electronic energies in Hartree.  Transition
        matrices use the EOM-active spatial-orbital order.
        """

        _validate_context(molecule_setup, orbital_space, hamiltonians, reference)
        if config.state_count <= 0:
            raise ValueError("state_count must be positive")
        if not config.target_irreps:
            raise ValueError("target_irreps must not be empty")
        if not config.include_singles and not config.include_doubles:
            raise ValueError("at least one of include_singles/include_doubles must be true")

        print("=" * 70)
        print("Common XAS q-sc-EOM pipeline")
        print(f"Reference solver: {reference.state.solver_name}")
        print("=" * 70)

        blocks = _solve_core_ee_blocks(
            molecule_setup=molecule_setup,
            orbital_space=orbital_space,
            hamiltonians=hamiltonians,
            reference=reference,
            options=config,
        )
        eom_states = _build_eom_states(orbital_space, blocks)
        transition_rdm1 = _compute_transition_rdm1(
            molecule_setup=molecule_setup,
            orbital_space=orbital_space,
            reference=reference,
            blocks=blocks,
        )
        return XasElectronicResult(
            eom_states=eom_states,
            transition_rdm1=transition_rdm1,
        )


__all__ = ["XasElectronicResult", "XasQsceomEngine"]
