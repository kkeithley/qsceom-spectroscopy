"""Solver-independent q-sc-EOM engine for quantum RAES calculations."""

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
    StateLocator,
    TransitionRdm2,
    TransitionRdm2Block,
    validate_eom_state_set,
    validate_transition_rdm2,
)
from qsceom_spectroscopy.run_config import RaesEomConfig
from qsceom_spectroscopy.types import HARTREE_TO_EV, Excitation

if TYPE_CHECKING:
    from qsceom_spectroscopy.solvers.quantum_hamiltonians import QuantumHamiltonians
    from qsceom_spectroscopy.solvers.quantum_reference import PreparedQuantumReference


@dataclass(frozen=True)
class RaesElectronicResult:
    """Core-excited states, valence-IP states, and their transition 2-RDM."""

    eom_states: EomStateSet
    transition_rdm2: TransitionRdm2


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


def _generate_ip_excitations(*args, **kwargs):
    from qsceom_spectroscopy.qsceom.excitation_generators import generate_ip_excitations

    return generate_ip_excitations(*args, **kwargs)


def _filter_by_mz(excitations, target_mz):
    from qsceom_spectroscopy.spectroscopy.auger_excitations import filter_by_mz

    return filter_by_mz(excitations, target_mz)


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
    from qsceom_spectroscopy.qsceom.generic_matrix import compute_m_matrix_with_unitary

    matrix, _, _, _ = compute_m_matrix_with_unitary(
        hamiltonian,
        unitary,
        excitations,
        phase_ij=math.pi / 2,
    )
    return np.asarray(matrix, dtype=complex)


def _compute_operator_matrices(operators, unitary, excitations) -> list[np.ndarray]:
    from qsceom_spectroscopy.qsceom.generic_matrix import (
        compute_hermitian_operator_matrices_with_unitary,
    )

    return compute_hermitian_operator_matrices_with_unitary(
        operators,
        unitary,
        excitations,
    )


def _build_s2_operator(spatial_orbital_count: int):
    from qsceom_spectroscopy.qsceom.analysis.spin_analysis import build_s2_operator

    operator, _ = build_s2_operator(spatial_orbital_count)
    return operator


def _compute_cross_blocks(operators, unitary, row_excitations, column_excitations):
    from qsceom_spectroscopy.qsceom.generic_matrix import (
        compute_nonhermitian_cross_blocks_with_unitary,
    )

    return compute_nonhermitian_cross_blocks_with_unitary(
        operators,
        unitary,
        row_excitations,
        column_excitations,
    )


def _transform_cross_blocks(blocks, row_eigenvectors, column_eigenvectors):
    from qsceom_spectroscopy.qsceom.generic_matrix import (
        transform_cross_blocks_to_eigenbasis,
    )

    return transform_cross_blocks_to_eigenbasis(
        blocks,
        row_eigenvectors,
        column_eigenvectors,
    )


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
        raise ValueError("quantum RAES currently requires a closed-shell reference")
    if int(hamiltonians.full_qubit_count) != expected_qubits:
        raise ValueError("full Hamiltonian qubit count does not match MoleculeSetup")
    if int(hamiltonians.full_electron_count) != expected_electrons:
        raise ValueError("full Hamiltonian electron count does not match MoleculeSetup")
    if tuple(orbital_space.eom_active_spatial_orbitals) != tuple(range(spatial_orbital_count)):
        raise ValueError("quantum RAES q-sc-EOM requires restore_frozen_core_for_eom=true")

    core_orbital = int(orbital_space.core_hole_spatial_orbital)
    if core_orbital not in orbital_space.frozen_core_spatial_orbitals:
        raise ValueError("RAES core_hole_spatial_orbital must be frozen in the reference")
    if 2 * core_orbital + 1 >= expected_electrons:
        raise ValueError("RAES core_hole_spatial_orbital must be doubly occupied")

    if molecule_setup.use_symmetry:
        from qsceom_spectroscopy.chemistry.symmetry_utils import irrep_name_from_id

        expected_reference_irrep = irrep_name_from_id(
            str(molecule_setup.point_group or "C1"),
            0,
        )
        if reference.reference_irrep_label != expected_reference_irrep:
            raise ValueError(
                "quantum RAES currently requires a totally symmetric reference: "
                f"expected {expected_reference_irrep!r}, "
                f"got {reference.reference_irrep_label!r}"
            )

    unitary_qubits = getattr(reference.unitary, "qubit_count", None)
    unitary_electrons = getattr(reference.unitary, "electron_count", None)
    if unitary_qubits is not None and int(unitary_qubits) != expected_qubits:
        raise ValueError("reference unitary and full Hamiltonian use different qubit spaces")
    if unitary_electrons is not None and int(unitary_electrons) != expected_electrons:
        raise ValueError("reference unitary and full Hamiltonian use different electron counts")


def _solve_blocks(
    *,
    channel_label: str,
    excitation_buckets: dict[str, list[Excitation]],
    hamiltonian,
    reference: PreparedQuantumReference,
    state_count: int,
    s2_operator,
    target_multiplicity: int,
    allowed_multiplicities: tuple[int, ...],
) -> tuple[_SolvedBlock, ...]:
    from qsceom_spectroscopy.auger.spin_policy import (
        purify_spin_sectors,
        spin_expectations,
        spin_labels_from_s2,
    )

    solved: list[_SolvedBlock] = []
    for irrep_label, excitations in sorted(excitation_buckets.items()):
        if not excitations:
            continue
        irrep_excitations = tuple(excitations)
        print(f"  [{channel_label}:{irrep_label}] {len(irrep_excitations)} excitations")
        matrices = _compute_operator_matrices(
            [hamiltonian, s2_operator],
            reference.unitary,
            irrep_excitations,
        )
        matrix = np.asarray(matrices[0], dtype=complex)
        matrix = 0.5 * (matrix + matrix.conjugate().T)
        s2_matrix = np.asarray(matrices[1], dtype=complex)
        s2_matrix = 0.5 * (s2_matrix + s2_matrix.conjugate().T)
        energies, eigenvectors = purify_spin_sectors(
            matrix,
            s2_matrix,
            allowed_multiplicities=allowed_multiplicities,
        )
        s2_values = spin_expectations(s2_matrix, eigenvectors)
        _spin_labels, multiplicities = spin_labels_from_s2(
            s2_values,
            allowed_multiplicities=allowed_multiplicities,
        )
        selected_indices = [
            index
            for index, multiplicity in enumerate(multiplicities)
            if multiplicity == int(target_multiplicity)
        ][: int(state_count)]
        if not selected_indices:
            continue
        selected_count = len(selected_indices)
        selected_energies = np.asarray(energies[selected_indices], dtype=float)
        selected_vectors = np.asarray(eigenvectors[:, selected_indices], dtype=complex)
        solved.append(
            _SolvedBlock(
                irrep_label=irrep_label,
                excitations=irrep_excitations,
                energies_hartree=selected_energies,
                eigenvectors=selected_vectors,
            )
        )
        if selected_count:
            gap_ev = (
                float(selected_energies[0]) - float(reference.reference_energy_hartree)
            ) * HARTREE_TO_EV
            print(f"    Lowest {channel_label}: {gap_ev:.2f} eV")
    if not solved:
        raise ValueError(f"RAES produced no {channel_label} excitation blocks")
    return tuple(solved)


def _solve_core_ee_blocks(
    *,
    molecule_setup: MoleculeSetup,
    orbital_space: OrbitalSpace,
    hamiltonians: QuantumHamiltonians,
    reference: PreparedQuantumReference,
    config: RaesEomConfig,
) -> tuple[_SolvedBlock, ...]:
    electron_count = int(hamiltonians.full_electron_count)
    qubit_count = int(hamiltonians.full_qubit_count)
    core_spatial_orbital = int(orbital_space.core_hole_spatial_orbital)
    core_spin_orbitals = [2 * core_spatial_orbital, 2 * core_spatial_orbital + 1]
    occupied_valence = [
        spin_orbital
        for spin_orbital in range(electron_count)
        if spin_orbital not in core_spin_orbitals
    ]
    virtual_spin_orbitals = list(range(electron_count, qubit_count))
    singles, doubles = _generate_core_ee_excitations(
        core=core_spin_orbitals,
        occupied=occupied_valence,
        virtual=virtual_spin_orbitals,
        include_singles=True,
        include_doubles=config.include_2h2p,
    )
    excitations = tuple(singles) + tuple(doubles)
    if not excitations:
        raise ValueError("RAES core EE excitation space is empty")
    print(
        f"  Core EE excitations: {len(excitations)} "
        f"(singles={len(singles)}, doubles={len(doubles)})"
    )
    return _solve_blocks(
        channel_label="EE",
        excitation_buckets=_classify_excitations(excitations, molecule_setup),
        hamiltonian=hamiltonians.full_spin,
        reference=reference,
        state_count=config.core_excited_state_count,
        s2_operator=_build_s2_operator(molecule_setup.full_spatial_orbital_count),
        target_multiplicity=1,
        allowed_multiplicities=tuple(range(1, electron_count + 2, 2)),
    )


def _solve_valence_ip_blocks(
    *,
    molecule_setup: MoleculeSetup,
    orbital_space: OrbitalSpace,
    hamiltonians: QuantumHamiltonians,
    reference: PreparedQuantumReference,
    config: RaesEomConfig,
) -> tuple[_SolvedBlock, ...]:
    electron_count = int(hamiltonians.full_electron_count)
    qubit_count = int(hamiltonians.full_qubit_count)
    core_spatial_orbital = int(orbital_space.core_hole_spatial_orbital)
    core_spin_orbitals = {2 * core_spatial_orbital, 2 * core_spatial_orbital + 1}
    occupied_valence = [
        spin_orbital
        for spin_orbital in range(electron_count)
        if spin_orbital not in core_spin_orbitals
    ]
    virtual_spin_orbitals = list(range(electron_count, qubit_count))
    one_hole, two_hole_one_particle = _generate_ip_excitations(
        occupied_valence,
        virtual_spin_orbitals,
        include_1h=True,
        include_2h1p=config.include_2h1p,
    )
    excitations = tuple(_filter_by_mz(one_hole + two_hole_one_particle, 0.5))
    if not excitations:
        raise ValueError("RAES valence IP excitation space is empty after Mz filtering")
    print(
        f"  Valence IP excitations: {len(excitations)} "
        f"(1h={len(one_hole)}, 2h1p={len(two_hole_one_particle)})"
    )
    return _solve_blocks(
        channel_label="IP",
        excitation_buckets=_classify_excitations(excitations, molecule_setup),
        hamiltonian=hamiltonians.full_spin,
        reference=reference,
        state_count=config.valence_ionized_state_count,
        s2_operator=_build_s2_operator(molecule_setup.full_spatial_orbital_count),
        target_multiplicity=2,
        allowed_multiplicities=tuple(range(2, electron_count + 1, 2)),
    )


def _select_core_excited_state(
    *,
    molecule_setup: MoleculeSetup,
    config: RaesEomConfig,
    blocks: tuple[_SolvedBlock, ...],
) -> tuple[_SolvedBlock, int]:
    block_by_irrep = {block.irrep_label: block for block in blocks}
    requested_irrep = config.selected_core_excited_irrep
    if requested_irrep is None:
        default_irrep = "A1" if molecule_setup.use_symmetry else "A"
        if default_irrep in block_by_irrep:
            selected_irrep = default_irrep
        else:
            selected_irrep = min(
                blocks,
                key=lambda block: float(block.energies_hartree[0]),
            ).irrep_label
    else:
        selected_irrep = str(requested_irrep)
    if selected_irrep not in block_by_irrep:
        raise ValueError(
            f"selected_core_excited_irrep {selected_irrep!r} is unavailable; "
            f"available irreps: {sorted(block_by_irrep)!r}"
        )
    selected_block = block_by_irrep[selected_irrep]
    selected_root = int(config.selected_core_excited_root)
    if selected_root < 0 or selected_root >= len(selected_block.energies_hartree):
        raise ValueError(
            f"selected_core_excited_root={selected_root} is out of range for "
            f"irrep {selected_irrep!r}"
        )
    return selected_block, selected_root


def _build_eom_states(
    *,
    orbital_space: OrbitalSpace,
    ee_blocks: tuple[_SolvedBlock, ...],
    ip_blocks: tuple[_SolvedBlock, ...],
    selected_ee_block: _SolvedBlock,
    selected_ee_root: int,
) -> EomStateSet:
    """Package solved core-EE/IP blocks and the selected RAES initial state."""

    eom_states = EomStateSet(
        channels=(
            ChannelStateSet(
                channel_label="core_excited",
                electron_count_change=0,
                active_spatial_orbitals=orbital_space.eom_active_spatial_orbitals,
                state_blocks=tuple(
                    IrrepStateBlock(
                        irrep_label=block.irrep_label,
                        excitation_operators=block.excitations,
                        state_energies_hartree=block.energies_hartree,
                        eigenvectors=block.eigenvectors,
                        spin_labels=tuple("Singlet" for _ in block.energies_hartree),
                        spin_multiplicities=tuple(1 for _ in block.energies_hartree),
                    )
                    for block in ee_blocks
                ),
                selected_state=StateLocator(
                    channel_label="core_excited",
                    irrep_label=selected_ee_block.irrep_label,
                    state_index=selected_ee_root,
                ),
            ),
            ChannelStateSet(
                channel_label="valence_ionized",
                electron_count_change=-1,
                active_spatial_orbitals=orbital_space.eom_active_spatial_orbitals,
                state_blocks=tuple(
                    IrrepStateBlock(
                        irrep_label=block.irrep_label,
                        excitation_operators=block.excitations,
                        state_energies_hartree=block.energies_hartree,
                        eigenvectors=block.eigenvectors,
                        spin_labels=tuple("Doublet" for _ in block.energies_hartree),
                        spin_multiplicities=tuple(2 for _ in block.energies_hartree),
                    )
                    for block in ip_blocks
                ),
            ),
        )
    )
    validate_eom_state_set(eom_states)
    return eom_states


def _required_operator_irrep_names(
    *,
    molecule_setup: MoleculeSetup,
    core_spin_orbital: int,
    valence_spin_orbitals: Sequence[int],
) -> dict[int, str]:
    if not molecule_setup.use_symmetry:
        return {0: "A"}

    from qsceom_spectroscopy.chemistry.symmetry_utils import irrep_name_from_id

    orbital_irrep_ids = molecule_setup.spatial_irrep_ids_full
    core_irrep_id = int(orbital_irrep_ids[int(core_spin_orbital) // 2])
    valence_spatial_orbitals = {int(spin_orbital) // 2 for spin_orbital in valence_spin_orbitals}
    required_ids = {
        core_irrep_id ^ int(orbital_irrep_ids[left]) ^ int(orbital_irrep_ids[right])
        for left in valence_spatial_orbitals
        for right in valence_spatial_orbitals
    }
    group = str(molecule_setup.point_group or "C1")
    return {irrep_id: irrep_name_from_id(group, irrep_id) for irrep_id in sorted(required_ids)}


def _transition_operator_irrep(
    *,
    molecule_setup: MoleculeSetup,
    initial_irrep: str,
    final_irrep: str,
) -> str:
    if not molecule_setup.use_symmetry:
        return "A"

    from qsceom_spectroscopy.chemistry.symmetry_utils import multiply_irrep_labels

    return multiply_irrep_labels(
        str(molecule_setup.point_group or "C1"),
        final_irrep,
        initial_irrep,
    )


def _build_raes_operators(
    *,
    molecule_setup: MoleculeSetup,
    core_spin_orbital: int,
    valence_spin_orbitals: list[int],
    target_irreps: list[str],
):
    from qsceom_spectroscopy.spectroscopy.auger_operators import (
        build_auger_operators_by_irrep,
    )

    return build_auger_operators_by_irrep(
        core_spin_orbital,
        valence_spin_orbitals,
        molecule_setup.spatial_irrep_ids_full,
        _required_operator_irrep_names(
            molecule_setup=molecule_setup,
            core_spin_orbital=core_spin_orbital,
            valence_spin_orbitals=valence_spin_orbitals,
        ),
        target_irreps,
        channel="k2v",
    )


def _gamma_vector_to_spatial_matrix(
    *,
    gamma_vector: np.ndarray,
    index_map: dict[tuple[int, int], int],
    valence_spatial_orbitals: tuple[int, ...],
) -> np.ndarray:
    index_by_spatial = {
        spatial_orbital: index for index, spatial_orbital in enumerate(valence_spatial_orbitals)
    }
    matrix = np.zeros(
        (len(valence_spatial_orbitals), len(valence_spatial_orbitals)),
        dtype=complex,
    )
    for (spin_orbital_r, spin_orbital_s), gamma_index in index_map.items():
        spatial_r = int(spin_orbital_r) // 2
        spatial_s = int(spin_orbital_s) // 2
        if spatial_r not in index_by_spatial or spatial_s not in index_by_spatial:
            continue
        matrix[index_by_spatial[spatial_r], index_by_spatial[spatial_s]] = complex(
            gamma_vector[int(gamma_index)]
        )
    return matrix


def _compute_transition_rdm2(
    *,
    molecule_setup: MoleculeSetup,
    orbital_space: OrbitalSpace,
    reference: PreparedQuantumReference,
    selected_ee_block: _SolvedBlock,
    selected_ee_root: int,
    ip_blocks: tuple[_SolvedBlock, ...],
) -> TransitionRdm2:
    """Build transition matrices from one core-EE root to valence-IP states.

    Each block value array has shape ``(1, n_final, n_valence, n_valence)``.
    Spatial axes follow ``orbital_space.eom_valence_spatial_orbitals`` and
    electronic energies remain in Hartree.
    """

    core_spin_orbital = 2 * int(orbital_space.core_hole_spatial_orbital)
    core_spin_orbitals = {core_spin_orbital, core_spin_orbital + 1}
    valence_spin_orbitals = [
        spin_orbital
        for spin_orbital in range(2 * molecule_setup.full_spatial_orbital_count)
        if spin_orbital not in core_spin_orbitals
    ]
    operator_irrep_by_final = {
        block.irrep_label: _transition_operator_irrep(
            molecule_setup=molecule_setup,
            initial_irrep=selected_ee_block.irrep_label,
            final_irrep=block.irrep_label,
        )
        for block in ip_blocks
    }
    target_irreps = sorted(set(operator_irrep_by_final.values()))
    operators_by_irrep, index_maps_by_irrep = _build_raes_operators(
        molecule_setup=molecule_setup,
        core_spin_orbital=core_spin_orbital,
        valence_spin_orbitals=valence_spin_orbitals,
        target_irreps=target_irreps,
    )

    selected_ee_vectors = selected_ee_block.eigenvectors[:, selected_ee_root : selected_ee_root + 1]
    valence_spatial_orbitals = orbital_space.eom_valence_spatial_orbitals
    transition_blocks: list[TransitionRdm2Block] = []
    for ip_block in ip_blocks:
        operator_irrep = operator_irrep_by_final[ip_block.irrep_label]
        operators = operators_by_irrep.get(operator_irrep, ())
        if not operators:
            continue
        operator_blocks = _compute_cross_blocks(
            operators,
            reference.unitary,
            ip_block.excitations,
            selected_ee_block.excitations,
        )
        gamma = _transform_cross_blocks(
            operator_blocks,
            ip_block.eigenvectors,
            selected_ee_vectors,
        )
        values = np.zeros(
            (
                1,
                len(ip_block.energies_hartree),
                len(valence_spatial_orbitals),
                len(valence_spatial_orbitals),
            ),
            dtype=complex,
        )
        index_map = index_maps_by_irrep[operator_irrep]
        for final_state_index in range(len(ip_block.energies_hartree)):
            values[0, final_state_index] = _gamma_vector_to_spatial_matrix(
                gamma_vector=np.asarray(
                    gamma[final_state_index, 0],
                    dtype=complex,
                ),
                index_map=index_map,
                valence_spatial_orbitals=valence_spatial_orbitals,
            )
        transition_blocks.append(
            TransitionRdm2Block(
                initial_irrep_label=selected_ee_block.irrep_label,
                final_irrep_label=ip_block.irrep_label,
                initial_state_energies_hartree=np.asarray(
                    [selected_ee_block.energies_hartree[selected_ee_root]],
                    dtype=float,
                ),
                final_state_energies_hartree=ip_block.energies_hartree,
                values=values,
                final_state_spin_labels=tuple("Doublet" for _ in ip_block.energies_hartree),
                final_state_spin_multiplicities=tuple(2 for _ in ip_block.energies_hartree),
            )
        )

    if not transition_blocks:
        raise ValueError("RAES q-sc-EOM produced no transition-RDM blocks")
    transition_rdm2 = TransitionRdm2(
        source_label="core_excited",
        target_label="valence_ionized",
        core_hole_spatial_orbital=orbital_space.core_hole_spatial_orbital,
        valence_spatial_orbitals=valence_spatial_orbitals,
        blocks=tuple(transition_blocks),
    )
    validate_transition_rdm2(transition_rdm2)
    return transition_rdm2


class RaesQsceomEngine:
    """Run quantum RAES from one canonical molecule and VQE reference."""

    def run(
        self,
        *,
        molecule_setup: MoleculeSetup,
        orbital_space: OrbitalSpace,
        hamiltonians: QuantumHamiltonians,
        reference: PreparedQuantumReference,
        config: RaesEomConfig,
    ) -> RaesElectronicResult:
        """Solve core-EE/IP states and their RAES transition two-body RDM.

        Energies are retained in Hartree and transition-matrix spatial indices
        follow ``OrbitalSpace.eom_valence_spatial_orbitals``.
        """

        _validate_context(molecule_setup, orbital_space, hamiltonians, reference)
        if config.core_excited_state_count <= 0:
            raise ValueError("core_excited_state_count must be positive")
        if config.valence_ionized_state_count <= 0:
            raise ValueError("valence_ionized_state_count must be positive")

        print("=" * 70)
        print("Common RAES q-sc-EOM pipeline")
        print(f"Reference solver: {reference.state.solver_name}")
        print("=" * 70)
        ee_blocks = _solve_core_ee_blocks(
            molecule_setup=molecule_setup,
            orbital_space=orbital_space,
            hamiltonians=hamiltonians,
            reference=reference,
            config=config,
        )
        ip_blocks = _solve_valence_ip_blocks(
            molecule_setup=molecule_setup,
            orbital_space=orbital_space,
            hamiltonians=hamiltonians,
            reference=reference,
            config=config,
        )
        selected_ee_block, selected_ee_root = _select_core_excited_state(
            molecule_setup=molecule_setup,
            config=config,
            blocks=ee_blocks,
        )
        eom_states = _build_eom_states(
            orbital_space=orbital_space,
            ee_blocks=ee_blocks,
            ip_blocks=ip_blocks,
            selected_ee_block=selected_ee_block,
            selected_ee_root=selected_ee_root,
        )
        transition_rdm2 = _compute_transition_rdm2(
            molecule_setup=molecule_setup,
            orbital_space=orbital_space,
            reference=reference,
            selected_ee_block=selected_ee_block,
            selected_ee_root=selected_ee_root,
            ip_blocks=ip_blocks,
        )
        return RaesElectronicResult(
            eom_states=eom_states,
            transition_rdm2=transition_rdm2,
        )


__all__ = ["RaesElectronicResult", "RaesQsceomEngine"]
