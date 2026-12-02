"""Solver-independent q-sc-EOM engine for quantum Auger calculations.

The engine deliberately knows nothing about how the reference unitary was
prepared.  VQE and GQE both enter through :class:`ReferenceUnitary`; all
ionized-state and transition-density work is shared here.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from qsceom_spectroscopy.auger.diagnostics import (
    DipStateDiagnostics,
    SectorBlockDiagnostics,
    build_dip_diagnostics,
    build_sector_diagnostics,
    build_statevector_dip_configuration_weights,
)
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
from qsceom_spectroscopy.run_config import AugerEomConfig
from qsceom_spectroscopy.types import HARTREE_TO_EV, Excitation

if TYPE_CHECKING:
    from qsceom_spectroscopy.solvers.quantum_hamiltonians import QuantumHamiltonians
    from qsceom_spectroscopy.solvers.quantum_reference import PreparedQuantumReference


@dataclass(frozen=True)
class AugerElectronicResult:
    """Complete solver-independent electronic result consumed by OCA."""

    eom_states: EomStateSet
    transition_rdm2: TransitionRdm2
    dip_diagnostics: tuple[DipStateDiagnostics, ...]
    sector_diagnostics: tuple[SectorBlockDiagnostics, ...]
    timings_seconds: Mapping[str, float]


@dataclass(frozen=True)
class _SolvedBlock:
    irrep_label: str
    excitations: tuple[Excitation, ...]
    matrix: np.ndarray
    energies_hartree: np.ndarray
    eigenvectors: np.ndarray
    spin_labels: tuple[str, ...]
    spin_multiplicities: tuple[int | None, ...]
    s2_matrix: np.ndarray | None = None
    number_matrices: Mapping[int, np.ndarray] | None = None


def _generate_core_ip_excitations(*args, **kwargs):
    from qsceom_spectroscopy.spectroscopy.auger_excitations import (
        generate_core_ip_excitations,
    )

    return generate_core_ip_excitations(*args, **kwargs)


def _generate_valence_dip_excitations(*args, **kwargs):
    from qsceom_spectroscopy.spectroscopy.auger_excitations import (
        generate_valence_dip_excitations,
    )

    return generate_valence_dip_excitations(*args, **kwargs)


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


def _compute_operator_matrices(operators, unitary, excitations):
    from qsceom_spectroscopy.qsceom.generic_matrix import (
        compute_hermitian_operator_matrices_with_unitary,
    )

    return compute_hermitian_operator_matrices_with_unitary(
        operators,
        unitary,
        excitations,
        phase_ij=math.pi / 2,
    )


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


def _build_s2_operator(spatial_orbital_count: int):
    from qsceom_spectroscopy.qsceom.analysis.spin_analysis import build_s2_operator

    return build_s2_operator(spatial_orbital_count)[0]


def _build_number_operator(spatial_orbital: int):
    from qsceom_spectroscopy.utils.dip_analysis import build_spatial_number_operator

    return build_spatial_number_operator(spatial_orbital)


def _build_auger_operators(
    *,
    core_spin_orbital: int,
    valence_spin_orbitals: list[int],
    molecule_setup: MoleculeSetup,
    target_irreps: list[str],
):
    from qsceom_spectroscopy.spectroscopy.auger_operators import (
        build_auger_operators_by_irrep,
    )

    if molecule_setup.use_symmetry:
        irrep_id_to_name = _required_auger_irrep_names(
            core_spin_orbital=core_spin_orbital,
            valence_spin_orbitals=valence_spin_orbitals,
            molecule_setup=molecule_setup,
        )
    else:
        irrep_id_to_name = {0: "A"}

    return build_auger_operators_by_irrep(
        core_spin_orbital,
        valence_spin_orbitals,
        molecule_setup.spatial_irrep_ids_full,
        irrep_id_to_name,
        target_irreps,
        channel="sda",
    )


def _required_auger_irrep_names(
    *,
    core_spin_orbital: int,
    valence_spin_orbitals: Sequence[int],
    molecule_setup: MoleculeSetup,
) -> dict[int, str]:
    """Build a complete name map for every irrep generated by ``T_rs``.

    ``mol.irrep_id`` only lists irreps represented by the current AO/MO
    basis.  Products such as B1 x B2 can nevertheless produce a missing A2
    operator block, so deriving this map from that list is insufficient.
    """

    from qsceom_spectroscopy.chemistry.symmetry_utils import irrep_name_from_id

    orbital_irrep_ids = molecule_setup.spatial_irrep_ids_full
    core_irrep_id = int(orbital_irrep_ids[int(core_spin_orbital) // 2])
    valence_spatial_orbitals = {int(spin_orbital) // 2 for spin_orbital in valence_spin_orbitals}
    required_ids = {
        core_irrep_id ^ int(orbital_irrep_ids[left]) ^ int(orbital_irrep_ids[right])
        for left in valence_spatial_orbitals
        for right in valence_spatial_orbitals
    }
    group = str(
        molecule_setup.point_group or getattr(molecule_setup.pyscf_molecule, "groupname", "C1")
    )
    return {irrep_id: irrep_name_from_id(group, irrep_id) for irrep_id in sorted(required_ids)}


def _transition_operator_irrep(
    *,
    molecule_setup: MoleculeSetup,
    initial_irrep: str,
    final_irrep: str,
) -> str:
    """Return Gamma(T) required by <final|T|initial>."""

    if not molecule_setup.use_symmetry:
        return "A"
    from qsceom_spectroscopy.chemistry.symmetry_utils import multiply_irrep_labels

    return multiply_irrep_labels(
        str(molecule_setup.point_group or "C1"),
        final_irrep,
        initial_irrep,
    )


def _filter_irrep_buckets(
    buckets: Mapping[str, Sequence[Excitation]],
    requested_irreps: tuple[str, ...],
    *,
    channel_name: str,
) -> tuple[tuple[str, tuple[Excitation, ...]], ...]:
    requested = set(requested_irreps)
    selected = tuple(
        (irrep, tuple(buckets[irrep]))
        for irrep in sorted(buckets)
        if buckets[irrep] and (not requested or irrep in requested)
    )
    if not selected:
        suffix = f" for requested irreps {sorted(requested)!r}" if requested else ""
        raise ValueError(f"no {channel_name} excitation blocks are available{suffix}")
    return selected


def _validate_context(
    molecule_setup: MoleculeSetup,
    orbital_space: OrbitalSpace,
    hamiltonians: QuantumHamiltonians,
    reference: PreparedQuantumReference,
) -> None:
    """Check that molecule, orbital, Hamiltonian, and unitary spaces agree."""

    expected_qubits = 2 * int(molecule_setup.full_spatial_orbital_count)
    expected_electrons = sum(int(value) for value in molecule_setup.electron_counts_full)
    if int(hamiltonians.full_qubit_count) != expected_qubits:
        raise ValueError("full Hamiltonian qubit count does not match MoleculeSetup")
    if int(hamiltonians.full_electron_count) != expected_electrons:
        raise ValueError("full Hamiltonian electron count does not match MoleculeSetup")
    if tuple(orbital_space.eom_active_spatial_orbitals) != tuple(
        range(molecule_setup.full_spatial_orbital_count)
    ):
        raise ValueError("quantum Auger q-sc-EOM requires restore_frozen_core_for_eom=true")

    unitary_qubits = getattr(reference.unitary, "qubit_count", None)
    unitary_electrons = getattr(reference.unitary, "electron_count", None)
    if unitary_qubits is not None and int(unitary_qubits) != expected_qubits:
        raise ValueError("reference unitary and full Hamiltonian use different qubit spaces")
    if unitary_electrons is not None and int(unitary_electrons) != expected_electrons:
        raise ValueError("reference unitary and full Hamiltonian use different electron counts")


def _solve_ip_blocks(
    *,
    molecule_setup: MoleculeSetup,
    orbital_space: OrbitalSpace,
    hamiltonians: QuantumHamiltonians,
    reference: PreparedQuantumReference,
    options: AugerEomConfig,
) -> tuple[_SolvedBlock, ...]:
    """Solve core-ionized IP q-sc-EOM blocks in each requested irrep.

    Excitations use zero-based interleaved spin-orbital indices
    ``(2 * spatial + spin)``.  Each returned block contains a Hermitian
    Hamiltonian in the 1h/2h1p excitation basis, its lowest eigenpairs in
    Hartree, and spin diagnostics in the same eigenstate order.
    """

    from qsceom_spectroscopy.auger.spin_policy import (
        spin_expectations,
        spin_labels_from_s2,
    )

    electron_count = int(hamiltonians.full_electron_count)
    qubit_count = int(hamiltonians.full_qubit_count)
    frozen_spin_orbitals = {
        2 * spatial_orbital + spin
        for spatial_orbital in orbital_space.frozen_core_spatial_orbitals
        for spin in (0, 1)
    }
    core_spin_orbitals = [
        2 * orbital_space.core_hole_spatial_orbital,
        2 * orbital_space.core_hole_spatial_orbital + 1,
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
        include_2h1p=options.include_2h1p,
        mz_filter=0.5,
    )
    buckets = _filter_irrep_buckets(
        _classify_excitations(one_hole + two_hole_one_particle, molecule_setup),
        options.initial_irreps if molecule_setup.use_symmetry else (),
        channel_name="IP",
    )
    s2_operator = _build_s2_operator(molecule_setup.full_spatial_orbital_count)

    solved: list[_SolvedBlock] = []
    print(
        f"  IP excitations: {len(one_hole) + len(two_hole_one_particle)} "
        f"(1h={len(one_hole)}, 2h1p={len(two_hole_one_particle)})"
    )
    for irrep_label, excitations in buckets:
        print(f"  [IP:{irrep_label}] {len(excitations)} excitations")
        matrices = _compute_operator_matrices(
            [hamiltonians.full_spin, s2_operator],
            reference.unitary,
            excitations,
        )
        matrix = np.asarray(matrices[0], dtype=complex)
        matrix = 0.5 * (matrix + matrix.conjugate().T)
        s2_matrix = np.asarray(matrices[1], dtype=complex)
        s2_matrix = 0.5 * (s2_matrix + s2_matrix.conjugate().T)
        energies, eigenvectors = np.linalg.eigh(matrix)
        state_count = min(int(options.core_ionized_state_count), len(energies))
        selected_vectors = np.asarray(
            eigenvectors[:, :state_count],
            dtype=complex,
        )
        s2_values = spin_expectations(s2_matrix, selected_vectors)
        spin_labels, spin_multiplicities = spin_labels_from_s2(
            s2_values,
            allowed_multiplicities=tuple(range(2, electron_count + 1, 2)),
        )
        solved.append(
            _SolvedBlock(
                irrep_label=irrep_label,
                excitations=excitations,
                matrix=matrix,
                energies_hartree=np.asarray(energies[:state_count], dtype=float),
                eigenvectors=selected_vectors,
                spin_labels=spin_labels,
                spin_multiplicities=tuple(spin_multiplicities),
                s2_matrix=s2_matrix,
            )
        )
        if state_count:
            ionization_ev = (
                float(energies[0]) - float(reference.state.reference_energy_hartree)
            ) * HARTREE_TO_EV
            print(f"    Lowest IP: {ionization_ev:.2f} eV")
    return tuple(solved)


def _solve_dip_blocks(
    *,
    molecule_setup: MoleculeSetup,
    orbital_space: OrbitalSpace,
    hamiltonians: QuantumHamiltonians,
    reference: PreparedQuantumReference,
    options: AugerEomConfig,
) -> tuple[_SolvedBlock, ...]:
    """Solve valence double-ionized q-sc-EOM blocks by spatial irrep.

    The excitation basis contains the enabled 2h and 3h1p operators in the
    configured ``M_S`` sector.  Returned energies are absolute electronic
    energies in Hartree; eigenvector columns and all diagnostic matrices share
    the excitation ordering stored in ``_SolvedBlock.excitations``.
    """

    from qsceom_spectroscopy.auger.spin_policy import (
        purify_spin_sectors,
        spin_expectations,
        spin_labels_from_s2,
    )

    electron_count = int(hamiltonians.full_electron_count)
    qubit_count = int(hamiltonians.full_qubit_count)
    frozen_spin_orbitals = {
        2 * spatial_orbital + spin
        for spatial_orbital in orbital_space.frozen_core_spatial_orbitals
        for spin in (0, 1)
    }
    occupied_valence = [
        spin_orbital
        for spin_orbital in range(electron_count)
        if spin_orbital not in frozen_spin_orbitals
    ]
    virtual_spin_orbitals = list(range(electron_count, qubit_count))
    two_hole, three_hole_one_particle = _generate_valence_dip_excitations(
        occupied_valence,
        virtual_spin_orbitals,
        include_2h=True,
        include_3h1p=options.include_3h1p,
        ms_filter=options.target_ms_double_ionized,
    )
    buckets = _filter_irrep_buckets(
        _classify_excitations(two_hole + three_hole_one_particle, molecule_setup),
        options.final_irreps if molecule_setup.use_symmetry else (),
        channel_name="DIP",
    )

    s2_operator = _build_s2_operator(molecule_setup.full_spatial_orbital_count)
    occupied_spatial_orbitals = tuple(range(electron_count // 2))
    number_operators = [
        _build_number_operator(spatial_orbital) for spatial_orbital in occupied_spatial_orbitals
    ]
    operators = [hamiltonians.full_spin, s2_operator, *number_operators]

    solved: list[_SolvedBlock] = []
    print(
        f"  DIP excitations: {len(two_hole) + len(three_hole_one_particle)} "
        f"(2h={len(two_hole)}, 3h1p={len(three_hole_one_particle)})"
    )
    for irrep_label, excitations in buckets:
        print(f"  [DIP:{irrep_label}] {len(excitations)} excitations")
        matrices = _compute_operator_matrices(
            operators,
            reference.unitary,
            excitations,
        )
        matrix = np.asarray(matrices[0], dtype=complex)
        matrix = 0.5 * (matrix + matrix.conjugate().T)
        s2_matrix = np.asarray(matrices[1], dtype=complex)
        s2_matrix = 0.5 * (s2_matrix + s2_matrix.conjugate().T)
        number_matrices = {
            spatial_orbital: np.asarray(matrices[index + 2], dtype=complex)
            for index, spatial_orbital in enumerate(occupied_spatial_orbitals)
        }

        energies, eigenvectors = np.linalg.eigh(matrix)
        if options.spin_purification == "sector":
            energies, eigenvectors = purify_spin_sectors(matrix, s2_matrix)

        state_count = min(int(options.double_ionized_state_count), len(energies))
        energies = np.asarray(energies[:state_count], dtype=float)
        eigenvectors = np.asarray(eigenvectors[:, :state_count], dtype=complex)
        s2_values = spin_expectations(s2_matrix, eigenvectors)
        spin_labels, spin_multiplicities = spin_labels_from_s2(s2_values)
        solved.append(
            _SolvedBlock(
                irrep_label=irrep_label,
                excitations=excitations,
                matrix=matrix,
                energies_hartree=energies,
                eigenvectors=eigenvectors,
                spin_labels=spin_labels,
                spin_multiplicities=tuple(spin_multiplicities),
                s2_matrix=s2_matrix,
                number_matrices=number_matrices,
            )
        )
        if state_count:
            double_ionization_ev = (
                float(energies[0]) - float(reference.state.reference_energy_hartree)
            ) * HARTREE_TO_EV
            print(f"    Lowest DIP: {double_ionization_ev:.2f} eV")
    return tuple(solved)


def _build_eom_states(
    *,
    molecule_setup: MoleculeSetup,
    orbital_space: OrbitalSpace,
    options: AugerEomConfig,
    ip_blocks: tuple[_SolvedBlock, ...],
    dip_blocks: tuple[_SolvedBlock, ...],
) -> EomStateSet:
    """Convert solved IP/DIP blocks into the solver-independent EOM schema."""

    selected_irrep = _selected_initial_irrep(molecule_setup, options)
    selected_root = int(options.selected_initial_state.root)
    selected_block = next(
        (block for block in ip_blocks if block.irrep_label == selected_irrep),
        None,
    )
    if selected_block is None:
        available = [block.irrep_label for block in ip_blocks]
        raise ValueError(
            f"selected initial irrep {selected_irrep!r} is unavailable; "
            f"available irreps: {available}"
        )
    if selected_root < 0 or selected_root >= len(selected_block.energies_hartree):
        raise ValueError(
            f"selected initial root {selected_root} is out of range for "
            f"irrep {selected_irrep!r} with {len(selected_block.energies_hartree)} states"
        )

    eom_states = EomStateSet(
        channels=(
            ChannelStateSet(
                channel_label="core_ionized",
                electron_count_change=-1,
                active_spatial_orbitals=orbital_space.eom_active_spatial_orbitals,
                state_blocks=tuple(
                    IrrepStateBlock(
                        irrep_label=block.irrep_label,
                        excitation_operators=block.excitations,
                        state_energies_hartree=block.energies_hartree,
                        eigenvectors=block.eigenvectors,
                        spin_labels=block.spin_labels,
                        spin_multiplicities=block.spin_multiplicities,
                    )
                    for block in ip_blocks
                ),
                selected_state=StateLocator(
                    channel_label="core_ionized",
                    irrep_label=selected_irrep,
                    state_index=selected_root,
                ),
            ),
            ChannelStateSet(
                channel_label="double_ionized",
                electron_count_change=-2,
                active_spatial_orbitals=orbital_space.eom_active_spatial_orbitals,
                state_blocks=tuple(
                    IrrepStateBlock(
                        irrep_label=block.irrep_label,
                        excitation_operators=block.excitations,
                        state_energies_hartree=block.energies_hartree,
                        eigenvectors=block.eigenvectors,
                        spin_labels=block.spin_labels,
                        spin_multiplicities=block.spin_multiplicities,
                    )
                    for block in dip_blocks
                ),
            ),
        )
    )
    validate_eom_state_set(eom_states)
    return eom_states


def _gamma_vector_to_spatial_matrix(
    *,
    gamma_vector: np.ndarray,
    index_map: Mapping[tuple[int, int], int],
    valence_spatial_orbitals: tuple[int, ...],
) -> np.ndarray:
    """Map spin-orbital Auger amplitudes to a valence spatial-orbital matrix.

    Index-map keys use the spin-adapted channel's representative spin-orbital
    pairs and follow the interleaved ``2p, 2p+1`` convention.  The returned
    square matrix follows ``valence_spatial_orbitals`` order.
    """

    index_by_full_orbital = {
        spatial_orbital: index for index, spatial_orbital in enumerate(valence_spatial_orbitals)
    }
    matrix = np.zeros(
        (len(valence_spatial_orbitals), len(valence_spatial_orbitals)),
        dtype=complex,
    )
    for (spin_orbital_r, spin_orbital_s), gamma_index in index_map.items():
        spatial_r = int(spin_orbital_r) // 2
        spatial_s = int(spin_orbital_s) // 2
        if spatial_r not in index_by_full_orbital or spatial_s not in index_by_full_orbital:
            continue
        matrix[index_by_full_orbital[spatial_r], index_by_full_orbital[spatial_s]] = complex(
            gamma_vector[int(gamma_index)]
        )
    return matrix


def _compute_transition_rdm2(
    *,
    molecule_setup: MoleculeSetup,
    orbital_space: OrbitalSpace,
    reference: PreparedQuantumReference,
    options: AugerEomConfig,
    ip_blocks: tuple[_SolvedBlock, ...],
    dip_blocks: tuple[_SolvedBlock, ...],
) -> TransitionRdm2:
    """Construct transition two-body amplitudes from one IP state to DIP states.

    For each final-state irrep, q-sc-EOM cross blocks are transformed from the
    excitation basis to the IP/DIP eigenstate bases.  A returned block has shape
    ``(1, n_final, n_valence, n_valence)``; the singleton dimension is the
    configured initial IP root and spatial indices follow
    ``TransitionRdm2.valence_spatial_orbitals``.
    """

    selected_irrep = _selected_initial_irrep(molecule_setup, options)
    selected_root = int(options.selected_initial_state.root)
    ip_block = next(block for block in ip_blocks if block.irrep_label == selected_irrep)
    selected_ip_vectors = ip_block.eigenvectors[:, selected_root : selected_root + 1]

    frozen_spin_orbitals = {
        2 * spatial_orbital + spin
        for spatial_orbital in orbital_space.frozen_core_spatial_orbitals
        for spin in (0, 1)
    }
    valence_spin_orbitals = [
        spin_orbital
        for spin_orbital in range(2 * molecule_setup.full_spatial_orbital_count)
        if spin_orbital not in frozen_spin_orbitals
    ]
    operator_irrep_by_final = {
        block.irrep_label: _transition_operator_irrep(
            molecule_setup=molecule_setup,
            initial_irrep=selected_irrep,
            final_irrep=block.irrep_label,
        )
        for block in dip_blocks
    }
    target_irreps = sorted(set(operator_irrep_by_final.values()))
    operators_by_irrep, index_maps_by_irrep = _build_auger_operators(
        core_spin_orbital=2 * orbital_space.core_hole_spatial_orbital,
        valence_spin_orbitals=valence_spin_orbitals,
        molecule_setup=molecule_setup,
        target_irreps=target_irreps,
    )

    valence_spatial_orbitals = orbital_space.eom_valence_spatial_orbitals
    blocks: list[TransitionRdm2Block] = []
    for dip_block in dip_blocks:
        operator_irrep = operator_irrep_by_final[dip_block.irrep_label]
        operators = operators_by_irrep.get(operator_irrep, [])
        if not operators:
            continue
        operator_blocks = _compute_cross_blocks(
            operators,
            reference.unitary,
            dip_block.excitations,
            ip_block.excitations,
        )
        gamma = _transform_cross_blocks(
            operator_blocks,
            dip_block.eigenvectors,
            selected_ip_vectors,
        )
        final_state_count = len(dip_block.energies_hartree)
        values = np.zeros(
            (
                1,
                final_state_count,
                len(valence_spatial_orbitals),
                len(valence_spatial_orbitals),
            ),
            dtype=complex,
        )
        index_map = index_maps_by_irrep[operator_irrep]
        for final_state_index in range(final_state_count):
            values[0, final_state_index] = _gamma_vector_to_spatial_matrix(
                gamma_vector=np.asarray(gamma[final_state_index, 0], dtype=complex),
                index_map=index_map,
                valence_spatial_orbitals=valence_spatial_orbitals,
            )

        blocks.append(
            TransitionRdm2Block(
                initial_irrep_label=selected_irrep,
                final_irrep_label=dip_block.irrep_label,
                initial_state_energies_hartree=np.asarray(
                    [ip_block.energies_hartree[selected_root]],
                    dtype=float,
                ),
                final_state_energies_hartree=dip_block.energies_hartree,
                values=values,
                final_state_spin_labels=dip_block.spin_labels,
                final_state_spin_multiplicities=dip_block.spin_multiplicities,
            )
        )

    if not blocks:
        raise ValueError("Auger q-sc-EOM produced no transition-RDM blocks")
    transition_rdm2 = TransitionRdm2(
        source_label="core_ionized",
        target_label="double_ionized",
        core_hole_spatial_orbital=orbital_space.core_hole_spatial_orbital,
        valence_spatial_orbitals=valence_spatial_orbitals,
        blocks=tuple(blocks),
    )
    validate_transition_rdm2(transition_rdm2)
    return transition_rdm2


def _selected_initial_irrep(
    molecule_setup: MoleculeSetup,
    options: AugerEomConfig,
) -> str:
    """Use the sole C1 label when point-group symmetry is disabled."""

    if not molecule_setup.use_symmetry:
        return "A"
    return str(options.selected_initial_state.irrep)


class AugerQsceomEngine:
    """Run the common quantum Auger stages for any prepared reference unitary."""

    def run(
        self,
        *,
        molecule_setup: MoleculeSetup,
        orbital_space: OrbitalSpace,
        hamiltonians: QuantumHamiltonians,
        reference: PreparedQuantumReference,
        config: AugerEomConfig,
    ) -> AugerElectronicResult:
        """Run the IP, DIP, transition-RDM, and diagnostic Auger stages.

        The options must already be validated by ``validate_run_config``.
        The prepared reference and full Hamiltonian must describe the same
        interleaved spin-orbital space.  Electronic energies remain in Hartree;
        spectrum construction and OCA contraction are performed downstream.
        """

        _validate_context(molecule_setup, orbital_space, hamiltonians, reference)
        if config.sector_diagnostics and str(
            getattr(reference.unitary, "matrix_backend", "observe")
        ) != "statevector":
            raise ValueError(
                "task.eom.sector_diagnostics requires "
                "reference_state.matrix_backend=statevector"
            )

        print("=" * 70)
        print("Common Auger q-sc-EOM pipeline")
        print(f"Reference solver: {reference.state.solver_name}")
        print(f"Spin purification: {config.spin_purification}")
        print("=" * 70)

        timings: dict[str, float] = {}
        started = time.perf_counter()
        ip_blocks = _solve_ip_blocks(
            molecule_setup=molecule_setup,
            orbital_space=orbital_space,
            hamiltonians=hamiltonians,
            reference=reference,
            options=config,
        )
        timings["core_ip"] = time.perf_counter() - started

        started = time.perf_counter()
        dip_blocks = _solve_dip_blocks(
            molecule_setup=molecule_setup,
            orbital_space=orbital_space,
            hamiltonians=hamiltonians,
            reference=reference,
            options=config,
        )
        timings["valence_dip"] = time.perf_counter() - started

        eom_states = _build_eom_states(
            molecule_setup=molecule_setup,
            orbital_space=orbital_space,
            options=config,
            ip_blocks=ip_blocks,
            dip_blocks=dip_blocks,
        )
        sector_diagnostics: tuple[SectorBlockDiagnostics, ...] = ()
        configuration_weights_by_irrep = None
        if config.sector_diagnostics:
            started = time.perf_counter()
            sector_diagnostics = build_sector_diagnostics(
                molecule_setup=molecule_setup,
                hamiltonians=hamiltonians,
                reference=reference,
                options=config,
                ip_blocks=ip_blocks,
                dip_blocks=dip_blocks,
            )
            configuration_weights_by_irrep = build_statevector_dip_configuration_weights(
                molecule_setup=molecule_setup,
                hamiltonians=hamiltonians,
                reference=reference,
                options=config,
                dip_blocks=dip_blocks,
            )
            timings["sector_diagnostics"] = time.perf_counter() - started
        diagnostics = build_dip_diagnostics(
            dip_blocks,
            hole_threshold=float(config.hole_threshold),
            configuration_weights_by_irrep=configuration_weights_by_irrep,
        )

        started = time.perf_counter()
        transition_rdm2 = _compute_transition_rdm2(
            molecule_setup=molecule_setup,
            orbital_space=orbital_space,
            reference=reference,
            options=config,
            ip_blocks=ip_blocks,
            dip_blocks=dip_blocks,
        )
        timings["auger_gamma"] = time.perf_counter() - started

        for stage, elapsed in timings.items():
            print(f"  Step timing [{stage}]: {elapsed:.3f} s")
        return AugerElectronicResult(
            eom_states=eom_states,
            transition_rdm2=transition_rdm2,
            dip_diagnostics=diagnostics,
            sector_diagnostics=sector_diagnostics,
            timings_seconds=timings,
        )


__all__ = [
    "AugerElectronicResult",
    "AugerQsceomEngine",
    "DipStateDiagnostics",
    "SectorBlockDiagnostics",
]
