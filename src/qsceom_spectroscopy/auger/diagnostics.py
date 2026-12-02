"""Diagnostic records and analysis for Auger electronic-state workflows."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from qsceom_spectroscopy.qsceom.analysis.sector_projection import SectorStateDiagnostics

if TYPE_CHECKING:
    from qsceom_spectroscopy.auger.configuration_analysis import ConfigurationWeights
    from qsceom_spectroscopy.auger.qsceom import _SolvedBlock
    from qsceom_spectroscopy.flow import MoleculeSetup
    from qsceom_spectroscopy.run_config import AugerEomConfig
    from qsceom_spectroscopy.solvers.quantum_hamiltonians import QuantumHamiltonians
    from qsceom_spectroscopy.solvers.quantum_reference import PreparedQuantumReference


@dataclass(frozen=True)
class DipStateDiagnostics:
    """Spin and occupied-orbital diagnostics for one DIP state block."""

    irrep_label: str
    s2_expectation_values: np.ndarray
    state_energies_hartree: np.ndarray
    spin_labels: tuple[str, ...]
    spin_multiplicities: tuple[int | None, ...]
    occupations: np.ndarray
    occupied_spatial_orbitals: tuple[int, ...]
    hole_orbitals: tuple[tuple[int, ...], ...]
    spin_contamination: Mapping[str, float]
    dominant_two_hole_orbitals: tuple[tuple[int, ...], ...] = ()
    dominant_two_hole_weights: np.ndarray | None = None
    total_two_hole_weights: np.ndarray | None = None
    dominant_two_hole_conditional_weights: np.ndarray | None = None
    total_three_hole_one_particle_weights: np.ndarray | None = None
    total_four_hole_two_particle_weights: np.ndarray | None = None
    total_higher_excitation_weights: np.ndarray | None = None


@dataclass(frozen=True)
class SectorBlockDiagnostics:
    """Exact full-register ``(N, M_S)`` weights for one state block."""

    channel_label: str
    irrep_label: str
    target_particle_number: int
    target_two_ms: int
    state_energies_hartree: np.ndarray
    state_diagnostics: SectorStateDiagnostics


def build_dip_diagnostics(
    dip_blocks: tuple[_SolvedBlock, ...],
    *,
    hole_threshold: float,
    configuration_weights_by_irrep: Mapping[
        str,
        tuple[ConfigurationWeights, ...],
    ]
    | None = None,
) -> tuple[DipStateDiagnostics, ...]:
    """Evaluate spin and occupied-orbital hole diagnostics for DIP states."""

    from qsceom_spectroscopy.auger.spin_policy import spin_contamination, spin_expectations

    diagnostics: list[DipStateDiagnostics] = []
    for block in dip_blocks:
        if block.s2_matrix is None or block.number_matrices is None:
            continue
        occupied_orbitals = tuple(sorted(block.number_matrices))
        occupations = np.zeros(
            (block.eigenvectors.shape[1], len(occupied_orbitals)),
            dtype=float,
        )
        for state_index in range(block.eigenvectors.shape[1]):
            coefficients = np.asarray(block.eigenvectors[:, state_index], dtype=complex)
            for orbital_index, spatial_orbital in enumerate(occupied_orbitals):
                occupations[state_index, orbital_index] = float(
                    np.real(
                        coefficients.conjugate().T
                        @ block.number_matrices[spatial_orbital]
                        @ coefficients
                    )
                )
        hole_orbitals = tuple(
            tuple(
                spatial_orbital
                for spatial_orbital, occupation in zip(occupied_orbitals, state_occupations)
                if 2.0 - float(occupation) > hole_threshold
            )
            for state_occupations in occupations
        )
        s2_values = spin_expectations(block.s2_matrix, block.eigenvectors)
        configuration_weights = (
            ()
            if configuration_weights_by_irrep is None
            else configuration_weights_by_irrep.get(block.irrep_label, ())
        )
        if configuration_weights_by_irrep is not None and len(configuration_weights) != len(
            block.energies_hartree
        ):
            raise ValueError(
                f"DIP configuration-weight count disagrees for {block.irrep_label}: "
                f"{len(configuration_weights)} != {len(block.energies_hartree)}"
            )
        diagnostics.append(
            DipStateDiagnostics(
                irrep_label=block.irrep_label,
                s2_expectation_values=s2_values,
                state_energies_hartree=block.energies_hartree,
                spin_labels=block.spin_labels,
                spin_multiplicities=block.spin_multiplicities,
                occupations=occupations,
                occupied_spatial_orbitals=occupied_orbitals,
                hole_orbitals=hole_orbitals,
                spin_contamination=spin_contamination(s2_values),
                dominant_two_hole_orbitals=tuple(
                    weights.dominant_two_hole_orbitals for weights in configuration_weights
                ),
                dominant_two_hole_weights=(
                    np.asarray(
                        [weights.dominant_two_hole_weight for weights in configuration_weights],
                        dtype=float,
                    )
                    if configuration_weights
                    else None
                ),
                total_two_hole_weights=(
                    np.asarray(
                        [weights.total_two_hole_weight for weights in configuration_weights],
                        dtype=float,
                    )
                    if configuration_weights
                    else None
                ),
                dominant_two_hole_conditional_weights=(
                    np.asarray(
                        [
                            weights.dominant_two_hole_conditional_weight
                            for weights in configuration_weights
                        ],
                        dtype=float,
                    )
                    if configuration_weights
                    else None
                ),
                total_three_hole_one_particle_weights=(
                    np.asarray(
                        [
                            weights.total_three_hole_one_particle_weight
                            for weights in configuration_weights
                        ],
                        dtype=float,
                    )
                    if configuration_weights
                    else None
                ),
                total_four_hole_two_particle_weights=(
                    np.asarray(
                        [
                            weights.total_four_hole_two_particle_weight
                            for weights in configuration_weights
                        ],
                        dtype=float,
                    )
                    if configuration_weights
                    else None
                ),
                total_higher_excitation_weights=(
                    np.asarray(
                        [weights.total_higher_excitation_weight for weights in configuration_weights],
                        dtype=float,
                    )
                    if configuration_weights
                    else None
                ),
            )
        )
    return tuple(diagnostics)


def build_statevector_dip_configuration_weights(
    *,
    molecule_setup: MoleculeSetup,
    hamiltonians: QuantumHamiltonians,
    reference: PreparedQuantumReference,
    options: AugerEomConfig,
    dip_blocks: tuple[_SolvedBlock, ...],
) -> dict[str, tuple[ConfigurationWeights, ...]]:
    """Resolve exact-sector DIP statevectors into spatial configuration weights."""

    from qsceom_spectroscopy.auger.configuration_analysis import (
        resolve_statevector_configuration_weights,
    )
    from qsceom_spectroscopy.qsceom.analysis.sector_projection import (
        project_state_columns,
        sector_mask,
    )
    from qsceom_spectroscopy.qsceom.statevector_matrix import build_statevector_matrix

    spatial_orbital_count = int(molecule_setup.full_spatial_orbital_count)
    reference_occupations_raw = np.asarray(
        molecule_setup.mo_occupation_numbers,
        dtype=float,
    )
    reference_occupations = tuple(int(round(value)) for value in reference_occupations_raw)
    if not np.allclose(
        reference_occupations_raw,
        np.asarray(reference_occupations, dtype=float),
        atol=1.0e-8,
        rtol=0.0,
    ) or any(occupation not in {0, 2} for occupation in reference_occupations):
        raise ValueError(
            "determinant-resolved DIP configuration analysis requires a closed-shell reference"
        )

    mask = sector_mask(
        int(hamiltonians.full_qubit_count),
        target_particle_number=int(hamiltonians.full_electron_count) - 2,
        target_two_ms=int(round(2.0 * float(options.target_ms_double_ionized))),
    )
    weights_by_irrep: dict[str, tuple[ConfigurationWeights, ...]] = {}
    for block in dip_blocks:
        basis_states = build_statevector_matrix(reference.unitary, block.excitations)
        raw_states = basis_states @ np.asarray(block.eigenvectors, dtype=complex)
        projected_states, _ = project_state_columns(raw_states, mask)
        weights_by_irrep[block.irrep_label] = tuple(
            resolve_statevector_configuration_weights(
                projected_states[:, state_index],
                spatial_orbital_count=spatial_orbital_count,
                reference_occupations=reference_occupations,
            )
            for state_index in range(projected_states.shape[1])
        )
    return weights_by_irrep


def build_sector_diagnostics(
    *,
    molecule_setup: MoleculeSetup,
    hamiltonians: QuantumHamiltonians,
    reference: PreparedQuantumReference,
    options: AugerEomConfig,
    ip_blocks: tuple[_SolvedBlock, ...],
    dip_blocks: tuple[_SolvedBlock, ...],
) -> tuple[SectorBlockDiagnostics, ...]:
    """Diagnose unprojected reference, CVS-IP, and DIP statevector sectors."""

    from qsceom_spectroscopy.qsceom.analysis.sector_projection import diagnose_state_sectors
    from qsceom_spectroscopy.qsceom.statevector_matrix import build_statevector_matrix

    qubit_count = int(hamiltonians.full_qubit_count)
    electron_count = int(hamiltonians.full_electron_count)
    reference_two_ms = int(
        molecule_setup.electron_counts_full[0] - molecule_setup.electron_counts_full[1]
    )

    def diagnose_block(
        *,
        channel_label: str,
        irrep_label: str,
        states: np.ndarray,
        state_energies_hartree: np.ndarray,
        target_particle_number: int,
        target_two_ms: int,
    ) -> SectorBlockDiagnostics:
        state_matrix = np.asarray(states, dtype=complex)
        if state_matrix.ndim == 1:
            state_matrix = state_matrix[:, np.newaxis]
        energies = np.asarray(state_energies_hartree, dtype=float)
        if state_matrix.shape[1] != energies.size:
            raise ValueError(
                f"{channel_label}:{irrep_label} state and energy counts disagree: "
                f"{state_matrix.shape[1]} != {energies.size}"
            )
        return SectorBlockDiagnostics(
            channel_label=channel_label,
            irrep_label=irrep_label,
            target_particle_number=int(target_particle_number),
            target_two_ms=int(target_two_ms),
            state_energies_hartree=energies,
            state_diagnostics=diagnose_state_sectors(
                state_matrix,
                qubit_count=qubit_count,
                target_particle_number=target_particle_number,
                target_two_ms=target_two_ms,
            ),
        )

    reference_irrep = str(getattr(reference, "reference_irrep_label", None) or "A")
    diagnostics = [
        diagnose_block(
            channel_label="reference",
            irrep_label=reference_irrep,
            states=reference.unitary.reference_statevector(),
            state_energies_hartree=np.asarray(
                [reference.state.reference_energy_hartree],
                dtype=float,
            ),
            target_particle_number=electron_count,
            target_two_ms=reference_two_ms,
        )
    ]

    for channel_label, blocks, target_particle_number, target_two_ms in (
        ("core_ionized", ip_blocks, electron_count - 1, 1),
        (
            "double_ionized",
            dip_blocks,
            electron_count - 2,
            int(round(2.0 * float(options.target_ms_double_ionized))),
        ),
    ):
        for block in blocks:
            basis_states = build_statevector_matrix(reference.unitary, block.excitations)
            eigenstates = basis_states @ np.asarray(block.eigenvectors, dtype=complex)
            diagnostics.append(
                diagnose_block(
                    channel_label=channel_label,
                    irrep_label=block.irrep_label,
                    states=eigenstates,
                    state_energies_hartree=block.energies_hartree,
                    target_particle_number=target_particle_number,
                    target_two_ms=target_two_ms,
                )
            )

    for block in diagnostics:
        minimum_weight = float(np.min(block.state_diagnostics.joint_probability))
        print(
            f"  Sector weights [{block.channel_label}:{block.irrep_label}]: "
            f"min={minimum_weight:.10f}"
        )
    return tuple(diagnostics)


__all__ = [
    "DipStateDiagnostics",
    "SectorBlockDiagnostics",
    "build_dip_diagnostics",
    "build_sector_diagnostics",
    "build_statevector_dip_configuration_weights",
]
