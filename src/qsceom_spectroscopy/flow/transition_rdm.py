"""Transition-RDM stage shared by all spectroscopy workflows."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from qsceom_spectroscopy.flow.tolerances import RDM_HERMITICITY_TOL, RDM_TRACE_TOL


@dataclass(frozen=True)
class TransitionRdm1Block:
    """`values[state, spatial_orbital_p, spatial_orbital_q]` in one irrep block."""

    irrep_label: str
    state_energies_hartree: np.ndarray
    values: np.ndarray


@dataclass(frozen=True)
class TransitionRdm1:
    """One-body transition matrices grouped by final-state irrep."""

    source_label: str
    target_label: str
    active_spatial_orbitals: tuple[int, ...]
    blocks: tuple[TransitionRdm1Block, ...]


@dataclass(frozen=True)
class TransitionRdm2Block:
    """Two-body transition values indexed by initial/final state and two orbitals."""

    initial_irrep_label: str
    final_irrep_label: str
    initial_state_energies_hartree: np.ndarray
    final_state_energies_hartree: np.ndarray
    values: np.ndarray
    final_state_spin_labels: tuple[str, ...]
    final_state_spin_multiplicities: tuple[int | None, ...]


@dataclass(frozen=True)
class TransitionRdm2:
    """Auger-like transition matrices between initial and final state blocks."""

    source_label: str
    target_label: str
    core_hole_spatial_orbital: int
    valence_spatial_orbitals: tuple[int, ...]
    blocks: tuple[TransitionRdm2Block, ...]


def validate_transition_rdm1(transition_rdm: TransitionRdm1) -> None:
    """Validate state axes and spatial-orbital shapes of a transition 1-RDM."""

    orbital_count = len(transition_rdm.active_spatial_orbitals)
    for block in transition_rdm.blocks:
        if block.state_energies_hartree.ndim != 1:
            raise ValueError("TransitionRdm1Block energies must be one-dimensional")
        if block.values.ndim != 3:
            raise ValueError("TransitionRdm1Block.values must have rank 3")
        if block.values.shape[1:] != (orbital_count, orbital_count):
            raise ValueError("TransitionRdm1Block.values must use the active spatial-orbital basis")
        if block.state_energies_hartree.shape[0] != block.values.shape[0]:
            raise ValueError(
                "TransitionRdm1Block.values state axis must match state_energies_hartree"
            )
        if not np.all(np.isfinite(block.state_energies_hartree)) or not np.all(
            np.isfinite(block.values)
        ):
            raise ValueError("TransitionRdm1 blocks must contain only finite values")


def validate_transition_rdm2(transition_rdm: TransitionRdm2) -> None:
    """Validate state axes and valence-orbital shapes of a transition 2-RDM."""

    orbital_count = len(transition_rdm.valence_spatial_orbitals)
    for block in transition_rdm.blocks:
        if block.initial_state_energies_hartree.ndim != 1:
            raise ValueError("initial_state_energies_hartree must be one-dimensional")
        if block.final_state_energies_hartree.ndim != 1:
            raise ValueError("final_state_energies_hartree must be one-dimensional")
        if block.values.ndim != 4:
            raise ValueError("TransitionRdm2Block.values must have rank 4")
        if block.values.shape[2:] != (orbital_count, orbital_count):
            raise ValueError(
                "TransitionRdm2Block.values must use the valence spatial-orbital basis"
            )
        if block.initial_state_energies_hartree.shape[0] != block.values.shape[0]:
            raise ValueError(
                "initial_state_energies_hartree length must match the initial-state axis"
            )
        if block.final_state_energies_hartree.shape[0] != block.values.shape[1]:
            raise ValueError("final_state_energies_hartree length must match the final-state axis")
        final_count = block.values.shape[1]
        if len(block.final_state_spin_labels) != final_count:
            raise ValueError("final_state_spin_labels length must match the final-state axis")
        if len(block.final_state_spin_multiplicities) != final_count:
            raise ValueError("final_state_spin_multiplicities length must match the final-state axis")
        if (
            not np.all(np.isfinite(block.initial_state_energies_hartree))
            or not np.all(np.isfinite(block.final_state_energies_hartree))
            or not np.all(np.isfinite(block.values))
        ):
            raise ValueError("TransitionRdm2 blocks must contain only finite values")


def validate_spatial_rdm1(rdm1_spatial: np.ndarray, expected_electron_count: int) -> None:
    """Check Hermiticity and particle-number trace of a spatial one-body RDM."""

    if rdm1_spatial.ndim != 2 or rdm1_spatial.shape[0] != rdm1_spatial.shape[1]:
        raise ValueError("reference_rdm1_spatial must be square")
    electron_count = float(np.trace(rdm1_spatial).real)
    if abs(electron_count - expected_electron_count) > RDM_TRACE_TOL:
        raise ValueError("reference_rdm1_spatial trace does not match the electron count")
    if np.max(np.abs(rdm1_spatial - rdm1_spatial.conj().T)) > RDM_HERMITICITY_TOL:
        raise ValueError("reference_rdm1_spatial is not Hermitian")


__all__ = [
    "TransitionRdm1",
    "TransitionRdm1Block",
    "TransitionRdm2",
    "TransitionRdm2Block",
    "validate_spatial_rdm1",
    "validate_transition_rdm1",
    "validate_transition_rdm2",
]
