"""Typed bundle format for Auger transition RDM data."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from qsceom_spectroscopy.flow import TransitionRdm2, TransitionRdm2Block, validate_transition_rdm2


@dataclass(frozen=True)
class AugerTransitionBundle:
    """Portable reference energy and transition 2-RDM for spectrum replay."""

    reference_energy_hartree: float
    transition_rdm2: TransitionRdm2


def save_auger_bundle(bundle: AugerTransitionBundle, path: str) -> None:
    """Validate and save an Auger transition bundle as compressed NPZ."""

    validate_transition_rdm2(bundle.transition_rdm2)
    output_path = Path(path)
    if output_path.suffix.lower() != ".npz":
        raise ValueError("Auger bundle path must end with .npz")
    payload: dict[str, object] = {
        "reference_energy_hartree": np.asarray([bundle.reference_energy_hartree], dtype=float),
        "core_hole_spatial_orbital": np.asarray(
            [bundle.transition_rdm2.core_hole_spatial_orbital], dtype=int
        ),
        "valence_spatial_orbitals": np.asarray(
            bundle.transition_rdm2.valence_spatial_orbitals, dtype=int
        ),
        "block_count": np.asarray([len(bundle.transition_rdm2.blocks)], dtype=int),
        "source_label": np.asarray([bundle.transition_rdm2.source_label], dtype=str),
        "target_label": np.asarray([bundle.transition_rdm2.target_label], dtype=str),
    }
    block_header: list[dict[str, object]] = []
    for block_index, block in enumerate(bundle.transition_rdm2.blocks):
        payload[f"block::{block_index}::initial_energies"] = block.initial_state_energies_hartree
        payload[f"block::{block_index}::final_energies"] = block.final_state_energies_hartree
        payload[f"block::{block_index}::values"] = block.values
        block_header.append(
            {
                "initial_irrep_label": block.initial_irrep_label,
                "final_irrep_label": block.final_irrep_label,
                "final_state_spin_labels": list(block.final_state_spin_labels),
                "final_state_spin_multiplicities": list(block.final_state_spin_multiplicities),
            }
        )
    payload["block_header_json"] = np.asarray([json.dumps(block_header)], dtype=str)
    np.savez_compressed(output_path, **payload)


def load_auger_bundle(path: str) -> AugerTransitionBundle:
    """Load and validate an Auger transition bundle from compressed NPZ."""

    loaded = np.load(path, allow_pickle=False)
    block_count = int(loaded["block_count"][0])
    block_header = json.loads(str(loaded["block_header_json"][0]))
    blocks: list[TransitionRdm2Block] = []
    for block_index in range(block_count):
        header = block_header[block_index]
        blocks.append(
            TransitionRdm2Block(
                initial_irrep_label=str(header["initial_irrep_label"]),
                final_irrep_label=str(header["final_irrep_label"]),
                initial_state_energies_hartree=np.asarray(
                    loaded[f"block::{block_index}::initial_energies"],
                    dtype=float,
                ),
                final_state_energies_hartree=np.asarray(
                    loaded[f"block::{block_index}::final_energies"],
                    dtype=float,
                ),
                values=np.asarray(loaded[f"block::{block_index}::values"]),
                final_state_spin_labels=tuple(
                    str(value) for value in header["final_state_spin_labels"]
                ),
                final_state_spin_multiplicities=tuple(
                    None if value is None else int(value)
                    for value in header["final_state_spin_multiplicities"]
                ),
            )
        )
    transition_rdm2 = TransitionRdm2(
        source_label=str(loaded["source_label"][0]),
        target_label=str(loaded["target_label"][0]),
        core_hole_spatial_orbital=int(loaded["core_hole_spatial_orbital"][0]),
        valence_spatial_orbitals=tuple(int(value) for value in loaded["valence_spatial_orbitals"]),
        blocks=tuple(blocks),
    )
    validate_transition_rdm2(transition_rdm2)
    return AugerTransitionBundle(
        reference_energy_hartree=float(loaded["reference_energy_hartree"][0]),
        transition_rdm2=transition_rdm2,
    )


__all__ = ["AugerTransitionBundle", "load_auger_bundle", "save_auger_bundle"]
