"""Typed bundle format for XAS transition RDM data."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from qsceom_spectroscopy.flow import TransitionRdm1, TransitionRdm1Block, validate_transition_rdm1


@dataclass(frozen=True)
class XasTransitionBundle:
    """Portable reference energy and transition 1-RDM for XAS replay."""

    reference_energy_hartree: float
    transition_rdm1: TransitionRdm1


def save_xas_bundle(bundle: XasTransitionBundle, path: str) -> None:
    """Validate and save an XAS transition bundle as compressed NPZ."""

    validate_transition_rdm1(bundle.transition_rdm1)
    output_path = Path(path)
    if output_path.suffix.lower() != ".npz":
        raise ValueError("XAS bundle path must end with .npz")
    payload: dict[str, object] = {
        "reference_energy_hartree": np.asarray([bundle.reference_energy_hartree], dtype=float),
        "active_spatial_orbitals": np.asarray(
            bundle.transition_rdm1.active_spatial_orbitals, dtype=int
        ),
        "block_count": np.asarray([len(bundle.transition_rdm1.blocks)], dtype=int),
        "source_label": np.asarray([bundle.transition_rdm1.source_label], dtype=str),
        "target_label": np.asarray([bundle.transition_rdm1.target_label], dtype=str),
    }
    block_header: list[dict[str, object]] = []
    for block_index, block in enumerate(bundle.transition_rdm1.blocks):
        payload[f"block::{block_index}::energies"] = block.state_energies_hartree
        payload[f"block::{block_index}::values"] = block.values
        block_header.append({"irrep_label": block.irrep_label})
    payload["block_header_json"] = np.asarray([json.dumps(block_header)], dtype=str)
    np.savez_compressed(output_path, **payload)


def load_xas_bundle(path: str) -> XasTransitionBundle:
    """Load and validate an XAS transition bundle from compressed NPZ."""

    loaded = np.load(path, allow_pickle=False)
    block_count = int(loaded["block_count"][0])
    block_header = json.loads(str(loaded["block_header_json"][0]))
    blocks: list[TransitionRdm1Block] = []
    for block_index in range(block_count):
        header = block_header[block_index]
        blocks.append(
            TransitionRdm1Block(
                irrep_label=str(header["irrep_label"]),
                state_energies_hartree=np.asarray(
                    loaded[f"block::{block_index}::energies"], dtype=float
                ),
                values=np.asarray(loaded[f"block::{block_index}::values"]),
            )
        )
    transition_rdm1 = TransitionRdm1(
        source_label=str(loaded["source_label"][0]),
        target_label=str(loaded["target_label"][0]),
        active_spatial_orbitals=tuple(int(value) for value in loaded["active_spatial_orbitals"]),
        blocks=tuple(blocks),
    )
    validate_transition_rdm1(transition_rdm1)
    return XasTransitionBundle(
        reference_energy_hartree=float(loaded["reference_energy_hartree"][0]),
        transition_rdm1=transition_rdm1,
    )


__all__ = ["XasTransitionBundle", "load_xas_bundle", "save_xas_bundle"]
