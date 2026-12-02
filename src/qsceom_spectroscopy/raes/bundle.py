"""Typed bundle format for RAES transition RDM data."""

from __future__ import annotations

from dataclasses import dataclass

from qsceom_spectroscopy.auger.bundle import (
    AugerTransitionBundle,
    load_auger_bundle,
    save_auger_bundle,
)
from qsceom_spectroscopy.flow import TransitionRdm2


@dataclass(frozen=True)
class RaesTransitionBundle:
    """Portable reference energy and transition 2-RDM for RAES replay."""

    reference_energy_hartree: float
    transition_rdm2: TransitionRdm2


def save_raes_bundle(bundle: RaesTransitionBundle, path: str) -> None:
    """Save a RAES bundle using the shared transition-2-RDM NPZ schema."""

    save_auger_bundle(
        AugerTransitionBundle(
            reference_energy_hartree=bundle.reference_energy_hartree,
            transition_rdm2=bundle.transition_rdm2,
        ),
        path,
    )


def load_raes_bundle(path: str) -> RaesTransitionBundle:
    """Load and validate a RAES transition bundle from compressed NPZ."""

    loaded = load_auger_bundle(path)
    return RaesTransitionBundle(
        reference_energy_hartree=loaded.reference_energy_hartree,
        transition_rdm2=loaded.transition_rdm2,
    )


__all__ = ["RaesTransitionBundle", "load_raes_bundle", "save_raes_bundle"]
