"""XPS spectrum construction from core-ionized EOM roots."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from qsceom_spectroscopy.flow import (
    BroadenedSpectrum,
    EomStateSet,
    PreparedReferenceState,
    SpectrumStickSet,
    gaussian_broaden,
)

DEFAULT_XPS_POINT_COUNT = 4000
DEFAULT_XPS_MARGIN_HARTREE = 0.05


@dataclass(frozen=True)
class XpsSpectrumResult:
    """Discrete XPS ionization lines and their Gaussian-broadened spectrum."""

    stick_spectrum: SpectrumStickSet
    broadened_spectrum: BroadenedSpectrum


def build_xps_spectrum(
    *,
    reference_state: PreparedReferenceState,
    eom_states: EomStateSet,
    gaussian_hwhm_hartree: float,
) -> XpsSpectrumResult:
    """Build a unit-intensity XPS spectrum from core-ionized EOM energies.

    Binding energies and broadening are expressed in Hartree.  The current XPS
    workflow does not evaluate Dyson-orbital or cross-section intensities, so
    each electronic root receives unit stick intensity.
    """

    core_ionized_channel = eom_states.channel("core_ionized")

    stick_energies: list[float] = []
    stick_intensities: list[float] = []
    stick_labels: list[str] = []
    reference_energy_hartree = float(reference_state.reference_energy_hartree)

    for block in core_ionized_channel.state_blocks:
        for state_index, state_energy_hartree in enumerate(block.state_energies_hartree):
            stick_energies.append(float(state_energy_hartree) - reference_energy_hartree)
            stick_intensities.append(1.0)
            stick_labels.append(f"{block.irrep_label}:{state_index}:Doublet")

    order = np.argsort(np.asarray(stick_energies, dtype=float))
    stick_spectrum = SpectrumStickSet(
        energy_hartree=np.asarray(stick_energies, dtype=float)[order],
        intensity=np.asarray(stick_intensities, dtype=float)[order],
        labels=tuple(stick_labels[int(index)] for index in order),
        energy_axis_label="binding_energy_hartree",
    )
    broadened = gaussian_broaden(
        energy_hartree=stick_spectrum.energy_hartree,
        intensity=stick_spectrum.intensity,
        hwhm_hartree=gaussian_hwhm_hartree,
        window_hartree=None,
        point_count=DEFAULT_XPS_POINT_COUNT,
        margin_hartree=DEFAULT_XPS_MARGIN_HARTREE,
    )
    return XpsSpectrumResult(
        stick_spectrum=stick_spectrum,
        broadened_spectrum=BroadenedSpectrum(
            energy_hartree=broadened.energy_hartree,
            intensity=broadened.intensity,
            energy_axis_label="binding_energy_hartree",
        ),
    )


__all__ = ["XpsSpectrumResult", "build_xps_spectrum"]
