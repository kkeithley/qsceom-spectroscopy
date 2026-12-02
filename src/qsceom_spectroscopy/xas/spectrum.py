"""XAS spectrum construction from one-body transition RDMs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from qsceom_spectroscopy.flow import (
    BroadenedSpectrum,
    MoleculeSetup,
    OrbitalSpace,
    PreparedReferenceState,
    SpectrumStickSet,
    TransitionRdm1,
    gaussian_broaden,
)


@dataclass(frozen=True)
class XasSpectrumResult:
    """Discrete XAS transitions and their Gaussian-broadened spectrum."""

    stick_spectrum: SpectrumStickSet
    broadened_spectrum: BroadenedSpectrum


def _active_space_dipole_integrals(
    *,
    molecule_setup: MoleculeSetup,
    active_spatial_orbitals: tuple[int, ...],
) -> np.ndarray:
    coefficient_matrix = molecule_setup.mo_coefficients[:, list(active_spatial_orbitals)]
    return np.einsum(
        "xij,ip,jq->xpq",
        molecule_setup.ao_dipole_integrals_au,
        coefficient_matrix,
        coefficient_matrix,
        optimize=True,
    )


def _transition_dipoles(
    transition_rdm_values: np.ndarray, dipole_integrals_au: np.ndarray
) -> np.ndarray:
    return np.einsum("bmn,emn->eb", dipole_integrals_au, transition_rdm_values, optimize=True)


def _oscillator_strengths(
    delta_energy_hartree: np.ndarray, transition_dipoles_au: np.ndarray
) -> np.ndarray:
    return (2.0 / 3.0) * delta_energy_hartree * np.sum(np.abs(transition_dipoles_au) ** 2, axis=1)


def build_xas_spectrum(
    *,
    molecule_setup: MoleculeSetup,
    orbital_space: OrbitalSpace,
    reference_state: PreparedReferenceState,
    transition_rdm1: TransitionRdm1,
    gaussian_hwhm_hartree: float,
    window_hartree: tuple[float, float] | None,
    point_count: int,
) -> XasSpectrumResult:
    """Build XAS oscillator strengths from transition 1-RDMs.

    AO dipole integrals are transformed into the active spatial-MO basis and
    contracted with each transition matrix.  Excitation energies, broadening,
    and the returned spectral grid use Hartree; intensities are dimensionless
    length-gauge oscillator strengths.
    """

    dipole_integrals_au = _active_space_dipole_integrals(
        molecule_setup=molecule_setup,
        active_spatial_orbitals=transition_rdm1.active_spatial_orbitals,
    )

    stick_energies: list[float] = []
    stick_intensities: list[float] = []
    stick_labels: list[str] = []
    for block in transition_rdm1.blocks:
        transition_dipoles_au = _transition_dipoles(block.values, dipole_integrals_au)
        delta_energy_hartree = block.state_energies_hartree - float(
            reference_state.reference_energy_hartree
        )
        oscillator_strength = _oscillator_strengths(delta_energy_hartree, transition_dipoles_au)
        for state_index, state_energy_hartree in enumerate(block.state_energies_hartree):
            stick_energies.append(
                float(state_energy_hartree) - float(reference_state.reference_energy_hartree)
            )
            stick_intensities.append(float(oscillator_strength[state_index]))
            stick_labels.append(f"{block.irrep_label}:{state_index}")

    stick_spectrum = SpectrumStickSet(
        energy_hartree=np.asarray(stick_energies, dtype=float),
        intensity=np.asarray(stick_intensities, dtype=float),
        labels=tuple(stick_labels),
        energy_axis_label="excitation_energy_hartree",
    )
    broadened_spectrum = gaussian_broaden(
        energy_hartree=stick_spectrum.energy_hartree,
        intensity=stick_spectrum.intensity,
        hwhm_hartree=gaussian_hwhm_hartree,
        window_hartree=window_hartree,
        point_count=point_count,
        margin_hartree=0.02,
    )
    return XasSpectrumResult(
        stick_spectrum=stick_spectrum,
        broadened_spectrum=BroadenedSpectrum(
            energy_hartree=broadened_spectrum.energy_hartree,
            intensity=broadened_spectrum.intensity,
            energy_axis_label="excitation_energy_hartree",
        ),
    )


__all__ = ["XasSpectrumResult", "build_xas_spectrum"]
